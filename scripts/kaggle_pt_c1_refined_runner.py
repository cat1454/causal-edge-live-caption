"""Kaggle 2x T4 (FP16, 0 CU): C1-Person scratch refinement runner (1A + 2A: A_gru/B_transformer x T1/T2 x 3 seeds).

Runs:
  1. 2-epoch smoke wave (all 4 arms, 5% train) to fail fast.
  2. Full 12 jobs across 2x T4 GPUs in parallel (A_gru/B_transformer x T1 Clean-Reg / T2 Balanced-Daily x seeds 42/102/202).
  3. On each finished checkpoint, sweeps decoding (`beam=2,nr=3`, `beam=4,nr=3`, `beam=4,nr=2`) on Fixed-Val,
     and scores WiMANS (749 people) + MSR-VTT one-person (67 clips) if bundled in the package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MANIFEST = "PACKAGE_MANIFEST.json"
WORK = Path("/tmp/c1_refined")
OUT = Path("/kaggle/working/out")
MODELS_DIR = Path("output/pt_c1_refined/models")
CACHE_NPZ = Path("output/pt_n4_v5/models/n4_v5_packed_cache.npz")
EXTRA_DIR = Path("output/pt_c1_v9_cctvneg")
CRITERIA_PATH = Path("output/pt_c1_refined/CRITERIA_REFINED.json")
WIMANS_DIR = Path("eval_data/wimans_bench")
MSRVTT_DIR = Path("eval_data/msrvtt_one_person")
TRANSFORMERS = "transformers==5.2.0"
LAST_START_MIN = 600.0
SEEDS = (42, 102, 202)
KEYS = ("t", "c", "tr", "co", "p")
DECODE_CONFIGS = ((2, 3), (4, 3), (4, 2))


@dataclass(frozen=True)
class RefinedJob:
    arch: str
    arm_tag: str  # "T1" or "T2"
    seed: int
    lr_mult: float
    epochs: int = 24
    fraction: float = 1.0

    @property
    def stem(self) -> str:
        return f"{self.arch}_s{self.seed}_lr{self.lr_mult:g}_f{self.fraction:g}_{self.arm_tag}"

    @property
    def label(self) -> str:
        return f"{self.arch}_{self.arm_tag}_s{self.seed}"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def unpack(inputs: Path, work: Path) -> Path:
    found = sorted(inputs.rglob(MANIFEST))
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one {MANIFEST} under {inputs}, found {len(found)}")
    shutil.copytree(found[0].parent, work, dirs_exist_ok=True)
    files = json.loads((work / MANIFEST).read_text(encoding="utf-8"))["sha256"]
    bad = [
        f
        for f, h in files.items()
        if not (work / f).is_file() or hashlib.sha256((work / f).read_bytes()).hexdigest() != h
    ]
    if bad:
        raise RuntimeError(f"{len(bad)} package files failed integrity check: {bad[:5]}")
    return work


def _generate_with_decode(
    model: Any,
    tok: Any,
    t: Any,
    c: Any,
    tr: Any,
    co: Any,
    p: Any,
    device: str,
    *,
    num_beams: int,
    no_repeat_ngram_size: int,
    batch_size: int = 48,
) -> tuple[list[str], float]:
    import numpy as np
    import torch

    preds: list[str] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(t), batch_size):
            xt = torch.from_numpy(np.asarray(t[s : s + batch_size], dtype=np.float32)).to(device)
            xc = torch.from_numpy(np.asarray(c[s : s + batch_size], dtype=np.float32)).to(device)
            xtr = torch.from_numpy(np.asarray(tr[s : s + batch_size], dtype=np.float32)).to(device)
            xco = torch.from_numpy(np.asarray(co[s : s + batch_size], dtype=np.float32)).to(device)
            xp = torch.from_numpy(np.asarray(p[s : s + batch_size], dtype=np.float32)).to(device)
            pref, _ = model.encode_prefix(xt, xc, xtr, xco, xp)
            preds.extend(
                model.generate_captions(
                    pref, tok, num_beams=num_beams, no_repeat_ngram_size=no_repeat_ngram_size
                )
            )
    ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(t))
    return preds, round(ms, 2)


def _eval_and_dump_job(job: RefinedJob, out: Path, models_dir: Path) -> None:
    import numpy as np
    import torch

    from online_lvc_pt.c1_arch_loader import load_c1_person_checkpoint
    from online_lvc_pt.c1_person_model import encode_coco_nearby_multihot
    from online_lvc_pt.infra.pose_vitpose import camera_invariant_pose_features
    from online_lvc_pt.wimans_bench import score_captions

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = models_dir / f"{job.stem}.pt"
    loaded = load_c1_person_checkpoint(ckpt, device=device, verify_provenance=False)
    model, tok, st = loaded.model, loaded.tokenizer, loaded.norm_stats

    with np.load(CACHE_NPZ, allow_pickle=False) as z:
        t, c, tr, co, p = (z[f"va_{k}"] for k in KEYS)
    decode_preds: dict[str, list[str]] = {}
    decode_ms: dict[str, float] = {}
    for beams, nr in DECODE_CONFIGS:
        key = f"b{beams}_nr{nr}"
        preds, ms = _generate_with_decode(
            model, tok, t, c, tr, co, p, device, num_beams=beams, no_repeat_ngram_size=nr
        )
        decode_preds[key] = preds
        decode_ms[key] = ms

    payload: dict[str, Any] = {
        "job": job.label,
        "stem": job.stem,
        "arch": job.arch,
        "arm_tag": job.arm_tag,
        "seed": job.seed,
        "fixed_val_decodes": decode_preds,
        "fixed_val_ms": decode_ms,
    }

    norm_np = {
        k: v.detach().cpu().numpy().reshape(1, 1, -1) for k, v in st.items() if v is not None
    }

    # Optional WiMANS scoring (bundled 11 MB npz)
    wim_npz = WIMANS_DIR / "wimans_bench_tubes.npz"
    wim_jl = WIMANS_DIR / "wimans_bench_tubes.jsonl"
    if wim_npz.is_file() and wim_jl.is_file():
        tubes = [json.loads(ln) for ln in wim_jl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        with np.load(wim_npz, allow_pickle=False) as z:
            raw = {k: z[k].astype(np.float32) for k in ("tight_cls", "ctx_cls", "pose_raw", "traj")}
        kin = camera_invariant_pose_features(torch.from_numpy(raw["pose_raw"])).numpy()
        wt = (raw["tight_cls"] - norm_np["tight_mean"]) / norm_np["tight_std"]
        wc = (raw["ctx_cls"] - norm_np["ctx_mean"]) / norm_np["ctx_std"]
        wp = (kin - norm_np["pose_mean"]) / norm_np["pose_std"]
        wco = np.stack([encode_coco_nearby_multihot(x["coco_nearby"]) for x in tubes])
        w_res: dict[str, Any] = {}
        for beams, nr in ((2, 3), (4, 3)):
            key = f"b{beams}_nr{nr}"
            caps_l, _ = _generate_with_decode(
                model, tok, wt, wc, raw["traj"], wco, wp, device, num_beams=beams, no_repeat_ngram_size=nr
            )
            cmap = {x["tube_id"]: cap for x, cap in zip(tubes, caps_l, strict=True)}
            w_res[key] = score_captions(tubes, cmap)
        payload["wimans"] = w_res

    # Optional MSR-VTT 67 one-person clips (bundled 2 MB npz)
    msr_npz = MSRVTT_DIR / "test_set.npz"
    msr_jl = MSRVTT_DIR / "test_set.jsonl"
    if msr_npz.is_file() and msr_jl.is_file():
        mrows = [json.loads(ln) for ln in msr_jl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        with np.load(msr_npz, allow_pickle=False) as z:
            raw = {k: z[k].astype(np.float32) for k in ("tight_cls", "ctx_cls", "pose_raw", "traj")}
        kin = camera_invariant_pose_features(torch.from_numpy(raw["pose_raw"])).numpy()
        mt = (raw["tight_cls"] - norm_np["tight_mean"]) / norm_np["tight_std"]
        mc = (raw["ctx_cls"] - norm_np["ctx_mean"]) / norm_np["ctx_std"]
        mp = (kin - norm_np["pose_mean"]) / norm_np["pose_std"]
        mco = np.stack([encode_coco_nearby_multihot(x.get("coco_nearby", [])) for x in mrows])
        m_caps: dict[str, list[str]] = {}
        for beams, nr in ((2, 3), (4, 3)):
            key = f"b{beams}_nr{nr}"
            cl, _ = _generate_with_decode(
                model, tok, mt, mc, raw["traj"], mco, mp, device, num_beams=beams, no_repeat_ngram_size=nr
            )
            m_caps[key] = cl
        payload["msrvtt_captions"] = m_caps

    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"eval_{job.label}.json.tmp"
    dst = out / f"eval_{job.label}.json"
    tmp.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
    os.replace(tmp, dst)
    shutil.copy2(ckpt, out / ckpt.name)


def run_job(job: RefinedJob, out: Path, models_dir: Path, *, smoke: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "scripts.train_pt_c1_person_arch",
        "--arch", job.arch,
        "--seed", str(job.seed),
        "--lr-mult", f"{job.lr_mult:g}",
        "--fraction", f"{job.fraction:g}",
        "--epochs", str(job.epochs),
        "--batch-size", "48",
        "--warmup-epochs", "1.0",
        "--dropout", "0.30",
        "--dec-dropout", "0.25",
        "--word-dropout", "0.15",
        "--weight-decay", "0.05",
        "--label-smoothing", "0.08",
        "--patience-evals", "0" if smoke else "4",
        "--run-tag", job.arm_tag,
        "--out-dir", str(models_dir),
    ]
    if job.arm_tag == "T2":
        cmd.extend(["--extra-data-dir", str(EXTRA_DIR), "--sit-stand-weight", "0.20"])
    subprocess.run(cmd, check=True)
    shutil.copy2(models_dir / f"{job.stem}.json", out / f"{job.stem}.json")
    _eval_and_dump_job(job, out, models_dir)


def _exec_gpu_job(job: RefinedJob, gpu: int, work: Path, out: Path, models_dir: Path, *, smoke: bool) -> str:
    t0 = time.monotonic()
    log(f"START {job.label} on GPU {gpu}")
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTHONUTF8": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    }
    cmd = [
        sys.executable, "-m", "scripts.kaggle_pt_c1_refined_runner",
        "--job", job.arch, job.arm_tag, str(job.seed), f"{job.lr_mult:g}",
        "--epochs", str(job.epochs), "--fraction", f"{job.fraction:g}",
        "--out", str(out), "--models-dir", str(models_dir),
    ]
    if smoke:
        cmd.append("--smoke")
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / f"log_{job.label}.txt"
    with log_path.open("w", encoding="utf-8") as fh:
        code = subprocess.run(cmd, cwd=work, env=env, stdout=fh, stderr=subprocess.STDOUT, check=False).returncode
    msg = f"{'ok' if code == 0 else f'failed ({code})'} in {(time.monotonic() - t0) / 60.0:.1f} min"
    log(f"END {job.label}: {msg}")
    if code:
        log(log_path.read_text(encoding="utf-8")[-2000:])
    return msg


def run_wave(
    jobs: list[RefinedJob], work: Path, out: Path, n_gpus: int, start_t: float, *, smoke: bool = False
) -> dict[str, str]:
    todo: queue.Queue[RefinedJob] = queue.Queue()
    for j in jobs:
        todo.put(j)
    status: dict[str, str] = {}
    lock = threading.Lock()
    models_dir = Path("output/pt_c1_refined/smoke_models") if smoke else MODELS_DIR

    def worker(gpu: int) -> None:
        while True:
            try:
                job = todo.get_nowait()
            except queue.Empty:
                return
            if (time.monotonic() - start_t) / 60.0 > LAST_START_MIN:
                msg = "skipped: too late to start"
            else:
                msg = _exec_gpu_job(job, gpu, work, out, models_dir, smoke=smoke)
            with lock:
                status[job.label] = msg

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(max(1, n_gpus))]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return status


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--job", nargs=4, metavar=("ARCH", "ARM_TAG", "SEED", "LR_MULT"))
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.job:
        arch, arm_tag, seed_s, lr_s = args.job
        run_job(
            RefinedJob(arch, arm_tag, int(seed_s), float(lr_s), epochs=args.epochs, fraction=args.fraction),
            args.out,
            args.models_dir,
            smoke=args.smoke,
        )
        return 0

    start_t = time.monotonic()
    log("Unpacking & verifying Kaggle dataset integrity...")
    work = unpack(Path("/kaggle/input"), WORK)
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        import transformers
        need_install = transformers.__version__ != TRANSFORMERS.split("==")[1]
    except ImportError:
        need_install = True
    if need_install:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", TRANSFORMERS], check=True)

    import torch
    n_gpus = max(1, torch.cuda.device_count())
    log(f"Detected {n_gpus} CUDA device(s).")

    # 1. Smoke wave (fail fast)
    smoke_jobs = [
        RefinedJob("A_gru", "T1", 42, 0.5, epochs=2, fraction=0.05),
        RefinedJob("B_transformer", "T1", 42, 2.0, epochs=2, fraction=0.05),
        RefinedJob("A_gru", "T2", 42, 0.5, epochs=2, fraction=0.05),
        RefinedJob("B_transformer", "T2", 42, 2.0, epochs=2, fraction=0.05),
    ]
    smoke_out = OUT / "smoke"
    smoke_out.mkdir(parents=True, exist_ok=True)
    smoke_status = run_wave(smoke_jobs, work, smoke_out, n_gpus, start_t, smoke=True)
    (smoke_out / "STATUS.json").write_text(json.dumps(smoke_status, indent=1), encoding="utf-8", newline="\n")
    bad = [k for k, v in smoke_status.items() if not v.startswith("ok")]
    if bad:
        raise RuntimeError(f"Smoke wave failed: {bad}")

    # 2. Full wave (4 arms x 3 seeds = 12 jobs across 2x T4)
    full_jobs = [
        RefinedJob(arch, arm_tag, seed, lr_mult, epochs=24, fraction=1.0)
        for arm_tag in ("T1", "T2")
        for seed in SEEDS
        for arch, lr_mult in (("A_gru", 0.5), ("B_transformer", 2.0))
    ]
    status = run_wave(full_jobs, work, OUT, n_gpus, start_t, smoke=False)
    summary = {
        "smoke": smoke_status,
        "full": status,
        "elapsed_min": round((time.monotonic() - start_t) / 60.0, 2),
    }
    (OUT / "RUN_SUMMARY.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    log(f"DONE in {summary['elapsed_min']} min: {status}")
    return 0 if all(v.startswith("ok") for v in status.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
