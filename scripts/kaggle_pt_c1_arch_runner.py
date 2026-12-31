"""Kaggle 2x T4 (FP16, 0 CU): Stage-1 architecture comparison runner: a smoke wave, then 4 waves. No Java scoring here.

  python kaggle_pt_c1_arch_runner.py                                    # on Kaggle: unpack, verify sha256, run waves
  python -m scripts.kaggle_pt_c1_arch_runner --job B_transformer 42 1 1 # run one job locally/on worker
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
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MANIFEST = "PACKAGE_MANIFEST.json"
WORK, OUT = Path("/tmp/c1_arch"), Path("/kaggle/working/out")
MODELS_SUBDIR = Path("output/pt_c1_arch/models")
CACHE_NPZ = Path("output/pt_n4_v5/models/n4_v5_packed_cache.npz")
TRANSFORMERS = "transformers==5.2.0"
LAST_START_MIN = 600.0
WAVE1_ARMS = ("A_gru", "B_transformer", "C_gpt2_top2")
LR_MULTS = (0.5, 1.0, 2.0)
SEEDS = (42, 102, 202)
FRACTIONS = (0.25, 0.5)
KEYS = ("t", "c", "tr", "co", "p")
SMOKE_ARMS = (*WAVE1_ARMS, "C_gpt2_all6")
SMOKE_FRACTION, SMOKE_EPOCHS = 0.05, 2
SMOKE_MODELS_SUBDIR = Path("output/pt_c1_arch/smoke_models")


def run_stem(arch: str, seed: int, lr_mult: float, fraction: float) -> str:
    return f"{arch}_s{seed}_lr{lr_mult:g}_f{fraction:g}"


@dataclass(frozen=True)
class JobSpec:
    arch: str
    seed: int
    lr_mult: float
    fraction: float = 1.0
    final: bool = False
    caption_only: bool = False

    @property
    def name(self) -> str:
        tag = "_cap" if self.caption_only else ""
        return f"{run_stem(self.arch, self.seed, self.lr_mult, self.fraction)}{tag}"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def unpack(inputs: Path, work: Path) -> Path:
    """Copy the package to `work` and verify every file against `PACKAGE_MANIFEST.json` sha256."""
    found = sorted(inputs.rglob(MANIFEST))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one {MANIFEST} under {inputs}, found {len(found)}")
    shutil.copytree(found[0].parent, work, dirs_exist_ok=True)
    files = json.loads((work / MANIFEST).read_text(encoding="utf-8"))["sha256"]
    bad = [f for f, h in files.items() if not (work / f).is_file() or hashlib.sha256((work / f).read_bytes()).hexdigest() != h]
    if bad:
        raise RuntimeError(f"{len(bad)} package files are missing or changed: {bad[:5]}")
    return work


def choose_lr_mult(scores_by_mult: dict[float, float]) -> float:
    """Pick multiplier with highest selection score; ties go to the smaller rate (CRITERIA.json)."""
    if not scores_by_mult:
        raise ValueError("scores_by_mult must be non-empty")
    return max(scores_by_mult.items(), key=lambda kv: (float(kv[1]), -float(kv[0])))[0]


def select_wave1_lrs(
    out: Path,
    wave1_status: dict[str, str],
) -> tuple[dict[str, float], dict[str, str], dict[str, dict[str, float]]]:
    """Read wave-1 JSONs; skip any arm with a failed/missing wave-1 job and choose best LR for the rest."""
    chosen: dict[str, float] = {}
    skipped: dict[str, str] = {}
    scores: dict[str, dict[str, float]] = {}
    for arm in WAVE1_ARMS:
        arm_scores: dict[float, float] = {}
        failed: list[str] = []
        for mult in LR_MULTS:
            stem = run_stem(arm, 42, mult, 1.0)
            st = wave1_status.get(stem, "missing")
            jp = out / f"{stem}.json"
            if not st.startswith("ok") or not jp.is_file():
                failed.append(f"lr={mult:g} ({st})")
                continue
            arm_scores[mult] = float(json.loads(jp.read_text(encoding="utf-8"))["selection_score"])
        if failed:
            skipped[arm] = f"skipped: wave-1 failed ({', '.join(failed)})"
            continue
        scores[arm] = {f"{m:g}": sc for m, sc in arm_scores.items()}
        chosen[arm] = choose_lr_mult(arm_scores)
    if "C_gpt2_top2" in chosen:
        chosen["C_gpt2_all6"] = chosen["C_gpt2_top2"]
    else:
        skipped["C_gpt2_all6"] = "skipped: C_gpt2_top2 failed in wave 1"
    return chosen, skipped, scores


def caption_final_job(spec: JobSpec, out: Path, models_dir: Path = MODELS_SUBDIR) -> None:
    """Write Fixed-Val captions for all 8 prefixes k=1..8 and batched ms/person; copy checkpoint to `out`."""
    import numpy as np
    import torch
    import transformers

    from scripts.eval_pt_c1_person_v5_paper_suite import (
        T_STEPS,
        free,
        generate,
        prefix_view,
        traj_prefix_view,
    )
    from scripts.train_pt_c1_person_arch import load_arch_checkpoint
    from scripts.train_pt_c1_person_v5 import amp_dtype

    device = "cuda" if torch.cuda.is_available() else "cpu"
    stem = run_stem(spec.arch, spec.seed, spec.lr_mult, spec.fraction)
    ckpt = models_dir / f"{stem}.pt"
    lm = load_arch_checkpoint(ckpt, device)
    prefixes: dict[str, list[str]] = {}
    ms_full = 0.0
    with np.load(CACHE_NPZ, allow_pickle=False) as z:
        t, c, tr, co, p = (z[f"va_{k}"] for k in KEYS)
    for k in range(1, T_STEPS + 1):
        preds, ms = generate(lm, prefix_view(t, k), prefix_view(c, k), traj_prefix_view(tr, k), co, prefix_view(p, k), device)
        prefixes[str(k)] = preds
        if k == T_STEPS:
            ms_full = ms
    free(lm)
    payload = {
        "arch": spec.arch,
        "seed": spec.seed,
        "lr_mult": spec.lr_mult,
        "fraction": spec.fraction,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "train_dtype": str(amp_dtype(device)) if device == "cuda" else "torch.float32",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "ms_per_person": round(ms_full, 2),
        "fixed_val": prefixes[str(T_STEPS)],
        "prefixes": prefixes,
    }
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"captions_{spec.arch}_s{spec.seed}.json.tmp"
    dst = out / f"captions_{spec.arch}_s{spec.seed}.json"
    tmp.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
    os.replace(tmp, dst)
    shutil.copy2(ckpt, out / ckpt.name)


def run_single_job(spec: JobSpec, out: Path, epochs: int = 30, models_dir: Path = MODELS_SUBDIR) -> None:
    stem = run_stem(spec.arch, spec.seed, spec.lr_mult, spec.fraction)
    out.mkdir(parents=True, exist_ok=True)
    if not spec.caption_only:
        cmd = [
            sys.executable, "-m", "scripts.train_pt_c1_person_arch",
            "--arch", spec.arch, "--seed", str(spec.seed),
            "--lr-mult", f"{spec.lr_mult:g}", "--fraction", f"{spec.fraction:g}",
            "--epochs", str(epochs), "--out-dir", str(models_dir),
        ]
        subprocess.run(cmd, check=True)
        shutil.copy2(models_dir / f"{stem}.json", out / f"{stem}.json")
    if spec.final:
        caption_final_job(spec, out, models_dir)


def _exec_gpu_job(spec: JobSpec, gpu: int, work: Path, out: Path, epochs: int, models_dir: Path) -> str:
    t0 = time.monotonic()
    log(f"START {spec.name} on GPU {gpu}")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUTF8": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    cmd = [
        sys.executable, "-m", "scripts.kaggle_pt_c1_arch_runner",
        "--job", spec.arch, str(spec.seed), f"{spec.lr_mult:g}", f"{spec.fraction:g}",
        "--out", str(out), "--epochs", str(epochs), "--models-dir", str(models_dir),
    ]
    if spec.final:
        cmd.append("--final")
    if spec.caption_only:
        cmd.append("--caption-only")
    log_path = out / f"log_{spec.name}.txt"
    with log_path.open("w", encoding="utf-8") as fh:
        code = subprocess.run(cmd, cwd=work, env=env, stdout=fh, stderr=subprocess.STDOUT, check=False).returncode
    msg = f"{'ok' if code == 0 else f'failed ({code})'} in {(time.monotonic() - t0) / 60.0:.1f} min"
    log(f"END {spec.name}: {msg}")
    if code:
        log(log_path.read_text(encoding="utf-8")[-2000:])
    return msg


def run_wave_on_gpus(
    jobs: list[JobSpec],
    work: Path,
    out: Path,
    n_gpus: int,
    start_time: float,
    *,
    last_start_min: float = LAST_START_MIN,
    epochs: int = 30,
    models_dir: Path = MODELS_SUBDIR,
) -> dict[str, str]:
    """Run one wave across `n_gpus` workers (one process per GPU); a failed job never stops the others."""
    todo: queue.Queue[JobSpec] = queue.Queue()
    for spec in jobs:
        todo.put(spec)
    status: dict[str, str] = {}
    lock = threading.Lock()

    def worker(gpu: int) -> None:
        while True:
            try:
                spec = todo.get_nowait()
            except queue.Empty:
                return
            if (time.monotonic() - start_time) / 60.0 > last_start_min:
                msg = "skipped: too late to start"
            else:
                msg = _exec_gpu_job(spec, gpu, work, out, epochs, models_dir)
            with lock:
                status[spec.name] = msg

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(max(1, n_gpus))]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return status


def run_smoke_wave(smoke_out: Path, wave_executor: Callable[[list[JobSpec]], dict[str, str]]) -> dict[str, str]:
    """Train, caption and reload every arm briefly; raise if any job fails so that no long run starts."""
    smoke_out.mkdir(parents=True, exist_ok=True)
    status = wave_executor([JobSpec(arm, 42, 1.0, SMOKE_FRACTION, final=True) for arm in SMOKE_ARMS])
    (smoke_out / "STATUS.json").write_text(json.dumps(status, indent=1), encoding="utf-8", newline="\n")
    bad = [name for name, msg in status.items() if not msg.startswith("ok")]
    if bad or len(status) != len(SMOKE_ARMS):
        raise RuntimeError(f"smoke wave failed: {bad or status}")
    for ckpt in smoke_out.glob("*.pt"):
        ckpt.unlink()
    return status


def run_all_waves(
    out: Path,
    wave_executor: Callable[[list[JobSpec]], dict[str, str]],
) -> dict[str, Any]:
    """Orchestrate the 4 waves sequentially, enforcing LR choice and wave-1 failure skipping."""
    out.mkdir(parents=True, exist_ok=True)
    all_status: dict[str, str] = {}
    chosen_lr: dict[str, float] = {}
    skipped_arms: dict[str, str] = {}

    def run_wave(jobs: list[JobSpec]) -> None:
        if jobs:
            all_status.update(wave_executor(jobs))
        _write_status()

    def _write_status() -> dict[str, Any]:
        report = {"jobs": all_status, "chosen_lr": chosen_lr, "skipped_arms": skipped_arms}
        (out / "STATUS.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
        return report

    w1_jobs = [JobSpec(arm, 42, mult, 1.0, final=False) for arm in WAVE1_ARMS for mult in LR_MULTS]
    run_wave(w1_jobs)

    chosen_lr, skipped_arms, wave1_scores = select_wave1_lrs(out, all_status)
    lr_payload = {"chosen_lr": chosen_lr, "wave1_scores": wave1_scores, "skipped_arms": skipped_arms}
    (out / "LR_CHOICE.json").write_text(json.dumps(lr_payload, indent=1), encoding="utf-8", newline="\n")

    surviving = [arm for arm in WAVE1_ARMS if arm in chosen_lr]
    w2_jobs = [
        *[JobSpec(arm, 42, chosen_lr[arm], 1.0, final=True, caption_only=True) for arm in surviving],
        *[JobSpec(arm, sd, chosen_lr[arm], 1.0, final=True) for arm in surviving for sd in (102, 202)],
    ]
    run_wave(w2_jobs)

    if "C_gpt2_all6" in chosen_lr:
        w3_jobs = [JobSpec("C_gpt2_all6", sd, chosen_lr["C_gpt2_all6"], 1.0, final=True) for sd in SEEDS]
        run_wave(w3_jobs)

    w4_jobs = [JobSpec(arm, 42, chosen_lr[arm], frac, final=False) for arm in surviving for frac in FRACTIONS]
    run_wave(w4_jobs)
    return _write_status()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--job", nargs=4, metavar=("ARCH", "SEED", "LR_MULT", "FRACTION"))
    ap.add_argument("--final", action="store_true", help="Caption all 8 prefixes and copy checkpoint to --out")
    ap.add_argument("--caption-only", action="store_true", help="Skip training and only caption/copy existing checkpoint")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--models-dir", type=Path, default=MODELS_SUBDIR)
    args = ap.parse_args()
    if args.job:
        spec = JobSpec(args.job[0], int(args.job[1]), float(args.job[2]), float(args.job[3]), args.final, args.caption_only)
        run_single_job(spec, args.out, epochs=args.epochs, models_dir=args.models_dir)
        return 0
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", TRANSFORMERS], check=True)
    import torch

    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        raise RuntimeError("no GPU in this session")
    args.out.mkdir(parents=True, exist_ok=True)
    work = unpack(Path("/kaggle/input"), WORK)
    log(f"package ok, {n_gpus} x {torch.cuda.get_device_name(0)}")
    start_time = time.monotonic()
    smoke_out = args.out / "smoke"
    run_smoke_wave(
        smoke_out,
        lambda jobs: run_wave_on_gpus(
            jobs, work, smoke_out, n_gpus, start_time, epochs=SMOKE_EPOCHS, models_dir=SMOKE_MODELS_SUBDIR
        ),
    )
    log("smoke wave ok, starting the real runs")
    report = run_all_waves(
        args.out,
        lambda jobs: run_wave_on_gpus(jobs, work, args.out, n_gpus, start_time, epochs=args.epochs),
    )
    log(json.dumps(report))
    ok = not report["skipped_arms"] and all(s.startswith("ok") for s in report["jobs"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
