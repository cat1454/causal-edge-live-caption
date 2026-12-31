"""Kaggle 2x T4 (FP16, 0 CU): Stage-2 CLIP top-2 fine-tuning runner (Wave 0 smoke + Wave 1 full 6 jobs).

  python kaggle_pt_c1_stage2_runner.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
EXCLUDED_LOCAL_REL = "data/EXCLUDED_LOCAL.json"
WORK = Path("/kaggle/tmp/c1_stage2") if Path("/kaggle/tmp").is_dir() else Path("/tmp/c1_stage2")
OUT = Path("/kaggle/working/out")
CACHE_DIR_REL = Path("output/pt_n4_v5/models")
TRANSFORMERS = "transformers==5.2.0"
LAST_START_MIN = 600.0
MAX_EST_EPOCH_MIN = 25.0
SMOKE_FRACTION, SMOKE_EPOCHS = 0.03, 1
FULL_EPOCHS, BATCH_SIZE = 6, 48
ARMS = ("D_cliptune", "D_control")
SEEDS = (42, 102, 202)


@dataclass(frozen=True)
class Stage2Job:
    arm: str
    seed: int
    epochs: int = FULL_EPOCHS
    fraction: float = 1.0

    @property
    def name(self) -> str:
        return f"{self.arm}_s{self.seed}"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def unpack_and_verify(inputs: Path, work: Path) -> Path:
    """Copy packaged code+cache dataset to `work` and verify sha256 of every manifest entry."""
    found = sorted(inputs.rglob(MANIFEST))
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one {MANIFEST} under {inputs}, found {len(found)}")
    shutil.copytree(found[0].parent, work, dirs_exist_ok=True)
    files = json.loads((work / MANIFEST).read_text(encoding="utf-8"))["sha256"]
    bad = [f for f, h in files.items() if not (work / f).is_file() or hashlib.sha256((work / f).read_bytes()).hexdigest() != h]
    if bad:
        raise RuntimeError(f"{len(bad)} package files failed sha256: {bad[:5]}")
    return work


def find_stage1_dir(inputs: Path) -> Path:
    """Locate the attached Stage-1 kernel output folder containing `A_gru_s42_lr0.5_f1.pt`."""
    hits = sorted(inputs.rglob("A_gru_s42_lr0.5_f1.pt"))
    if not hits:
        hits = sorted(inputs.rglob("A_gru_s42_lr*_f1.pt"))
    if not hits:
        raise FileNotFoundError(f"Could not find Stage-1 A_gru checkpoints under {inputs}")
    return hits[0].parent


def find_crops_root(inputs: Path) -> Path:
    """Locate the attached Part-1 kernel output folder containing `CROP_CHECK.json`, `COSINE.npz`, `crops/`."""
    for chk in sorted(inputs.rglob("CROP_CHECK.json")):
        base = chk.parent
        if (base / "COSINE.npz").is_file() and (base / "crops").is_dir():
            return base
    raise FileNotFoundError(f"Could not find Part-1 crops output (CROP_CHECK.json + COSINE.npz + crops/) under {inputs}")


def check_crop_gate(crops_root: Path, *, expected_exclude_local: bool | None = None) -> dict[str, Any]:
    """Verify Part-1 `CROP_CHECK.json` reports PASS (and matches `exclude_local` when given) before training."""
    chk_path = crops_root / "CROP_CHECK.json"
    if not chk_path.is_file():
        raise FileNotFoundError(f"Missing {chk_path}")
    payload = json.loads(chk_path.read_text(encoding="utf-8"))
    gate = payload.get("gate", {})
    if str(gate.get("decision", "")) != "PASS":
        raise RuntimeError(f"Part-1 CROP_CHECK.json did not PASS: {gate}")
    if expected_exclude_local is not None and bool(payload.get("exclude_local", False)) != expected_exclude_local:
        raise RuntimeError(
            f"exclude_local mismatch: stage2={expected_exclude_local} vs crops={bool(payload.get('exclude_local', False))}"
        )
    return payload


def estimate_full_epoch_minutes(smoke_summary: dict[str, Any], n_full_kept_train: int, batch_size: int = BATCH_SIZE) -> float:
    """Estimate minutes for one full `D_cliptune` epoch (train steps + Fixed-Val) from Wave 0 smoke timing."""
    sec_per_step = float(smoke_summary.get("sec_per_step", 0.0))
    smoke_rows = max(1, int(smoke_summary.get("n_train_rows", 1)))
    smoke_steps = max(1, math.ceil(smoke_rows / max(1, batch_size)))
    full_steps = max(1, math.ceil(max(1, n_full_kept_train) / max(1, batch_size)))
    hist = smoke_summary.get("history", [])
    ep1_min = float(hist[-1].get("minutes", 0.0)) if hist else float(smoke_summary.get("minutes", 0.0))
    smoke_train_min = (sec_per_step * smoke_steps) / 60.0
    val_min = max(0.0, ep1_min - smoke_train_min)
    return round((sec_per_step * full_steps) / 60.0 + val_min, 2)


def is_job_finished(out: Path, spec: Stage2Job) -> bool:
    return (out / f"{spec.name}.json").is_file() and (out / f"captions_{spec.name}.json").is_file()


def wave1_job_order(epochs: int = FULL_EPOCHS) -> list[Stage2Job]:
    """Return the 6 Wave-1 jobs with the three `D_cliptune` jobs scheduled first."""
    return [Stage2Job("D_cliptune", s, epochs=epochs) for s in SEEDS] + [
        Stage2Job("D_control", s, epochs=epochs) for s in SEEDS
    ]


def _exec_gpu_job(
    spec: Stage2Job, gpu: int, work: Path, crops_root: Path, stage1_dir: Path, out: Path,
) -> str:
    if is_job_finished(out, spec):
        log(f"SKIP {spec.name} (already finished)")
        return "ok (cached)"
    t0 = time.monotonic()
    log(f"START {spec.name} (ep={spec.epochs}, frac={spec.fraction:g}) on GPU {gpu}")
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "PYTHONPATH": str(work),
    }
    cmd = [
        sys.executable, "-m", "scripts.train_pt_c1_stage2_clip",
        "--arm", spec.arm, "--seed", str(spec.seed), "--epochs", str(spec.epochs),
        "--fraction", f"{spec.fraction:g}", "--batch-size", str(BATCH_SIZE),
        "--crops", str(crops_root), "--stage1", str(stage1_dir),
        "--cache-dir", str(work / CACHE_DIR_REL), "--out-dir", str(out),
    ]
    log_path = out / f"log_{spec.name}.txt"
    with log_path.open("w", encoding="utf-8") as fh:
        code = subprocess.run(cmd, cwd=work, env=env, stdout=fh, stderr=subprocess.STDOUT, check=False).returncode
    msg = f"{'ok' if code == 0 else f'failed ({code})'} in {(time.monotonic() - t0) / 60.0:.1f} min"
    log(f"END {spec.name}: {msg}")
    if code:
        log(f"--- LOG TAIL {spec.name} ---\n{log_path.read_text(encoding='utf-8')[-2000:]}")
    return msg


def run_wave_on_gpus(
    jobs: list[Stage2Job], work: Path, crops_root: Path, stage1_dir: Path, out: Path, n_gpus: int,
    start_time: float, *, last_start_min: float = LAST_START_MIN,
) -> dict[str, str]:
    """Run one wave across `n_gpus` workers (one process per GPU); a failed job never stops the others."""
    out.mkdir(parents=True, exist_ok=True)
    todo: queue.Queue[Stage2Job] = queue.Queue()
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
            if not is_job_finished(out, spec) and (time.monotonic() - start_time) / 60.0 > last_start_min:
                msg = "skipped: too late to start"
            else:
                msg = _exec_gpu_job(spec, gpu, work, crops_root, stage1_dir, out)
            with lock:
                status[spec.name] = msg

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(max(1, n_gpus))]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return status


def run_smoke_wave(
    smoke_out: Path,
    n_full_kept_train: int,
    wave_executor: Callable[[list[Stage2Job]], dict[str, str]],
    *,
    max_est_epoch_min: float = MAX_EST_EPOCH_MIN,
) -> dict[str, Any]:
    """Wave 0: run both arms at seed 42, 3% train, 1 epoch; enforce failure and 25-min speed gates."""
    smoke_out.mkdir(parents=True, exist_ok=True)
    jobs = [Stage2Job(arm, 42, epochs=SMOKE_EPOCHS, fraction=SMOKE_FRACTION) for arm in ARMS]
    status = wave_executor(jobs)
    bad = [j.name for j in jobs if not status.get(j.name, "").startswith("ok")]
    report: dict[str, Any] = {"jobs": status, "timing": {}, "est_cliptune_epoch_min": None}
    if bad:
        (smoke_out / "STATUS.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
        raise RuntimeError(f"Wave 0 smoke failed: {bad}")
    for spec in jobs:
        js = json.loads((smoke_out / f"{spec.name}.json").read_text(encoding="utf-8"))
        sec_s, peak_mb = float(js.get("sec_per_step", 0.0)), float(js.get("peak_mem_mb", 0.0))
        report["timing"][spec.name] = {"sec_per_step": sec_s, "peak_mem_mb": peak_mb}
        log(f"[SMOKE {spec.name}] sec/step={sec_s:.3f} peak_mem={peak_mb:.0f} MB")
    tune_js = json.loads((smoke_out / "D_cliptune_s42.json").read_text(encoding="utf-8"))
    est_min = estimate_full_epoch_minutes(tune_js, n_full_kept_train)
    report["est_cliptune_epoch_min"] = est_min
    (smoke_out / "STATUS.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    log(f"[SMOKE SPEED CHECK] Estimated full D_cliptune epoch: {est_min:.2f} min (limit {max_est_epoch_min:.1f} min)")
    if est_min > max_est_epoch_min:
        raise RuntimeError(
            f"Stopping before Wave 1: estimated D_cliptune epoch {est_min:.2f} min exceeds {max_est_epoch_min:.1f} min limit"
        )
    for ckpt in smoke_out.glob("*.pt"):
        ckpt.unlink()
    return report


def run_stage2_waves(
    out: Path,
    crops_root: Path,
    n_full_kept_train: int,
    smoke_executor: Callable[[list[Stage2Job]], dict[str, str]],
    wave1_executor: Callable[[list[Stage2Job]], dict[str, str]],
    *,
    epochs: int = FULL_EPOCHS,
    max_est_epoch_min: float = MAX_EST_EPOCH_MIN,
    expected_exclude_local: bool | None = None,
) -> dict[str, Any]:
    """Check Part-1 crop gate, run Wave 0 smoke (with speed gate), then Wave 1 (D_cliptune first)."""
    out.mkdir(parents=True, exist_ok=True)
    check_crop_gate(crops_root, expected_exclude_local=expected_exclude_local)
    shutil.copy2(crops_root / "CROP_CHECK.json", out / "CROP_CHECK.json")
    status_path = out / "STATUS.json"
    smoke_rep = run_smoke_wave(out / "smoke", n_full_kept_train, smoke_executor, max_est_epoch_min=max_est_epoch_min)
    report: dict[str, Any] = {"crop_gate": "PASS", "wave0_smoke": smoke_rep, "wave1_jobs": {}}
    if expected_exclude_local is not None:
        report["exclude_local"] = bool(expected_exclude_local)
    status_path.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    report["wave1_jobs"] = wave1_executor(wave1_job_order(epochs=epochs))
    status_path.write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    return report


def _seed_resume_from_inputs(inputs: Path, out: Path) -> None:
    """Copy any finished JSONs/checkpoints or `resume_*.pt` from an attached previous session into `out`."""
    out.mkdir(parents=True, exist_ok=True)
    patterns = ("D_*_s*.json", "captions_D_*_s*.json", "D_*_s*.pt", "resume_D_*_s*.pt")
    for pat in patterns:
        for src in sorted(inputs.rglob(pat)):
            if "smoke" in src.parts:
                continue
            dst = out / src.name
            if not dst.is_file():
                shutil.copy2(src, dst)


def _prefetch_clip_weights() -> None:
    from huggingface_hub import hf_hub_download

    from online_lvc_pt.infra.clip_encoder import CLIP_L14

    weights = hf_hub_download(CLIP_L14.name, "model.safetensors", revision=CLIP_L14.revision)
    CLIP_L14.verify(Path(weights))
    hf_hub_download(CLIP_L14.name, "config.json", revision=CLIP_L14.revision)
    log(f"Verified CLIP-L/14 weights sha256 ({CLIP_L14.revision[:8]})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--epochs", type=int, default=FULL_EPOCHS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    args = ap.parse_args()

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", TRANSFORMERS], check=True)
    work = unpack_and_verify(args.inputs, args.work)
    sys.path.insert(0, str(work))
    import torch

    from online_lvc_pt.c1_crop_dataset import select_kept_indices

    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        raise RuntimeError("No GPU available in this Kaggle session")
    crops_root = find_crops_root(args.inputs)
    stage1_dir = find_stage1_dir(args.inputs)
    exclude_local = bool(json.loads((work / MANIFEST).read_text(encoding="utf-8")).get("exclude_local", False))
    check_crop_gate(crops_root, expected_exclude_local=exclude_local)
    _seed_resume_from_inputs(args.inputs, args.out)
    if exclude_local and (work / EXCLUDED_LOCAL_REL).is_file():
        shutil.copy2(work / EXCLUDED_LOCAL_REL, args.out / "EXCLUDED_LOCAL.json")
    _prefetch_clip_weights()

    meta = json.loads((work / CACHE_DIR_REL / "n4_v5_packed_meta.json").read_text(encoding="utf-8"))
    kept_tr, dropped_tr = select_kept_indices("tr", len(meta["tr_caps"]), crops_root / "COSINE.npz")
    log(
        f"Package ok | {n_gpus}x {torch.cuda.get_device_name(0)} | exclude_local={exclude_local} | "
        f"kept_tr={len(kept_tr)} dropped_tr={len(dropped_tr)}"
    )
    start_time = time.monotonic()
    smoke_out = args.out / "smoke"
    report = run_stage2_waves(
        args.out, crops_root, len(kept_tr),
        lambda jobs: run_wave_on_gpus(jobs, work, crops_root, stage1_dir, smoke_out, n_gpus, start_time),
        lambda jobs: run_wave_on_gpus(jobs, work, crops_root, stage1_dir, args.out, n_gpus, start_time),
        epochs=args.epochs, expected_exclude_local=exclude_local,
    )
    log(json.dumps(report))
    return 0 if all(s.startswith("ok") for s in report["wave1_jobs"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
