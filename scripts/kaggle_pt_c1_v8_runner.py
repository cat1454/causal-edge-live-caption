"""Kaggle 2x T4 (FP16, 0 CU): retrain v7-daily and v8-direction on three seeds and write their captions. No scoring here.

Six jobs (arm x seed) are shared by the two GPUs, one process per GPU. Every job trains, then captions N4-Fixed-Val, the action
holdout and WiMANS. The v5 s102 checkpoint is captioned as an environment check against the captions made locally.
Locked-Test is not in the package.

  python kaggle_pt_c1_v8_runner.py                      # on Kaggle: unpack, check hashes, run all jobs
  python -m scripts.kaggle_pt_c1_v8_runner --job v8 42  # one job, from the package folder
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
from pathlib import Path
from typing import Any

MANIFEST = "PACKAGE_MANIFEST.json"
WORK, OUT = Path("/tmp/c1_v8"), Path("/kaggle/working/out")
JOBS = (("v5", 102), ("v8", 42), ("v7", 42), ("v8", 102), ("v7", 102), ("v8", 202), ("v7", 202))
TRANSFORMERS = "transformers==5.2.0"
LAST_START_MIN = 480.0
TRAIN = {
    "v7": ["scripts.train_pt_c1_person_v7_daily"],
    "v8": ["scripts.train_pt_c1_person_v8_direction", "--arm", "template_mix"],
}
CKPT = {
    "v5": "output/pt_n4_v5/models/c1_person_v5_distilgpt2_s{seed}.pt",
    "v7": "output/pt_c1_v7_daily/c1_person_v7daily_distilgpt2_s{seed}.pt",
    "v8": "output/pt_c1_v8_direction/c1_person_v8template_mix_distilgpt2_s{seed}.pt",
}
KEYS = ("t", "c", "tr", "co", "p")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def unpack(inputs: Path, work: Path) -> Path:
    """Copy the package next to the kernel and compare every file with the manifest."""
    found = sorted(inputs.rglob(MANIFEST))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one {MANIFEST} under {inputs}, found {len(found)}")
    shutil.copytree(found[0].parent, work, dirs_exist_ok=True)
    files = json.loads((work / MANIFEST).read_text(encoding="utf-8"))["sha256"]
    bad = [f for f, h in files.items() if not (work / f).is_file() or hashlib.sha256((work / f).read_bytes()).hexdigest() != h]
    if bad:
        raise RuntimeError(f"{len(bad)} package files are missing or changed: {bad[:5]}")
    return work


def caption_job(arm: str, seed: int, out: Path) -> None:
    import numpy as np
    import torch
    import transformers

    from scripts.eval_pt_c1_person_v5_paper_suite import generate
    from scripts.eval_pt_wimans_bench import caption_tubes, load_checkpoint, load_tubes
    from scripts.train_pt_c1_person_v5 import amp_dtype

    device, ckpt = "cuda" if torch.cuda.is_available() else "cpu", Path(CKPT[arm].format(seed=seed))
    lm, _ = load_checkpoint(ckpt, device)
    result: dict[str, Any] = {"arm": arm, "seed": seed, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                              "train_dtype": str(amp_dtype(device)), "torch": torch.__version__, "transformers": transformers.__version__}
    with np.load("output/pt_n4_v5/models/n4_v5_packed_cache.npz") as z:
        result["fixed_val"], result["ms_per_person"] = generate(lm, *(z[f"va_{k}"] for k in KEYS), device)
    with np.load("output/pt_c1_v7_daily/holdout.npz") as z:
        result["holdout"], _ = generate(lm, *(z[k] for k in KEYS), device)
    bench = Path("wimans_bench")
    result["wimans"] = caption_tubes(ckpt, bench, load_tubes(bench), device)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"captions_{arm}_s{seed}.json").write_text(json.dumps(result), encoding="utf-8")
    if arm != "v5":
        shutil.copy2(ckpt, out / ckpt.name)


def job(arm: str, seed: int, out: Path) -> None:
    if arm in TRAIN:
        subprocess.run([sys.executable, "-m", *TRAIN[arm], "--seed", str(seed)], check=True)
    caption_job(arm, seed, out)


def run_jobs(work: Path, out: Path, n_gpus: int) -> dict[str, str]:
    """One worker per GPU takes jobs from a shared list; a failed job does not stop the others."""
    todo: queue.Queue[tuple[str, int]] = queue.Queue()
    for item in JOBS:
        todo.put(item)
    start, status = time.monotonic(), {}

    def worker(gpu: int) -> None:
        while True:
            try:
                arm, seed = todo.get_nowait()
            except queue.Empty:
                return
            name, t0 = f"{arm}_s{seed}", time.monotonic()
            if (t0 - start) / 60 > LAST_START_MIN:
                status[name] = "skipped: too late to start"
                continue
            log(f"START {name} on GPU {gpu}")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUTF8": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
            with (out / f"log_{name}.txt").open("w", encoding="utf-8") as f:
                cmd = [sys.executable, "-m", "scripts.kaggle_pt_c1_v8_runner", "--job", arm, str(seed), "--out", str(out)]
                code = subprocess.run(cmd, cwd=work, env=env, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
            status[name] = f"{'ok' if code == 0 else f'failed ({code})'} in {(time.monotonic() - t0) / 60:.1f} min"
            log(f"END {name}: {status[name]}")
            if code:
                log((out / f"log_{name}.txt").read_text(encoding="utf-8")[-3000:])

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(n_gpus)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return status


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--job", nargs=2, metavar=("ARM", "SEED"))
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if args.job:
        job(args.job[0], int(args.job[1]), args.out)
        return 0
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", TRANSFORMERS], check=True)
    import torch

    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        raise RuntimeError("no GPU in this session")
    args.out.mkdir(parents=True, exist_ok=True)
    work = unpack(Path("/kaggle/input"), WORK)
    log(f"package ok, {n_gpus} x {torch.cuda.get_device_name(0)}")
    status = run_jobs(work, args.out, n_gpus)
    (args.out / "STATUS.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    log(json.dumps(status))
    return 0 if all(s.startswith("ok") for s in status.values()) and len(status) == len(JOBS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
