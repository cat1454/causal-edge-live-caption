"""Generic Kaggle runner for C1-Person: trains and captions the jobs listed in JOBS.json of the package, one process per GPU.

JOBS.json: {"jobs": [[arm, seed], ...], "train": {arm: [module, args...]}, "ckpt": {arm: "path with {seed}"}}.
Unpacking and captioning come from scripts/kaggle_pt_c1_v8_runner.py of the same package. No scoring here.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

MODULE = "scripts.kaggle_pt_c1_runner"
PLAN = "JOBS.json"
OUT = Path("/kaggle/working/out")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def job(plan: dict[str, Any], arm: str, seed: int, out: Path) -> None:
    from scripts import kaggle_pt_c1_v8_runner as base

    if arm in plan["train"]:
        subprocess.run([sys.executable, "-m", *plan["train"][arm], "--seed", str(seed)], check=True)
    base.CKPT = plan["ckpt"]
    base.caption_job(arm, seed, out)


def run_jobs(jobs: list[list[Any]], work: Path, out: Path, n_gpus: int) -> dict[str, str]:
    """One worker per GPU takes jobs from a shared list; a failed job does not stop the others."""
    todo: queue.Queue[list[Any]] = queue.Queue()
    for item in jobs:
        todo.put(item)
    status: dict[str, str] = {}

    def worker(gpu: int) -> None:
        while True:
            try:
                arm, seed = todo.get_nowait()
            except queue.Empty:
                return
            name, t0 = f"{arm}_s{seed}", time.monotonic()
            log(f"START {name} on GPU {gpu}")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUTF8": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
            with (out / f"log_{name}.txt").open("w", encoding="utf-8") as f:
                cmd = [sys.executable, "-m", MODULE, "--job", arm, str(seed), "--out", str(out)]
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
        job(json.loads(Path(PLAN).read_text(encoding="utf-8")), args.job[0], int(args.job[1]), args.out)
        return 0
    found = sorted(Path("/kaggle/input").rglob(PLAN))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one {PLAN}, found {len(found)}")
    sys.path.insert(0, str(found[0].parent))
    from scripts import kaggle_pt_c1_v8_runner as base

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", base.TRANSFORMERS], check=True)
    import torch

    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        raise RuntimeError("no GPU in this session")
    args.out.mkdir(parents=True, exist_ok=True)
    work = base.unpack(Path("/kaggle/input"), base.WORK)
    jobs = json.loads((work / PLAN).read_text(encoding="utf-8"))["jobs"]
    log(f"package ok, {n_gpus} x {torch.cuda.get_device_name(0)}, {len(jobs)} jobs")
    status = run_jobs(jobs, work, args.out, n_gpus)
    (args.out / "STATUS.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    log(json.dumps(status))
    return 0 if len(status) == len(jobs) and all(s.startswith("ok") for s in status.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
