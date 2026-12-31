"""Kaggle 2x T4, one run from frames to captions: extract the whole-frame features, check them, train the h2-scene seeds.

Training starts only if the feature check passes. No scoring here.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

MODULE, TRAIN = "scripts.kaggle_pt_c1_h2_train_runner", "scripts.train_pt_c1_person_h2_scene"
EXTRACT, BUILD = "scripts.kaggle_pt_c1_h2_scene_runner", "scripts.build_pt_c1_h2_scene_data"
SCENE, SEEDS, OUT = "output/pt_c1_h2_scene", (42, 102, 202), Path("/kaggle/working/out")
ROWS = {"tr": 7170, "va": 1203, "ex": 870, "ho": 428, "wi": 749}


def only(name: str) -> Path:
    found = list(Path("/kaggle/input").rglob(name))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one {name}, found {found}")
    return found[0]


def smoke(work: Path) -> None:
    """One short epoch on random scenes in a throw-away copy, so a code error shows in minutes instead of after the extraction."""
    import numpy as np

    trial, rng = work.with_name("c1_h2_smoke"), np.random.default_rng(0)
    shutil.copytree(work, trial)
    with np.load(trial / SCENE / "swaps.npz") as z:
        swaps = {k: z[k] for k in z.files}
    random = {p: rng.standard_normal((n, 8, 1024)).astype(np.float16) for p, n in ROWS.items()}
    np.savez(trial / SCENE / "scene.npz", **random, **swaps, mean=np.zeros((1, 1, 1024), np.float32), std=np.ones((1, 1, 1024), np.float32))
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONUTF8": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    subprocess.run([sys.executable, "-m", TRAIN, "--seed", "42", "--epochs", "1", "--limit", "64", "--out", str(trial / "out")], cwd=trial, env=env, check=True)
    shutil.rmtree(trial)


def scene_features(work: Path, n_gpus: int, out: Path) -> None:
    """Frames -> scene.npz in the work folder, with a copy of the features and the check in the output."""
    folder, source = work / SCENE, only("index.jsonl").parent
    for name in ("index.jsonl", "known.npz"):
        shutil.copy2(source / name, folder / name)
    if (source / "columns.zip").is_file():  # Kaggle unpacks some nested archives by itself
        shutil.unpack_archive(source / "columns.zip", folder / "columns")
    else:
        shutil.copytree(source / "columns", folder / "columns")
    shards = folder / "kaggle_out/out"
    shards.mkdir(parents=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    procs = [subprocess.Popen([sys.executable, "-m", EXTRACT, "--shard", str(k), str(n_gpus), "--out", str(shards)], cwd=work,
                              env={**env, "CUDA_VISIBLE_DEVICES": str(k)}) for k in range(n_gpus)]
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError("feature extraction failed")
    built = subprocess.run([sys.executable, "-m", BUILD], cwd=work, env=env, check=False)
    for path in (*shards.glob("*.npz"), folder / "SCENE_CHECK.json", folder / "scene.npz"):
        if path.is_file():
            shutil.copy2(path, out / path.name)
    if built.returncode:
        raise RuntimeError("the features failed the check; nothing is trained")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--job", nargs=2, metavar=("ARM", "SEED"))
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if args.job:
        return subprocess.run([sys.executable, "-m", TRAIN, "--seed", args.job[1], "--out", str(args.out)], check=False).returncode
    sys.path.insert(0, str(only("PACKAGE_MANIFEST.json").parent))
    from scripts import kaggle_pt_c1_runner as pool
    from scripts import kaggle_pt_c1_v8_runner as base

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", base.TRANSFORMERS], check=True)
    import torch

    args.out.mkdir(parents=True, exist_ok=True)
    work, n_gpus = base.unpack(Path("/kaggle/input"), base.WORK), torch.cuda.device_count()
    pool.log(f"package ok, {n_gpus} x {torch.cuda.get_device_name(0)}")
    smoke(work)
    pool.log("smoke run ok")
    scene_features(work, n_gpus, args.out)
    pool.MODULE = MODULE
    status = pool.run_jobs([["h2", s] for s in SEEDS], work, args.out, n_gpus)
    (args.out / "STATUS.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    pool.log(json.dumps(status))
    return 0 if len(status) == len(SEEDS) and all(s.startswith("ok") for s in status.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
