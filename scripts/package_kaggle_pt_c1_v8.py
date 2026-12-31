"""Build the private Kaggle dataset and the 2x T4 kernel that retrain v7-daily and v8-direction (0 CU). Nothing is pushed.

  python -m scripts.package_kaggle_pt_c1_v8

Push afterwards (only with the user's go-ahead):
  kaggle datasets create -p output/kaggle_pt_c1_v8_ds --dir-mode zip
  kaggle kernels push -p output/kaggle_pt_c1_v8_kernel --accelerator NvidiaTeslaT4
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from scripts.compare_pt_c1_v8_direction import check_v8_frozen
from scripts.eval_pt_wimans_bench import BENCH_DIR
from scripts.kaggle_pt_c1_v8_runner import CKPT, MANIFEST

ROOT = Path(__file__).resolve().parents[1]
OWNER, DS_SLUG, KERNEL_SLUG = "pipilegend", "pbl6-c1-v8-direction", "pbl6-pt-c1-v8-direction"
DS_DIR, KERNEL_DIR = ROOT / "output/kaggle_pt_c1_v8_ds", ROOT / "output/kaggle_pt_c1_v8_kernel"
RUNNER = "scripts/kaggle_pt_c1_v8_runner.py"
MODELS = "output/pt_n4_v5/models"
LOCKED = "te_"
CODE_DIRS = ("online_lvc_pt", "online_lvc_v2", "scratch_caption")
SCRIPTS = (
    "build_pt_c1_v7_daily_data", "densevid_eval_py3", "eval_pt_c1_person_v5_paper_suite", "eval_pt_n0_meva_probe", "eval_pt_wimans_bench",
    "fetch_meva_kf1_subset", "filter_pt_n4_silver", "filter_pt_n4_v2_silver", "kaggle_pt_c1_v8_runner", "prepare_pt_action_hint_pilot",
    "prepare_pt_daily_action_full", "prepare_pt_daily_action_pilot", "train_pt_c1_person", "train_pt_c1_person_gpt2", "train_pt_c1_person_v5",
    "train_pt_c1_person_v7_daily", "train_pt_c1_person_v8_direction", "train_pt_c2_captioner",
)
DATA = ("output/pt_c1_v7_daily/CRITERIA.json", "output/pt_c1_v7_daily/extra_train.npz", "output/pt_c1_v7_daily/extra_train.jsonl",
        "output/pt_c1_v7_daily/holdout.npz", "output/pt_c1_v8_direction/CRITERIA.json", CKPT["v5"].format(seed=102))


def without_locked_test(src: Path, dst: Path) -> None:
    """Copy the packed v5 cache with zero rows in every Locked-Test array and caption list."""
    dst.mkdir(parents=True, exist_ok=True)
    with np.load(src / "n4_v5_packed_cache.npz", allow_pickle=False) as d:
        np.savez(dst / "n4_v5_packed_cache.npz", **{k: d[k][:0] if k.startswith(LOCKED) else d[k] for k in d.files})
    meta = json.loads((src / "n4_v5_packed_meta.json").read_text(encoding="utf-8"))
    meta = {k: [] if k.startswith(LOCKED) else v for k, v in meta.items()}
    (dst / "n4_v5_packed_meta.json").write_text(json.dumps(meta), encoding="utf-8", newline="\n")


def fresh_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def build_dataset() -> Path:
    ds = fresh_dir(DS_DIR)
    code = [p.relative_to(ROOT).as_posix() for d in CODE_DIRS for p in sorted((ROOT / d).rglob("*.py"))]
    for rel in [*code, *(f"scripts/{s}.py" for s in SCRIPTS), *DATA]:
        (ds / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, ds / rel)
    without_locked_test(ROOT / MODELS, ds / MODELS)
    (ds / "wimans_bench").mkdir()
    for name in ("wimans_bench_tubes.jsonl", "wimans_bench_tubes.npz"):
        shutil.copy2(BENCH_DIR / name, ds / "wimans_bench" / name)
    files = {p.relative_to(ds).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ds.rglob("*")) if p.is_file()}
    (ds / MANIFEST).write_text(json.dumps({"sha256": files}, indent=1), encoding="utf-8", newline="\n")
    meta = {"title": "PBL6 C1 v8 direction", "id": f"{OWNER}/{DS_SLUG}", "licenses": [{"name": "other"}]}
    (ds / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8", newline="\n")
    return ds


def build_kernel() -> Path:
    k = fresh_dir(KERNEL_DIR)
    shutil.copy2(ROOT / RUNNER, k / Path(RUNNER).name)
    meta = {"id": f"{OWNER}/{KERNEL_SLUG}", "title": "PBL6 PT C1 v8 direction", "code_file": Path(RUNNER).name, "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [f"{OWNER}/{DS_SLUG}"], "kernel_sources": [], "competition_sources": []}
    (k / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8", newline="\n")
    return k


def main() -> int:
    check_v8_frozen()
    print(f"dataset -> {build_dataset()}\nkernel  -> {build_kernel()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
