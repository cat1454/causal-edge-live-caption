"""Build private Kaggle dataset & 2x T4 kernel for C1-Person refinement (Options 1A + 2A, 0 CU). Nothing is pushed.

  python -m scripts.package_kaggle_pt_c1_refined
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from scripts.kaggle_pt_c1_refined_runner import MANIFEST
from scripts.package_kaggle_pt_c1_v8 import fresh_dir, without_locked_test

ROOT = Path(__file__).resolve().parents[1]
OWNER, DS_SLUG, KERNEL_SLUG = "pipilegend", "pbl6-c1-refined", "pbl6-pt-c1-refined"
DS_DIR = ROOT / "output/kaggle_pt_c1_refined_ds"
KERNEL_DIR = ROOT / "output/kaggle_pt_c1_refined_kernel"
RUNNER = "scripts/kaggle_pt_c1_refined_runner.py"
MODELS_REL = "output/pt_n4_v5/models"
EXTRA_REL = "output/pt_c1_v9_cctvneg"
CRITERIA_REL = "output/pt_c1_refined/CRITERIA_REFINED.json"
WIMANS_SRC = Path("D:/datasets/wimans_bench")
MSRVTT_SRC = ROOT / "output/pt_msrvtt_one_person"
CODE_DIRS = ("online_lvc_pt", "online_lvc_v2", "scratch_caption")
SCRIPTS = (
    "densevid_eval_py3",
    "eval_pt_c1_person_v5_paper_suite",
    "eval_pt_n0_meva_probe",
    "fetch_meva_kf1_subset",
    "filter_pt_n4_silver",
    "filter_pt_n4_v2_silver",
    "kaggle_pt_c1_refined_runner",
    "train_pt_c1_person",
    "train_pt_c1_person_arch",
    "train_pt_c1_person_gpt2",
    "train_pt_c1_person_v5",
    "train_pt_c2_captioner",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_dataset(
    *,
    ds_dir: Path = DS_DIR,
    cache_src: Path | None = None,
    extra_src: Path | None = None,
    criteria_path: Path | None = None,
    include_eval_banks: bool = True,
) -> Path:
    crit = criteria_path or (ROOT / CRITERIA_REL)
    if not crit.is_file():
        raise FileNotFoundError(f"Missing {crit}")
    ds = fresh_dir(ds_dir)
    code = [p.relative_to(ROOT).as_posix() for d in CODE_DIRS for p in sorted((ROOT / d).rglob("*.py"))]
    script_rels = [f"scripts/{s}.py" for s in SCRIPTS]
    if (ROOT / "scripts/__init__.py").is_file():
        script_rels.append("scripts/__init__.py")
    for rel in [*code, *script_rels]:
        dst = ds / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)

    crit_dst = ds / CRITERIA_REL
    crit_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(crit, crit_dst)

    # Strictly strip Locked-Test keys (te_*) and locked_test manifest!
    without_locked_test(cache_src or (ROOT / MODELS_REL), ds / MODELS_REL)

    # Balanced daily extra train data (Arm T2)
    ex_root = extra_src or (ROOT / EXTRA_REL)
    ex_dst = ds / EXTRA_REL
    ex_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("extra_train.npz", "extra_train.jsonl", "DATA_SUMMARY.json"):
        if (ex_root / fname).is_file():
            shutil.copy2(ex_root / fname, ex_dst / fname)

    if include_eval_banks:
        if (WIMANS_SRC / "wimans_bench_tubes.npz").is_file() and (WIMANS_SRC / "wimans_bench_tubes.jsonl").is_file():
            w_dst = ds / "eval_data/wimans_bench"
            w_dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(WIMANS_SRC / "wimans_bench_tubes.npz", w_dst / "wimans_bench_tubes.npz")
            shutil.copy2(WIMANS_SRC / "wimans_bench_tubes.jsonl", w_dst / "wimans_bench_tubes.jsonl")
        if (MSRVTT_SRC / "test_set.npz").is_file() and (MSRVTT_SRC / "test_set.jsonl").is_file():
            m_dst = ds / "eval_data/msrvtt_one_person"
            m_dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(MSRVTT_SRC / "test_set.npz", m_dst / "test_set.npz")
            shutil.copy2(MSRVTT_SRC / "test_set.jsonl", m_dst / "test_set.jsonl")

    files = {p.relative_to(ds).as_posix(): _sha256(p) for p in sorted(ds.rglob("*")) if p.is_file()}
    manifest = {"criteria_sha256": _sha256(crit), "sha256": files}
    (ds / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    meta = {"title": "PBL6 C1 refined", "id": f"{OWNER}/{DS_SLUG}", "licenses": [{"name": "other"}]}
    (ds / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8", newline="\n")
    return ds


def build_kernel(*, kernel_dir: Path = KERNEL_DIR) -> Path:
    k = fresh_dir(kernel_dir)
    shutil.copy2(ROOT / RUNNER, k / Path(RUNNER).name)
    meta = {
        "id": f"{OWNER}/{KERNEL_SLUG}",
        "title": "PBL6 PT C1 refined",
        "code_file": Path(RUNNER).name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{OWNER}/{DS_SLUG}"],
        "kernel_sources": [],
        "competition_sources": [],
    }
    (k / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8", newline="\n")
    return k


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ds-dir", type=Path, default=DS_DIR)
    ap.add_argument("--kernel-dir", type=Path, default=KERNEL_DIR)
    ap.add_argument("--no-eval-banks", action="store_true")
    args = ap.parse_args()
    ds = build_dataset(ds_dir=args.ds_dir, include_eval_banks=not args.no_eval_banks)
    kernel = build_kernel(kernel_dir=args.kernel_dir)
    print(f"dataset -> {ds}\nkernel  -> {kernel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
