"""Build the private Kaggle dataset and 2x T4 kernel for Stage-2 CLIP top-2 fine-tuning (0 CU). Nothing is pushed.

  CUDA_VISIBLE_DEVICES=-1 python -m scripts.package_kaggle_pt_c1_stage2

Push afterwards (only with explicit user approval):
  kaggle datasets create -p output/kaggle_pt_c1_stage2_ds --dir-mode zip
  kaggle kernels push -p output/kaggle_pt_c1_stage2_kernel --accelerator NvidiaTeslaT4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from online_lvc_pt.c1_crop_recut import (
    EXCLUDED_LOCAL_REL,
    assert_no_media_in_package,
    filter_out_local_rows,
    load_tr_va_rows,
    write_filtered_cache_no_locked_test,
)
from scripts.build_pt_c1_stage2_crops_local import INDEX_PATH
from scripts.kaggle_pt_c1_stage2_crops_runner import INDEX_REL
from scripts.kaggle_pt_c1_stage2_runner import MANIFEST
from scripts.package_kaggle_pt_c1_stage2_crops import (
    assert_no_locked_test_in_package,
    collect_first_party_imports,
)
from scripts.package_kaggle_pt_c1_v8 import OWNER, fresh_dir, without_locked_test

ROOT = Path(__file__).resolve().parents[1]
DS_SLUG = "pbl6-c1-stage2-cliptune"
KERNEL_SLUG = "pbl6-pt-c1-stage2-cliptune"
STAGE1_KERNEL_SOURCE = f"{OWNER}/pbl6-pt-c1-arch-comparison"
PART1_KERNEL_SOURCE = f"{OWNER}/pbl6-pt-c1-stage2-crops"
DS_DIR = ROOT / "output/kaggle_pt_c1_stage2_ds"
KERNEL_DIR = ROOT / "output/kaggle_pt_c1_stage2_kernel"
DS_DIR_NOLOCAL = ROOT / "output/kaggle_pt_c1_stage2_nolocal_ds"
KERNEL_DIR_NOLOCAL = ROOT / "output/kaggle_pt_c1_stage2_nolocal_kernel"
RUNNER = "scripts/kaggle_pt_c1_stage2_runner.py"
MODELS_REL = "output/pt_n4_v5/models"
CRITERIA_REL = "output/pt_c1_arch/CRITERIA_STAGE2.json"
STAGE2_ENTRYPOINTS = (
    "scripts.kaggle_pt_c1_stage2_runner",
    "scripts.train_pt_c1_stage2_clip",
    "scripts.compare_pt_c1_stage2",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_dataset(
    *,
    ds_dir: Path = DS_DIR,
    cache_src: Path | None = None,
    criteria_path: Path | None = None,
    root: Path = ROOT,
    index_path: Path = INDEX_PATH,
    exclude_local: bool = False,
) -> Path:
    """Assemble the Stage-2 cliptune Kaggle dataset with code, `CRITERIA_STAGE2.json`, non-test v5 cache & sha256."""
    crit = criteria_path or (root / CRITERIA_REL)
    if not crit.is_file():
        raise FileNotFoundError(f"Refusing to package: missing {crit}")
    crit_sha = _sha256(crit)
    ds = fresh_dir(ds_dir)
    closure = collect_first_party_imports(STAGE2_ENTRYPOINTS, root)
    for rel in sorted(set(closure.values())):
        dst = ds / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, dst)
    crit_dst = ds / CRITERIA_REL
    crit_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(crit, crit_dst)
    src_models = cache_src or (root / MODELS_REL)
    if exclude_local:
        clean_rows, keep_indices, excl_info = filter_out_local_rows(load_tr_va_rows(index_path))
        (ds / INDEX_REL).parent.mkdir(parents=True, exist_ok=True)
        (ds / INDEX_REL).write_text("".join(json.dumps(r) + "\n" for r in clean_rows), encoding="utf-8", newline="\n")
        (ds / EXCLUDED_LOCAL_REL).write_text(json.dumps(excl_info, indent=1) + "\n", encoding="utf-8", newline="\n")
        write_filtered_cache_no_locked_test(src_models, ds / MODELS_REL, keep_indices)
    else:
        without_locked_test(src_models, ds / MODELS_REL)
    assert_no_locked_test_in_package(ds)
    if exclude_local:
        assert_no_media_in_package(ds)
    if gz_files := [p.relative_to(ds).as_posix() for p in sorted(ds.rglob("*.gz")) if p.is_file()]:
        raise RuntimeError(f"Package must not contain .gz files: {gz_files}")

    files = {p.relative_to(ds).as_posix(): _sha256(p) for p in sorted(ds.rglob("*")) if p.is_file()}
    manifest: dict[str, Any] = {"criteria_sha256": crit_sha, "sha256": files}
    if exclude_local:
        manifest = {"criteria_sha256": crit_sha, "exclude_local": True, "sha256": files}
    (ds / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    meta = {"title": "PBL6 C1 stage2 cliptune", "id": f"{OWNER}/{DS_SLUG}", "licenses": [{"name": "other"}]}
    (ds / "dataset-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    return ds


def build_kernel(*, kernel_dir: Path = KERNEL_DIR, root: Path = ROOT) -> Path:
    """Assemble `output/kaggle_pt_c1_stage2_kernel` (private, T4, internet on, Stage-1 & Part-1 kernel sources)."""
    k = fresh_dir(kernel_dir)
    shutil.copy2(root / RUNNER, k / Path(RUNNER).name)
    meta = {
        "id": f"{OWNER}/{KERNEL_SLUG}",
        "title": "PBL6 PT C1 stage2 cliptune",
        "code_file": Path(RUNNER).name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{OWNER}/{DS_SLUG}"],
        "kernel_sources": [STAGE1_KERNEL_SOURCE, PART1_KERNEL_SOURCE],
        "competition_sources": [],
    }
    (k / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    return k


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exclude-local", action="store_true", help="Exclude local tubes from tr and va consistently")
    ap.add_argument("--ds-dir", type=Path, default=None)
    ap.add_argument("--kernel-dir", type=Path, default=None)
    ap.add_argument("--cache-src", type=Path, default=ROOT / MODELS_REL)
    ap.add_argument("--criteria", type=Path, default=ROOT / CRITERIA_REL)
    ap.add_argument("--index-path", type=Path, default=INDEX_PATH)
    args = ap.parse_args()
    ds_dir = args.ds_dir or (DS_DIR_NOLOCAL if args.exclude_local else DS_DIR)
    kernel_dir = args.kernel_dir or (KERNEL_DIR_NOLOCAL if args.exclude_local else KERNEL_DIR)
    ds = build_dataset(
        ds_dir=ds_dir, cache_src=args.cache_src, criteria_path=args.criteria,
        index_path=args.index_path, exclude_local=args.exclude_local,
    )
    kernel = build_kernel(kernel_dir=kernel_dir)
    total_mb = round(sum(p.stat().st_size for p in ds.rglob("*") if p.is_file()) / 1e6, 2)
    print(f"dataset -> {ds} ({total_mb} MB)\nkernel  -> {kernel}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
