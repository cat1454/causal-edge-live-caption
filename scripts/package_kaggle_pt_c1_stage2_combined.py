"""Build ONE private Kaggle dataset and 2x T4 kernel for combined Stage-2 Part 1 (crops to /tmp) + Part 2 (cliptune).

Nothing is pushed. Reuses existing nolocal builders without duplicating logic.

  CUDA_VISIBLE_DEVICES=-1 MKL_ENABLE_INSTRUCTIONS=SSE4_2 python -m scripts.package_kaggle_pt_c1_stage2_combined

Push afterwards (only with explicit user approval):
  kaggle datasets create -p output/kaggle_pt_c1_stage2_combined_ds --dir-mode zip
  kaggle kernels push -p output/kaggle_pt_c1_stage2_combined_kernel --accelerator NvidiaTeslaT4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from online_lvc_pt.c1_crop_recut import assert_no_media_in_package
from online_lvc_pt.scene_sources import ROOT
from scripts.build_pt_c1_stage2_crops_local import (
    CHARADES_MANIFEST,
    INDEX_PATH,
    LOCAL_OUT,
)
from scripts.kaggle_pt_c1_stage2_combined_runner import MANIFEST
from scripts.package_kaggle_pt_c1_stage2 import STAGE1_KERNEL_SOURCE, STAGE2_ENTRYPOINTS
from scripts.package_kaggle_pt_c1_stage2_crops import (
    AVA_PLANS_DIR,
    CHARADES_DS_SLUG,
    CRITERIA_REL,
    CROPS_ENTRYPOINTS,
    MEVA_CANDS,
    assert_no_locked_test_in_package,
    collect_first_party_imports,
)
from scripts.package_kaggle_pt_c1_stage2_crops import (
    build_dataset as build_crops_dataset,
)
from scripts.package_kaggle_pt_c1_v8 import OWNER, fresh_dir

DS_SLUG = "pbl6-c1-stage2-combined-nolocal"
DS_TITLE = "PBL6 C1 stage2 combined nolocal"
KERNEL_SLUG = "pbl6-pt-c1-stage2-combined"
KERNEL_TITLE = "PBL6 PT C1 stage2 combined"
DS_DIR = ROOT / "output/kaggle_pt_c1_stage2_combined_ds"
KERNEL_DIR = ROOT / "output/kaggle_pt_c1_stage2_combined_kernel"
RUNNER = "scripts/kaggle_pt_c1_stage2_combined_runner.py"
COMBINED_ENTRYPOINTS = (
    *CROPS_ENTRYPOINTS,
    *STAGE2_ENTRYPOINTS,
    "scripts.kaggle_pt_c1_stage2_combined_runner",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_extra_code_and_criteria(ds: Path, root: Path, criteria_path: Path | None) -> tuple[dict[str, str], str]:
    closure = collect_first_party_imports(COMBINED_ENTRYPOINTS, root)
    for rel in sorted(set(closure.values())):
        dst = ds / rel
        if not dst.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / rel, dst)
    if criteria_path is not None:
        if not criteria_path.is_file():
            raise FileNotFoundError(f"Refusing to package: missing {criteria_path}")
        (ds / CRITERIA_REL).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(criteria_path, ds / CRITERIA_REL)
    crit_dst = ds / CRITERIA_REL
    if not crit_dst.is_file():
        raise FileNotFoundError(f"Refusing to package: missing {crit_dst}")
    return closure, _sha256(crit_dst)


def build_dataset(
    *, ds_dir: Path = DS_DIR, root: Path = ROOT, index_path: Path = INDEX_PATH, models_src: Path | None = None,
    ava_plans_dir: Path = AVA_PLANS_DIR, meva_cands_path: Path = MEVA_CANDS, charades_manifest: Path = CHARADES_MANIFEST,
    local_crops_dir: Path = LOCAL_OUT, criteria_path: Path | None = None,
) -> dict[str, Any]:
    """Build combined nolocal dataset = union of nolocal crops + nolocal cliptune packages, zero media files."""
    info = build_crops_dataset(
        ds_dir=ds_dir, root=root, index_path=index_path, models_src=models_src,
        ava_plans_dir=ava_plans_dir, meva_cands_path=meva_cands_path,
        charades_manifest=charades_manifest, local_crops_dir=local_crops_dir, exclude_local=True,
    )
    ds = Path(info["ds_dir"])
    (ds / MANIFEST).unlink(missing_ok=True)
    (ds / "dataset-metadata.json").unlink(missing_ok=True)
    closure, crit_sha = _copy_extra_code_and_criteria(ds, root, criteria_path)
    assert_no_locked_test_in_package(ds)
    assert_no_media_in_package(ds)
    if gz_files := [p.relative_to(ds).as_posix() for p in sorted(ds.rglob("*.gz")) if p.is_file()]:
        raise RuntimeError(f"Package must not contain .gz files: {gz_files}")
    files = {p.relative_to(ds).as_posix(): _sha256(p) for p in sorted(ds.rglob("*")) if p.is_file()}
    manifest = {"criteria_sha256": crit_sha, "exclude_local": True, "combined": True, "sha256": files}
    (ds / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    meta = {"title": DS_TITLE, "id": f"{OWNER}/{DS_SLUG}", "licenses": [{"name": "other"}]}
    (ds / "dataset-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    total_bytes = sum(p.stat().st_size for p in ds.rglob("*") if p.is_file())
    return {
        **info, "dataset_id": meta["id"], "files": len(files),
        "closure_modules": len(closure), "size_mb": round(total_bytes / 1e6, 2),
    }


def build_kernel(*, kernel_dir: Path = KERNEL_DIR, root: Path = ROOT) -> Path:
    """Assemble the private 2x T4 combined Stage-2 Kaggle kernel (internet on, nothing pushed)."""
    k = fresh_dir(kernel_dir)
    shutil.copy2(root / RUNNER, k / Path(RUNNER).name)
    meta = {
        "id": f"{OWNER}/{KERNEL_SLUG}",
        "title": KERNEL_TITLE,
        "code_file": Path(RUNNER).name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{OWNER}/{DS_SLUG}", CHARADES_DS_SLUG],
        "kernel_sources": [STAGE1_KERNEL_SOURCE],
        "competition_sources": [],
    }
    (k / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    return k


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ds-dir", type=Path, default=DS_DIR)
    ap.add_argument("--kernel-dir", type=Path, default=KERNEL_DIR)
    args = ap.parse_args()
    ds_info = build_dataset(ds_dir=args.ds_dir)
    k_dir = build_kernel(kernel_dir=args.kernel_dir)
    print(json.dumps({"dataset": ds_info, "kernel": str(k_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
