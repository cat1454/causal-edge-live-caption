"""Build Kaggle private dataset (`pbl6-meva-sahi-pose-code`) and 2x T4 kernel for Full MEVA SAHI+ViTPose.

  python -m scripts.package_kaggle_pt_meva_sahi_pose --session 1
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
OWNER = "pipilegend"
DS_SLUG = "pbl6-meva-sahi-pose-code"
SLUGS = ("pbl6-pt-meva-sahi-pose-s1", "pbl6-pt-meva-sahi-pose-s2")
RUNNER = "kaggle_pt_meva_sahi_pose_runner.py"

INCLUDE_FILES = (
    "online_lvc_pt/__init__.py",
    "online_lvc_pt/meva_crops.py",
    "online_lvc_pt/infra/__init__.py",
    "online_lvc_pt/infra/provenance.py",
    "online_lvc_pt/infra/clip_encoder.py",
    "online_lvc_pt/infra/detector_dfine.py",
    "online_lvc_pt/infra/pose_vitpose.py",
    "scratch_caption/common.py",
    "scripts/fetch_meva_kf1_subset.py",
    "scripts/extract_pt_meva_n0_features.py",
    "scripts/extract_pt_ch2_meva_pilot.py",
    "scripts/extract_pt_meva_sahi_pose_full.py",
    "output/pt_n0/meva_n0_events.json.gz",
    "output/pt_n1/meva_test_new_camera_events.json.gz",
)


def build_code_dataset() -> Path:
    ds_dir = OUT / "kaggle_meva_sahi_pose_code_ds"
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    ds_dir.mkdir(parents=True)
    for rel in INCLUDE_FILES:
        src = ROOT / rel
        if not src.exists():
            raise FileNotFoundError(f"Missing required file: {src}")
        dst = ds_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    meta = {
        "title": "PBL6 MEVA SAHI Pose Code",
        "id": f"{OWNER}/{DS_SLUG}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (ds_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ds_dir


def build_kernel(session: int) -> Path:
    slug = SLUGS[(session - 1) % 2]
    prev = [f"{OWNER}/{SLUGS[(session - 2) % 2]}"] if session > 1 else []
    k_dir = OUT / f"kaggle_pt_meva_sahi_pose_kernel_s{session}"
    if k_dir.exists():
        shutil.rmtree(k_dir)
    k_dir.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts" / RUNNER, k_dir / RUNNER)
    meta: dict[str, Any] = {
        "id": f"{OWNER}/{slug}",
        "title": f"PBL6 PT MEVA SAHI Pose S{session}",
        "code_file": RUNNER,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{OWNER}/{DS_SLUG}"],
        "kernel_sources": prev,
        "competition_sources": [],
    }
    (k_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return k_dir


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", type=int, default=1)
    args = ap.parse_args()
    print(f"dataset -> {build_code_dataset()}")
    print(f"kernel  -> {build_kernel(args.session)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
