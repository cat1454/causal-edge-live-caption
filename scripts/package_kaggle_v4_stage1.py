"""Package the v4 stage-1 run for Kaggle (nothing is uploaded here).

  output/kaggle_v4_code_bundle/           -> kaggle datasets create|version -p . --dir-mode zip   (pbl6-v4-code)
  output/kaggle_v4_fixed_camera_bundle/   -> kaggle datasets create|version -p . --dir-mode zip   (pbl6-v4-fixed-camera)
  output/kaggle_v4_stage1_kernel_s<N>/    -> kaggle kernels push -p .   (session N; A/B alternate)

Always run `kaggle ... -p .` from inside the folder: the CLI's resumable-upload cache breaks on paths with '/'.
Wait until both datasets report `ready` before pushing a kernel (a kernel pushed earlier is cancelled).

Usage:
  python -m scripts.package_kaggle_v4_stage1 --code --fixed-camera --session 1
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

from scripts.kaggle_v4_stage1_runner import (
    manifest_kernel_metadata,
    next_session_metadata,
)
from scripts.package_kaggle_exp014 import CODE_PACKAGES, MAX_CODE_FILE, OWNER

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
CODE_SLUG, FIXED_SLUG = "pbl6-v4-code", "pbl6-v4-fixed-camera"
SPLIT_FILES = ("output/split_v4/split_v4.json", "output/split_v3/meva_split_v3.json",
               "output/fixed_camera_v4/meva_v3_annotations.json.gz")
LEGACY_FIXED = {"ikea": OUT / "cafe_fixed_camera/ikea", "mpii": OUT / "cafe_fixed_camera/mpii",
                "epfl": OUT / "cafe_fixed_camera/epfl"}
MEVA_V3 = OUT / "fixed_camera_v4/meva"
PAIRS = OUT / "cafe_fixed_camera/pairs_reviewed.json"
BASE_SOURCES = [
    f"{OWNER}/{CODE_SLUG}", f"{OWNER}/{FIXED_SLUG}", f"{OWNER}/pbl6-lvc-cctv-bundle-202611",
    f"{OWNER}/pbl6-run020-fixed-camera-input", f"{OWNER}/pbl6-charades-sta-multi-202611",
    "alirakhmaev/ucf-crime-full", "kodurujagruthaaditya/hmdb51", "vishnutheepb/msrvtt",
    "vishnutheepb/msrvttdatainfo", "almirneto/activitynet-captions",
]


def _metadata(folder: Path, slug: str, title: str) -> None:
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": title, "id": f"{OWNER}/{slug}", "licenses": [{"name": "other"}]}, indent=2), encoding="utf-8")


def build_code_bundle() -> Path:
    folder = OUT / "kaggle_v4_code_bundle"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    with zipfile.ZipFile(folder / "v2_code.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for pkg in (*CODE_PACKAGES, "online_lvc_pt", "scripts"):
            for p in sorted((ROOT / pkg).rglob("*")):
                if (p.is_file() and p.suffix in (".py", ".json") and "__pycache__" not in p.parts
                        and p.stat().st_size < MAX_CODE_FILE):
                    zf.write(p, p.relative_to(ROOT).as_posix())
        for rel in SPLIT_FILES:
            zf.write(ROOT / rel, rel)
        for opt_rel in ("output/pt_n0/meva_n0_events.json.gz",):
            if (ROOT / opt_rel).is_file():
                zf.write(ROOT / opt_rel, opt_rel)
    _metadata(folder, CODE_SLUG, "PBL6 v4 code")
    return folder


def build_fixed_camera_bundle(allow_legacy_meva: bool = False) -> Path:
    meva = MEVA_V3 if (MEVA_V3 / "manifest.json").exists() else None
    if meva is None and not allow_legacy_meva:
        raise FileNotFoundError(f"{MEVA_V3}/manifest.json missing: run scripts.prepare_meva_v3_clips first "
                                "(legacy MEVA shares cameras with the v3 test split)")
    folder = OUT / "kaggle_v4_fixed_camera_bundle"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for name, src in {**LEGACY_FIXED, "meva": meva or OUT / "cafe_fixed_camera/meva"}.items():
        (folder / name).mkdir()
        shutil.copy2(src / "manifest.json", folder / name / "manifest.json")
        shutil.copytree(src / "pixels", folder / name / "pixels")
    shutil.copy2(PAIRS, folder / "pairs_reviewed.json")
    _metadata(folder, FIXED_SLUG, "PBL6 v4 fixed camera")
    return folder


def build_kernel(session: int) -> Path:
    folder = OUT / f"kaggle_v4_stage1_kernel_s{session}"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/kaggle_v4_stage1_runner.py", folder / "kaggle_v4_stage1_runner.py")
    meta = next_session_metadata(session, OWNER, BASE_SOURCES)
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


MANIFEST_SOURCES = [src for src in BASE_SOURCES if not src.endswith(("pbl6-v4-fixed-camera", "pbl6-run020-fixed-camera-input"))]


def build_manifest_kernel() -> Path:
    """CPU kernel: same runner with RUNNER_MODE = "manifest" (decodes all sources once, no GPU quota)."""
    folder = OUT / "kaggle_v4_manifest_kernel"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    runner = (ROOT / "scripts/kaggle_v4_stage1_runner.py").read_text(encoding="utf-8")
    patched = runner.replace('RUNNER_MODE = "train"', 'RUNNER_MODE = "manifest"', 1)
    if patched == runner:
        raise ValueError("RUNNER_MODE constant not found in the runner")
    (folder / "kaggle_v4_stage1_runner.py").write_text(patched, encoding="utf-8")
    meta = manifest_kernel_metadata(OWNER, MANIFEST_SOURCES)
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


def build_meva_kernel() -> Path:
    """CPU kernel (internet on) that cuts MEVA split-v3 clips from S3; attach its output to re-run/resume."""
    folder = OUT / "kaggle_meva_v3_kernel"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/kaggle_meva_v3_runner.py", folder / "kaggle_meva_v3_runner.py")
    meta = {"id": f"{OWNER}/pbl6-meva-v3-clips", "title": "PBL6 MEVA v3 clips", "code_file": "kaggle_meva_v3_runner.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
            "enable_internet": True, "dataset_sources": [f"{OWNER}/{CODE_SLUG}"], "kernel_sources": [],
            "competition_sources": []}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--code", action="store_true")
    ap.add_argument("--fixed-camera", action="store_true")
    ap.add_argument("--allow-legacy-meva", action="store_true", help="smoke tests only")
    ap.add_argument("--session", type=int, default=0)
    ap.add_argument("--meva-kernel", action="store_true")
    ap.add_argument("--manifest-kernel", action="store_true")
    args = ap.parse_args()
    if args.code:
        print(f"code bundle -> {build_code_bundle()}")
    if args.fixed_camera:
        print(f"fixed-camera bundle -> {build_fixed_camera_bundle(args.allow_legacy_meva)}")
    if args.manifest_kernel:
        print(f"manifest kernel -> {build_manifest_kernel()}")
    if args.meva_kernel:
        print(f"MEVA kernel -> {build_meva_kernel()}")
    if args.session:
        print(f"kernel session {args.session} -> {build_kernel(args.session)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
