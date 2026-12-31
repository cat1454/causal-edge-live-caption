"""Build the Kaggle 2x T4 kernel folder for Step 1B (UCA 1,854-video CLIP ViT-L/14 feature extraction).

  python -m scripts.package_kaggle_pt_uca_1b_extract
  # then: kaggle kernels push -p output/kaggle_pt_uca_1b_extract_kernel
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
OWNER = "pipilegend"
SLUG = "pbl6-pt-uca-1b-clip-extract"
DATASET_SOURCES = ["vigneshwar472/ucaucf-crime-annotation-dataset"]
RUNNER = "kaggle_pt_uca_1b_extract_runner.py"


def kernel_metadata(owner: str = OWNER) -> dict[str, Any]:
    return {
        "id": f"{owner}/{SLUG}",
        "title": "PBL6 PT UCA 1B CLIP Extract",
        "code_file": RUNNER,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": list(DATASET_SOURCES),
        "kernel_sources": [],
        "competition_sources": [],
    }


def build_kernel() -> Path:
    folder = OUT / "kaggle_pt_uca_1b_extract_kernel"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts" / RUNNER, folder / RUNNER)
    (folder / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(), indent=2), encoding="utf-8")
    return folder


def main() -> int:
    print(f"kernel -> {build_kernel()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
