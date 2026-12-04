"""Build the Kaggle kernel folder for Stage 2 N0 (MEVA full-res person crops + D-FINE + CLIP, 2x T4).

  python -m scripts.package_kaggle_pt_meva_n0 --session 1
  # then: cd output/kaggle_pt_meva_n0_kernel_s1 && kaggle kernels push -p .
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
SLUGS = ("pbl6-pt-meva-n0-crop-clip-a", "pbl6-pt-meva-n0-crop-clip-b")
SOURCES = [f"{OWNER}/pbl6-v4-code"]
RUNNER = "kaggle_pt_meva_n0_runner.py"


def kernel_metadata(session: int, owner: str = OWNER) -> dict[str, Any]:
    slug = SLUGS[(session - 1) % 2]
    prev = [f"{owner}/{SLUGS[(session - 2) % 2]}"] if session > 1 else []
    return {
        "id": f"{owner}/{slug}",
        "title": f"PBL6 PT MEVA N0 Crop CLIP {slug[-1].upper()}",
        "code_file": RUNNER,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": list(SOURCES),
        "kernel_sources": prev,
        "competition_sources": [],
    }


def build_kernel(session: int) -> Path:
    folder = OUT / f"kaggle_pt_meva_n0_kernel_s{session}"
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts" / RUNNER, folder / RUNNER)
    (folder / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(session), indent=2), encoding="utf-8")
    return folder


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", type=int, default=1)
    print(f"kernel -> {build_kernel(ap.parse_args().session)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
