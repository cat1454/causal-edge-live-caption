"""Build the Kaggle kernel folder for E7 (YouCook2 split prep + CLIP ViT-L/14 1 fps features, 2x T4).

  python -m scripts.package_kaggle_pt_youcook2 --session 1
  # then: cd output/kaggle_pt_youcook2_kernel_s1 && kaggle kernels push -p .

Requires `pipilegend/pbl6-v4-code` to include `online_lvc_pt/youcook2.py` and `scripts/prepare_youcook2_pt.py`
(`python -m scripts.package_kaggle_v4_stage1 --code`, then `kaggle datasets version -p . --dir-mode zip`).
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
SLUGS = ("pbl6-pt-youcook2-clip-a", "pbl6-pt-youcook2-clip-b")
SOURCES = [f"{OWNER}/pbl6-v4-code", "difpam/youcook2", "chafiqfdns/youcook2"]
RUNNER = "kaggle_pt_youcook2_runner.py"


def kernel_metadata(session: int, owner: str = OWNER) -> dict[str, Any]:
    slug = SLUGS[(session - 1) % 2]
    prev = [f"{owner}/{SLUGS[(session - 2) % 2]}"] if session > 1 else []
    return {
        "id": f"{owner}/{slug}",
        "title": f"PBL6 PT YouCook2 CLIP {slug[-1].upper()}",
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
    folder = OUT / f"kaggle_pt_youcook2_kernel_s{session}"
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
