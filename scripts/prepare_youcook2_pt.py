"""E7: convert YouCook2 annotations, build deterministic stratified splits, and record local video coverage.

Writes into `--out-dir` (default `output/pt_e7`):
  - `ann_trainval.json` (train + dev only, for `scripts.train_pt_c1`)
  - `ann_test.json` (test only, for `scripts.eval_pt_e7_test`)
  - `train_ids.txt`, `dev_ids.txt`, `test_ids.txt`, `all_ids.txt`
  - `coverage.json`

  python -m scripts.prepare_youcook2_pt --ann <youcookii_annotations_trainval.json> \
      --videos-root <dir> [--out-dir output/pt_e7]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from online_lvc_pt.youcook2 import prepare_youcook2
from scripts.extract_pt_clip_features import index_videos

DEFAULT_OUT_DIR = Path("output/pt_e7")


def _write_ids(path: Path, ids: list[str]) -> None:
    path.write_text("\n".join(ids) + "\n", encoding="utf-8")


def prepare(ann_path: Path, videos_root: Path, out_dir: Path) -> dict[str, Any]:
    """Convert YouCook2 annotations against local videos and write split/annotation artifacts."""
    if not ann_path.is_file():
        raise FileNotFoundError(f"YouCook2 annotation file not found: {ann_path}")
    if not videos_root.is_dir():
        raise FileNotFoundError(f"YouCook2 videos root directory not found: {videos_root}")

    raw = json.loads(ann_path.read_text(encoding="utf-8"))
    available = index_videos(videos_root)
    result = prepare_youcook2(raw, available.keys())

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ann_trainval.json").write_text(json.dumps(result["ann_trainval"]), encoding="utf-8")
    (out_dir / "ann_test.json").write_text(json.dumps(result["ann_test"]), encoding="utf-8")
    _write_ids(out_dir / "train_ids.txt", result["splits"]["train"])
    _write_ids(out_dir / "dev_ids.txt", result["splits"]["dev"])
    _write_ids(out_dir / "test_ids.txt", result["splits"]["test"])
    _write_ids(out_dir / "all_ids.txt", result["all_ids"])
    (out_dir / "coverage.json").write_text(json.dumps(result["coverage"], indent=1), encoding="utf-8")
    return result["coverage"]


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ann", type=Path, required=True, help="Path to youcookii_annotations_trainval.json")
    ap.add_argument("--videos-root", type=Path, required=True, help="Root directory containing raw YouCook2 videos")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    coverage = prepare(args.ann, args.videos_root, args.out_dir)
    print(json.dumps(coverage, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
