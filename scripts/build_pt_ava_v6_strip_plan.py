"""Select the capped v6 AVA tube subset and write the Kaggle strip-pass plan (CPU only, 0 CU).

Input : `output/pt_ava_v6_candidates/ava_v6_tube_candidates.jsonl` (from `build_pt_ava_v6_tube_candidates`).
Rule  : status `new` only; each tube keeps only keyframes whose GT-box features exist on disk; at most
        `--cap` tubes per (movie, bucket), preferring tubes with more feature steps, ties broken by a
        seeded hash of the tube id (deterministic).
Output: `output/pt_ava_v6/ava_v6_strip_plan.json.gz` (movies -> tubes, for the Kaggle strip pass) and
        `AVA_V6_STRIP_PLAN_SUMMARY.json`.

  python -m scripts.build_pt_ava_v6_strip_plan --cap 5
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from scripts.build_pt_ava_v6_tube_candidates import AVA_ANN, AVA_FEATS, STATUS_NEW

ROOT = Path(__file__).resolve().parents[1]
CAND_PATH = ROOT / "output/pt_ava_v6_candidates/ava_v6_tube_candidates.jsonl"
OUT_DIR = ROOT / "output/pt_ava_v6"
DEFAULT_CAP = 5
DEFAULT_SEED = 42
MIN_FEAT_STEPS = 4
N_VAL_MOVIES = 64


def tie_key(tube_id: str, seed: int) -> str:
    return hashlib.sha1(f"{seed}:{tube_id}".encode()).hexdigest()


def restrict_to_feature_steps(cand: dict[str, Any], feat_keys: set[tuple[int, str]]) -> dict[str, Any] | None:
    """Copy of the candidate keeping only keyframes with GT-box features; None if fewer than 4 remain."""
    pid = cand["person_id"]
    kept = [(t, b) for t, b in zip(cand["ts_list"], cand["boxes_norm"], strict=True) if (int(t), pid) in feat_keys]
    if len(kept) < MIN_FEAT_STEPS:
        return None
    return {**cand, "ts_list": [t for t, _ in kept], "boxes_norm": [b for _, b in kept], "n_feat_steps": len(kept)}


def select_capped(cands: list[dict[str, Any]], cap: int, seed: int) -> list[dict[str, Any]]:
    """At most `cap` tubes per (movie, bucket): most feature steps first, then seeded hash order."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for c in cands:
        groups[(c["video_id"], c["bucket"])].append(c)
    picked: list[dict[str, Any]] = []
    for key in sorted(groups):
        ranked = sorted(groups[key], key=lambda c: (-c["n_feat_steps"], tie_key(c["tube_id"], seed)))
        picked.extend(ranked[:cap])
    return sorted(picked, key=lambda c: (c["video_id"], c["tube_id"]))


def load_feature_keys(feats_dir: Path, vid: str) -> set[tuple[int, str]]:
    npz_path = feats_dir / "train" / f"{vid}.npz"
    if not npz_path.exists():
        return set()
    with np.load(npz_path) as z:
        return {(int(t), str(p)) for t, p in zip(z["gt_ts"], z["gt_pids"], strict=True)}


def load_new_candidates(path: Path, feats_dir: Path) -> list[dict[str, Any]]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["status"] == STATUS_NEW:
            by_vid[r["video_id"]].append(r)
    out: list[dict[str, Any]] = []
    for vid, lst in sorted(by_vid.items()):
        keys = load_feature_keys(feats_dir, vid)
        out.extend(c for c in (restrict_to_feature_steps(r, keys) for r in lst) if c is not None)
    return out


def check_train_only(cands: list[dict[str, Any]], val_vids: set[str]) -> None:
    if len(val_vids) != N_VAL_MOVIES:
        raise RuntimeError(f"expected {N_VAL_MOVIES} val movies, found {len(val_vids)}")
    leaked = sorted({c["video_id"] for c in cands} & val_vids)
    bad_split = [c["tube_id"] for c in cands if c["split"] != "train"]
    if leaked or bad_split:
        raise RuntimeError(f"held-out leak: movies={leaked[:5]} non-train tubes={bad_split[:5]}")


def build_plan(picked: list[dict[str, Any]], vid_to_file: dict[str, str]) -> dict[str, Any]:
    by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in picked:
        by_vid[c["video_id"]].append(c)
    tube_keys = ("tube_id", "split", "session_key", "person_id", "bucket", "ava_classes", "ts_list", "boxes_norm")
    movies = [
        {"video_id": vid, "s3_file": vid_to_file[vid], "tubes": [{k: c[k] for k in tube_keys} for c in lst]}
        for vid, lst in sorted(by_vid.items())
    ]
    return {"plan": "ava_v6_strips", "n_movies": len(movies), "n_tubes": len(picked), "movies": movies}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=DEFAULT_CAP)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()

    cands = load_new_candidates(CAND_PATH, AVA_FEATS)
    val_vids = {p.stem for p in (AVA_FEATS / "val").glob("*.npz")}
    check_train_only(cands, val_vids)
    picked = select_capped(cands, args.cap, args.seed)

    names = (AVA_ANN / "ava_file_names_trainval_v2.1.txt").read_text(encoding="utf-8").split()
    vid_to_file = {Path(fn).stem: fn for fn in names}
    missing = sorted({c["video_id"] for c in picked} - vid_to_file.keys())
    if missing:
        raise RuntimeError(f"no S3 file name for {len(missing)} movies: {missing[:5]}")

    plan = build_plan(picked, vid_to_file)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT_DIR / "ava_v6_strip_plan.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(plan, fh, separators=(",", ":"))
    summary = {
        "cap_per_movie_bucket": args.cap,
        "seed": args.seed,
        "new_candidates_with_features": len(cands),
        "picked_tubes": len(picked),
        "picked_movies": plan["n_movies"],
        "picked_full_8_steps": sum(c["n_feat_steps"] >= 8 for c in picked),
        "picked_by_bucket": dict(Counter(c["bucket"] for c in picked).most_common()),
        "rule": "status new; feature steps only (>=4); <= cap per (movie, bucket); most steps first, seeded hash ties",
    }
    (OUT_DIR / "AVA_V6_STRIP_PLAN_SUMMARY.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
