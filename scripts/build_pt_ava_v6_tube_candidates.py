"""Build the candidate list of NEW `AVA v2.2` person tubes for N4 data expansion (CPU only, 0 CU).

Uses the same run rule as `build_pt_ava_v22_manifest.select_stratified_tubes` (contiguous 1-Hz runs of
4..8 keyframes, gap <= 2 s, tiny boxes dropped), but enumerates EVERY run in the 235 official Train
movies instead of a capped sample. Each run gets a status:

  - `v5_labeled`           : already extracted and labeled by Qwen3-VL-32B (used by v5, skipped)
  - `extracted_unlabeled`  : already extracted (features + storyboard strip on disk), never labeled
  - `new`                  : not extracted yet; features exist in `ava_v22_feats_unpacked`, but the
                             storyboard strip and `coco_nearby` still need one Kaggle pass

Val movies (source of N4-Fixed-Val and N4-Locked-Test) are never read. Nothing is labeled here.

  python -m scripts.build_pt_ava_v6_tube_candidates
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from scripts.build_pt_ava_v22_manifest import (
    _bucket_of,
    parse_60_classes,
    parse_ava_csv,
)

ROOT = Path(__file__).resolve().parents[1]
AVA_ANN = Path("D:/datasets/ava_v22/annotations")
AVA_KAGGLE_OUT = Path("D:/datasets/ava_v22_kaggle_out")
AVA_FEATS = Path("D:/datasets/ava_v22_feats_unpacked")
SILVER_32B = ROOT / "output/pt_n4_v5/vlm_v5_32b_silver_raw.jsonl"
OUT_DIR = ROOT / "output/pt_ava_v6_candidates"

MIN_BOX_W = 0.03
MIN_BOX_H = 0.06
MAX_GAP_SEC = 2
MIN_RUN = 4
MAX_RUN = 8
SMALL_AREA = 0.015

STATUS_LABELED = "v5_labeled"
STATUS_EXTRACTED = "extracted_unlabeled"
STATUS_NEW = "new"


@dataclass(frozen=True)
class Obs:
    ts: int
    box: tuple[float, float, float, float]
    cids: tuple[int, ...]


def split_runs(obs: list[Obs]) -> list[list[Obs]]:
    """Split one person's sorted keyframes into non-overlapping runs (same rule as the v5 builder)."""
    runs: list[list[Obs]] = []
    run: list[Obs] = []
    for item in obs:
        if not run or item.ts - run[-1].ts <= MAX_GAP_SEC:
            run.append(item)
            if len(run) == MAX_RUN:
                runs.append(run)
                run = []
            continue
        if len(run) >= MIN_RUN:
            runs.append(run)
        run = [item]
    if len(run) >= MIN_RUN:
        runs.append(run)
    return runs


def group_by_person(ts_map: dict[int, list[dict[str, Any]]]) -> dict[str, list[Obs]]:
    """Group a movie's keyframe boxes by AVA person id, dropping tiny boxes and boxes without id."""
    by_pid: dict[str, list[Obs]] = {}
    for ts, boxes in sorted(ts_map.items()):
        for bx in boxes:
            x1, y1, x2, y2 = bx["b"]
            if not bx["p"] or (x2 - x1) < MIN_BOX_W or (y2 - y1) < MIN_BOX_H:
                continue
            by_pid.setdefault(bx["p"], []).append(Obs(int(ts), (x1, y1, x2, y2), tuple(bx["c"])))
    return by_pid


def run_to_candidate(vid: str, pid: str, run: list[Obs]) -> dict[str, Any]:
    cids: set[int] = {c for o in run for c in o.cids}
    med_area = float(np.median([(o.box[2] - o.box[0]) * (o.box[3] - o.box[1]) for o in run]))
    return {
        "tube_id": f"ava22_train_{vid}_{pid}_{run[0].ts}",
        "video_id": vid,
        "split": "train",
        "domain": "ava_v22",
        "session_key": f"ava_{vid}",
        "person_id": pid,
        "bucket": "small_unclear_cand" if med_area < SMALL_AREA else _bucket_of(cids),
        "ava_classes": sorted(cids),
        "ts_list": [o.ts for o in run],
        "boxes_norm": [list(o.box) for o in run],
    }


def enumerate_candidates(parsed: dict[str, dict[int, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for vid in sorted(parsed):
        for pid, obs in sorted(group_by_person(parsed[vid]).items()):
            out.extend(run_to_candidate(vid, pid, r) for r in split_runs(obs))
    return out


def overlaps_existing(cand: dict[str, Any], existing_ts: dict[tuple[str, str], set[int]]) -> bool:
    """True if the candidate shares any keyframe with an already-extracted tube of the same person."""
    used = existing_ts.get((cand["video_id"], cand["person_id"]), set())
    return bool(used.intersection(cand["ts_list"]))


def assign_status(
    cands: Iterable[dict[str, Any]],
    extracted: dict[str, dict[str, Any]],
    labeled_ids: set[str],
) -> list[dict[str, Any]]:
    """Tag each candidate; drop `new` runs that overlap an extracted tube (near-duplicates).

    An extracted tube's keyframes are taken from the candidate with the same id (same run rule);
    if no candidate matches, only its start keyframe (encoded in the id) is known.
    """
    cands = list(cands)
    ts_by_id = {c["tube_id"]: c["ts_list"] for c in cands}
    existing_ts: dict[tuple[str, str], set[int]] = {}
    for tid, t in extracted.items():
        ts_used = ts_by_id.get(tid, [int(tid.rsplit("_", 1)[1])])
        existing_ts.setdefault((t["video_id"], t["person_id"]), set()).update(ts_used)
    out: list[dict[str, Any]] = []
    for c in cands:
        tid = c["tube_id"]
        if tid in extracted:
            status = STATUS_LABELED if tid in labeled_ids else STATUS_EXTRACTED
        elif overlaps_existing(c, existing_ts):
            continue
        else:
            status = STATUS_NEW
        out.append({**c, "status": status})
    return out


def count_feature_steps(cands: list[dict[str, Any]], feats_dir: Path) -> None:
    """Add `n_feat_steps`: keyframes of the tube whose GT-box features exist in the per-movie npz."""
    by_vid: dict[str, list[dict[str, Any]]] = {}
    for c in cands:
        by_vid.setdefault(c["video_id"], []).append(c)
    for vid, lst in by_vid.items():
        npz_path = feats_dir / "train" / f"{vid}.npz"
        if not npz_path.exists():
            for c in lst:
                c["n_feat_steps"] = 0
            continue
        z = np.load(npz_path)
        keys = {(int(t), str(p)) for t, p in zip(z["gt_ts"], z["gt_pids"], strict=True)}
        for c in lst:
            c["n_feat_steps"] = sum((t, c["person_id"]) in keys for t in c["ts_list"])


def load_extracted(kaggle_out: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for f in sorted(kaggle_out.glob("ava_v5_tubes_s*.jsonl")):
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                rows[r["tube_id"]] = r
    return rows


def check_no_val_leak(cands: list[dict[str, Any]], val_vids: set[str], extracted: dict[str, dict[str, Any]]) -> None:
    held_out = val_vids | {t["video_id"] for t in extracted.values() if t["split"] != "train"}
    leaked = sorted({c["video_id"] for c in cands} & held_out)
    if leaked:
        raise RuntimeError(f"{len(leaked)} candidate movies are held-out (val/Fixed-Val/Locked-Test): {leaked[:5]}")


def summarize(cands: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [c for c in cands if c["n_feat_steps"] >= MIN_RUN]
    return {
        "candidates_total": len(cands),
        "by_status": dict(Counter(c["status"] for c in cands)),
        "usable_by_status": dict(Counter(c["status"] for c in usable)),
        "usable_new_by_bucket": dict(Counter(c["bucket"] for c in usable if c["status"] == STATUS_NEW).most_common()),
        "usable_new_full_8_steps": sum(c["status"] == STATUS_NEW and c["n_feat_steps"] >= MAX_RUN for c in usable),
        "usable_new_movies": len({c["video_id"] for c in usable if c["status"] == STATUS_NEW}),
        "usable_new_persons": len({(c["video_id"], c["person_id"]) for c in usable if c["status"] == STATUS_NEW}),
        "rule": f"runs {MIN_RUN}..{MAX_RUN} keyframes, gap <= {MAX_GAP_SEC}s, box >= {MIN_BOX_W}x{MIN_BOX_H}, "
        "train movies only, new runs overlapping an extracted tube dropped",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    ids60, _ = parse_60_classes(AVA_ANN / "ava_action_list_v2.2_for_activitynet_2019.pbtxt")
    tr_parsed = parse_ava_csv(AVA_ANN / "ava_train_v2.2.csv", set(ids60))
    va_parsed = parse_ava_csv(AVA_ANN / "ava_val_v2.2.csv", set(ids60))
    if len(tr_parsed) != 235:
        raise RuntimeError(f"Expected 235 AVA train movies, got {len(tr_parsed)}")

    extracted = load_extracted(AVA_KAGGLE_OUT)
    labeled_ids = {json.loads(ln)["tube_id"] for ln in SILVER_32B.read_text(encoding="utf-8").splitlines() if ln.strip()}

    cands = assign_status(enumerate_candidates(tr_parsed), extracted, labeled_ids)
    check_no_val_leak(cands, set(va_parsed), extracted)
    count_feature_steps(cands, AVA_FEATS)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.out_dir / "ava_v6_tube_candidates.jsonl"
    out_jsonl.write_text("".join(json.dumps(c) + "\n" for c in cands), encoding="utf-8")
    summary = summarize(cands)
    (args.out_dir / "AVA_V6_CANDIDATES_SUMMARY.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
