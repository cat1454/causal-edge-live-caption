"""Build deterministic `AVA v2.2` extraction plan (`235` Train + `64` Val movies) + stratified `N4-v5` tube list.

Produces `output/pt_ava_v22/ava_v22_plan.json.gz` (~3 MB) for 2 parallel Kaggle 2x T4 shards (`0 CU`):
  - Shard 0 (`val_and_tr1`): ALL `64` official AVA Val movies (GT + D-FINE detected boxes) + first `80` Train movies.
  - Shard 1 (`tr2`): remaining `155` Train movies.
  - Stratified `N4-v5` person tubes (`T=8`, 1 Hz causal) sampled strictly movie-disjoint:
      * `train` (`~4,500` tubes across `235` Train movies)
      * `fixed_val` (`400` tubes across first `32` Val movies)
      * `locked_test` (`250` tubes across last `32` Val movies)
"""

from __future__ import annotations

import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AVA_ANN = Path("D:/datasets/ava_v22/annotations")
OUT_DIR = ROOT / "output/pt_ava_v22"

# Balanced indoor/everyday AVA action buckets for N4-v5 person-captioning diversity
BUCKET_PRIORITY: list[tuple[str, set[int]]] = [
    ("drink", {27}),
    ("eat", {29}),
    ("read", {48}),
    ("phone_text", {15, 57}),
    ("computer_write", {62, 63}),
    ("give_serve", {71}),
    ("open_close", {41}),
    ("carry_hold", {17}),
    ("bend_crouch", {1, 3}),
    ("talk_listen", {79, 74}),
    ("sit_empty", {11}),
    ("stand_empty", {12}),
    ("walk_empty", {14}),
    ("other_everyday", {6, 8, 10, 20, 36, 37, 45, 49, 51, 59, 60, 61, 64, 70, 72, 76, 77, 80}),
]
OBJECT_ACTION_IDS = {15, 17, 27, 29, 41, 48, 57, 62, 63, 71}


def parse_60_classes(pbtxt_path: Path) -> tuple[list[int], dict[int, str]]:
    text = pbtxt_path.read_text(encoding="utf-8")
    pairs = re.findall(r'name:\s*"([^"]+)"\s*(?:id|label_id):\s*(\d+)', text)
    id_to_name = {int(cid): name for name, cid in pairs}
    ids_sorted = sorted(id_to_name.keys())
    if len(ids_sorted) != 60:
        raise RuntimeError(f"Expected 60 official AVA classes, got {len(ids_sorted)}")
    return ids_sorted, id_to_name


def parse_ava_csv(csv_path: Path, valid_60: set[int]) -> dict[str, dict[int, list[dict[str, Any]]]]:
    """Return `vid -> ts -> list of unique person boxes` with multi-label 60-class IDs and entity_id."""
    by_vid_ts_box: dict[str, dict[int, dict[tuple[float, float, float, float, str], set[int]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(set))
    )
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.reader(f):
            if len(r) < 7:
                continue
            vid = r[0].strip()
            ts = int(r[1])
            x1, y1, x2, y2 = round(float(r[2]), 4), round(float(r[3]), 4), round(float(r[4]), 4), round(float(r[5]), 4)
            cid = int(r[6])
            pid = r[7].strip() if len(r) > 7 else ""
            if cid in valid_60:
                by_vid_ts_box[vid][ts][(x1, y1, x2, y2, pid)].add(cid)

    out: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for vid, ts_map in by_vid_ts_box.items():
        out[vid] = {}
        for ts, box_map in sorted(ts_map.items()):
            entries = []
            for (x1, y1, x2, y2, pid), cids in sorted(box_map.items()):
                entries.append({"b": [x1, y1, x2, y2], "p": pid, "c": sorted(cids)})
            out[vid][ts] = entries
    return out


def _bucket_of(cids: set[int]) -> str:
    for bname, bset in BUCKET_PRIORITY:
        if bname.endswith("_empty"):
            if (cids & bset) and not (cids & OBJECT_ACTION_IDS):
                return bname
        elif cids & bset:
            return bname
    return "other"


def select_stratified_tubes(
    parsed: dict[str, dict[int, list[dict[str, Any]]]],
    vids: list[str],
    target_total: int,
    split_tag: str,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample contiguous `4-8s` 1-Hz person tubes balanced across action buckets and movies."""
    rng = np.random.default_rng(seed)
    cands_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for vid in vids:
        ts_map = parsed.get(vid, {})
        # Group keyframes by person_id
        by_pid: dict[str, list[tuple[int, list[float], list[int]]]] = defaultdict(list)
        for ts, boxes in sorted(ts_map.items()):
            for bx in boxes:
                pid = bx["p"]
                if not pid:
                    continue
                x1, y1, x2, y2 = bx["b"]
                # Skip tiny boxes (< 8% height or < 5% width) unless sampled for unclear bucket
                bw, bh = x2 - x1, y2 - y1
                if bw < 0.03 or bh < 0.06:
                    continue
                by_pid[pid].append((ts, bx["b"], bx["c"]))

        vid_cands = []
        for pid, obs in by_pid.items():
            obs.sort(key=lambda z: z[0])
            # Extract non-overlapping contiguous runs of 4..8 seconds (gap <= 2s)
            run: list[tuple[int, list[float], list[int]]] = []
            runs: list[list[tuple[int, list[float], list[int]]]] = []
            for item in obs:
                if not run or item[0] - run[-1][0] <= 2:
                    run.append(item)
                    if len(run) == 8:
                        runs.append(run)
                        run = []
                else:
                    if len(run) >= 4:
                        runs.append(run)
                    run = [item]
            if len(run) >= 4:
                runs.append(run)

            for r_obs in runs:
                all_cids: set[int] = set()
                areas = []
                for _t, bb, cs in r_obs:
                    all_cids.update(cs)
                    areas.append((bb[2] - bb[0]) * (bb[3] - bb[1]))
                med_area = float(np.median(areas))
                bucket = "small_unclear_cand" if med_area < 0.015 else _bucket_of(all_cids)
                vid_cands.append(
                    {
                        "tube_id": f"ava22_{split_tag}_{vid}_{pid}_{r_obs[0][0]}",
                        "video_id": vid,
                        "split": split_tag,
                        "domain": "ava_v22",
                        "session_key": f"ava_{vid}",
                        "person_id": pid,
                        "bucket": bucket,
                        "ava_classes": sorted(all_cids),
                        "ts_list": [int(z[0]) for z in r_obs],
                        "boxes_norm": [z[1] for z in r_obs],
                    }
                )
        rng.shuffle(vid_cands)
        # Cap per-movie per-bucket so no single movie dominates any action
        per_vid_b: Counter[str] = Counter()
        for c in vid_cands:
            if per_vid_b[c["bucket"]] < 5:
                per_vid_b[c["bucket"]] += 1
                cands_by_bucket[c["bucket"]].append(c)

    # Round-robin stratified selection across all buckets with cap per movie
    buckets = [b for b, _ in BUCKET_PRIORITY] + ["small_unclear_cand", "other"]
    for b in buckets:
        rng.shuffle(cands_by_bucket[b])

    # Cap "small_unclear_cand" to ~8% and "other" to ~10%
    bucket_caps = {
        "small_unclear_cand": max(15, round(target_total * 0.08)),
        "other": max(15, round(target_total * 0.10)),
    }
    max_per_vid = max(12, round(target_total / max(1, len(vids)) * 1.6))

    selected: list[dict[str, Any]] = []
    sel_vid: Counter[str] = Counter()
    sel_b: Counter[str] = Counter()
    ptrs = {b: 0 for b in buckets}

    while len(selected) < target_total:
        progressed = False
        for b in buckets:
            if len(selected) >= target_total:
                break
            if b in bucket_caps and sel_b[b] >= bucket_caps[b]:
                continue
            lst = cands_by_bucket[b]
            while ptrs[b] < len(lst):
                cand = lst[ptrs[b]]
                ptrs[b] += 1
                if sel_vid[cand["video_id"]] < max_per_vid:
                    selected.append(cand)
                    sel_vid[cand["video_id"]] += 1
                    sel_b[b] += 1
                    progressed = True
                    break
        if not progressed:
            break

    return selected


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ids60, id_to_name = parse_60_classes(AVA_ANN / "ava_action_list_v2.2_for_activitynet_2019.pbtxt")
    valid60 = set(ids60)

    fnames = [ln.strip() for ln in (AVA_ANN / "ava_file_names_trainval_v2.1.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    vid_to_fn = {Path(fn).stem: fn for fn in fnames}

    tr_parsed = parse_ava_csv(AVA_ANN / "ava_train_v2.2.csv", valid60)
    va_parsed = parse_ava_csv(AVA_ANN / "ava_val_v2.2.csv", valid60)
    tr_vids = sorted(tr_parsed.keys())
    va_vids = sorted(va_parsed.keys())
    assert len(tr_vids) == 235 and len(va_vids) == 64

    # Partition 64 Val movies deterministically into 32 Fixed-Val and 32 Locked-Test for N4-v5 tubes
    va_fixed_vids = va_vids[:32]
    va_test_vids = va_vids[32:]

    tr_tubes = select_stratified_tubes(tr_parsed, tr_vids, target_total=4500, split_tag="train", seed=42)
    va_tubes = select_stratified_tubes(va_parsed, va_fixed_vids, target_total=400, split_tag="fixed_val", seed=102)
    te_tubes = select_stratified_tubes(va_parsed, va_test_vids, target_total=250, split_tag="locked_test", seed=202)
    all_tubes = tr_tubes + va_tubes + te_tubes

    tubes_by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in all_tubes:
        tubes_by_vid[t["video_id"]].append(t)

    # Shard 0: all 64 Val movies + first 80 Train movies = 144 movies
    # Shard 1: remaining 155 Train movies
    shard0_vids = va_vids + tr_vids[:80]
    shard1_vids = tr_vids[80:]

    def _pack_shard(vlist: list[str], shard_id: int) -> dict[str, Any]:
        movies = []
        for vid in vlist:
            sp = "val" if vid in va_parsed else "train"
            parsed = va_parsed if sp == "val" else tr_parsed
            movies.append(
                {
                    "video_id": vid,
                    "s3_file": vid_to_fn[vid],
                    "split": sp,
                    "run_dfine_det": sp == "val",
                    "keyframes": {str(ts): boxes for ts, boxes in parsed[vid].items()},
                    "tubes": tubes_by_vid.get(vid, []),
                }
            )
        return {"shard_id": shard_id, "n_movies": len(movies), "classes_60": ids60, "id_to_name": id_to_name, "movies": movies}

    s0 = _pack_shard(shard0_vids, 0)
    s1 = _pack_shard(shard1_vids, 1)
    with gzip.open(OUT_DIR / "ava_v22_shard0.json.gz", "wt", encoding="utf-8") as f:
        json.dump(s0, f, separators=(",", ":"))
    with gzip.open(OUT_DIR / "ava_v22_shard1.json.gz", "wt", encoding="utf-8") as f:
        json.dump(s1, f, separators=(",", ":"))

    summary = {
        "classes_60": len(ids60),
        "n_train_movies": len(tr_vids),
        "n_val_movies": len(va_vids),
        "shard0_movies": len(shard0_vids),
        "shard1_movies": len(shard1_vids),
        "tubes_train": len(tr_tubes),
        "tubes_fixed_val": len(va_tubes),
        "tubes_locked_test": len(te_tubes),
        "train_bucket_counts": dict(Counter(t["bucket"] for t in tr_tubes)),
        "fixed_val_bucket_counts": dict(Counter(t["bucket"] for t in va_tubes)),
        "locked_test_bucket_counts": dict(Counter(t["bucket"] for t in te_tubes)),
    }
    (OUT_DIR / "AVA_V22_PLAN_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
