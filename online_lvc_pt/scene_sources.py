"""Where the whole-frame view of every C1 tube step comes from. Lookup only: no model, no decoding.

The packed v5 cache keeps no tube ids. Its box trajectories are stored unchanged, so each cache row is found again in the
tube banks by its exact trajectory bytes (and by its tight CLIP feature when two tubes share a trajectory).
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

STEPS = 8
ROOT = Path(__file__).resolve().parents[1]
AVA_TUBES, AVA_FEATS = Path("D:/datasets/ava_v22_kaggle_out"), Path("D:/datasets/ava_v22_feats_unpacked")
MEVA_FEATS = Path("D:/datasets")
MEVA_V4 = ROOT / "output/pt_n4_v4"
BANKS = {
    "meva": (MEVA_V4 / "kaggle_out/meva_v4_manifest.jsonl", MEVA_V4 / "kaggle_out/meva_v4_features.npz", "meva_v4_index"),
    "charades": (ROOT / "output/pt_n4_v3/charades_v3_manifest.jsonl", ROOT / "output/pt_n4_v3/charades_v3_features.npz", "charades_index"),
    "local": (ROOT / "output/pt_n4_v2/tubes_manifest_v2.jsonl", Path("D:/datasets/pt_n4_v2_person_tubes/n4_v2_person_tubes.npz"), "index"),
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_banks() -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Every tube of the v5 source banks except Locked-Test, with its raw arrays."""
    sets = [("ava", p, p.with_suffix(".npz"), None) for p in sorted(AVA_TUBES.glob("ava_v5_tubes_s*.jsonl"))]
    sets += [(name, *paths) for name, paths in BANKS.items()]
    rows, arrays = [], defaultdict(list)
    for source, jsonl, npz, key in sets:
        items = read_jsonl(jsonl)
        keep = [(i if key is None else int(r[key]), r) for i, r in enumerate(items) if r["split"] != "locked_test"]
        with np.load(npz) as z:
            for name in ("tight_cls", "traj"):
                arrays[name].append(z[name][[i for i, _ in keep]])
        rows += [{**r, "source": source} for _, r in keep]
    return rows, {k: np.concatenate([a.astype(np.float16 if k == "tight_cls" else np.float32) for a in v]) for k, v in arrays.items()}


def match_rows(traj: np.ndarray, tight: np.ndarray, bank_traj: np.ndarray, bank_tight: np.ndarray) -> list[int]:
    """Bank index of every cache row: exact trajectory, ties broken by the closest tight feature."""
    where: dict[bytes, list[int]] = defaultdict(list)
    for j, t in enumerate(bank_traj):
        where[t.tobytes()].append(j)
    out = []
    for i, t in enumerate(traj):
        found = where.get(t.tobytes(), [])
        if not found:
            raise LookupError(f"cache row {i} is in no tube bank")
        gap = [float(np.abs(bank_tight[j].astype(np.float32) - tight[i]).mean()) for j in found]
        out.append(found[int(np.argmin(gap))])
    return out


def ava_scene(video_id: str, person_id: str, tight: np.ndarray) -> np.ndarray | None:
    """Whole-frame features at the keyframes whose stored person features are the tube's own."""
    path = next((p for s in ("train", "val") if (p := AVA_FEATS / s / f"{video_id}.npz").is_file()), None)
    if path is None:
        return None
    with np.load(path) as z:
        mine = np.flatnonzero(z["gt_pids"].astype(str) == str(person_id))
        ts_of = {v.tobytes(): int(t) for v, t in zip(z["gt_tight"][mine].astype(np.float16), z["gt_ts"][mine], strict=True)}
        ts = [ts_of.get(v.tobytes()) for v in tight.astype(np.float16)]
        at = {int(t): i for i, t in enumerate(z["frame_ts"])}
        if any(t is None or t not in at for t in ts) or ts != sorted(ts):
            return None
        return z["frame_cls"][[at[t] for t in ts]].astype(np.float16)


def meva_plan() -> dict[str, dict[str, Any]]:
    """tube_id -> frame indices, first person box per step, S3 key of the public video."""
    with gzip.open(MEVA_V4 / "meva_v4_candidates.json.gz", "rt", encoding="utf-8") as f:
        videos = json.load(f)["videos"]
    return {e["tube_id"]: {"video_id": v["video_id"], "s3_key": v["s3_key"], "frames": e["frame_indices"]} for v in videos for e in v["events"]}


def meva_frame_features(video_ids: Iterable[str]) -> dict[str, dict[int, np.ndarray]]:
    """video -> frame index -> whole-frame feature, from the earlier MEVA extractions."""
    need, out = set(video_ids), defaultdict(dict)
    for path in sorted(MEVA_FEATS.glob("meva*/**/*.npz")):
        if path.stem not in need:
            continue
        with np.load(path, allow_pickle=False) as z:
            if "full_cls" not in z.files or "meta_json" not in z.files:
                continue
            full, events = z["full_cls"], json.loads(str(z["meta_json"]))["events"]
        if len(events) != len(full) or any("frame_indices" not in e for e in events):
            continue
        for e, f in zip(events, full, strict=True):
            out[path.stem].update(zip(e["frame_indices"], f, strict=True))
    return out


def scene_at(frames: Sequence[int], known: dict[int, np.ndarray]) -> np.ndarray | None:
    return np.stack([known[f] for f in frames]).astype(np.float16) if all(f in known for f in frames) else None
