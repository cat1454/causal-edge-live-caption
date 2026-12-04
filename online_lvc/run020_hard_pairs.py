"""Build time-disjoint, same-camera hard negatives for the Run 020 clip loss."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from scratch_caption.common import read_json

ACTION_PAIRS = {frozenset(pair) for pair in (
    ("take out", "put in"), ("take out", "put on"), ("take lid", "put lid"),
    ("wash", "dry"), ("wash", "move"), ("clean", "move"), ("open", "close"),
    ("pour", "move"), ("pour", "fill"), ("grab", "put"), ("hold", "put"),
    ("wash", "hold"), ("dry", "hold"), ("pour", "hold"),
)}


def mine_pairs(rows, max_gap=15):
    groups = defaultdict(list)
    for row in rows:
        key = (row.get("source", ""), row["split"], row["video_id"], row.get("subject"), row.get("camera"))
        groups[key].append(row)
    candidates = []
    for group in groups.values():
        group.sort(key=lambda row: (row.get("start_sec", row["clip_start"]), row["clip_start"], row["id"]))
        for i, left in enumerate(group):
            for right in group[i+1:]:
                gap = right.get("start_sec", right["clip_start"]) - left.get("end_sec", left["clip_end"])
                if gap > max_gap:
                    break
                common = set(left["objects"]) & set(right["objects"])
                if gap < 0 or not common or frozenset((left["action"], right["action"])) not in ACTION_PAIRS:
                    continue
                candidates.append(dict(left=left["id"], right=right["id"], objects=sorted(common),
                                       video_id=left["video_id"], split=left["split"], gap_sec=round(gap, 3),
                                       actions=[left["action"], right["action"]], review="pending_visual_review"))
    return candidates


def load_fixed_camera(path: Path):
    data = read_json(path)
    base = path.parent.resolve()
    subjects = {}
    rows = []
    seen = set()
    for row in data["rows"]:
        key = (row["source"], row["subject"])
        split = row["split"]
        if subjects.setdefault(key, split) != split or row["id"] in seen:
            raise ValueError("Fixed-camera participant crosses splits or has duplicate clips")
        seen.add(row["id"])
        if split != "train":
            continue
        media = (base / row["cache"]).resolve()
        if not media.is_file() or not media.is_relative_to(base):
            raise ValueError(f"Invalid fixed-camera clip {row['id']}")
        rows.append(dict(case_id=row["id"], dataset="fixed_camera", split="train",
                         source=row.get("source", ""), video_id=row.get("video_id", ""),
                         cache=str(media), sentences=[row["caption"]], events=[]))
    if not rows:
        raise ValueError("Fixed-camera manifest has no training rows")
    return rows


def review_pairs(path, records):
    by_id = {row["case_id"]: i for i, row in enumerate(records)}
    approved = set()
    for row in read_json(path)["pairs"]:
        if row["split"] != "train" or row["review"] != "approved":
            continue
        left, right = row["left"], row["right"]
        if left not in by_id or right not in by_id or left == right:
            raise ValueError("Approved pair is outside the training manifest")
        approved.add(tuple(sorted((by_id[left], by_id[right]))))
    if not approved:
        raise ValueError("No visually approved training pairs")
    return sorted(approved)


def colocate_pairs(batches, pairs, records, seed):
    """Reorder real active slots so approved pairs share a batch without changing sampled clips."""
    mixed = [(list(indices), list(flags)) for indices, flags in batches]
    wanted = {i for pair in pairs for i in pair}
    slots = {}
    for b, (indices, flags) in enumerate(mixed):
        for j, (index, synth) in enumerate(zip(indices, flags)):
            if index in wanted and not synth:
                slots[index] = (b, j)
    rng = np.random.default_rng(seed)
    locked = set()
    for pair_i in rng.permutation(len(pairs)):
        left, right = pairs[int(pair_i)]
        if left not in slots or right not in slots:
            continue
        a, b = slots[left], slots[right]
        if a in locked or b in locked:
            continue
        if a[0] != b[0]:
            indices, flags = mixed[a[0]]
            targets = [(a[0], i) for i, (idx, fake) in enumerate(zip(indices, flags))
                       if not fake and records[idx]["sentences"] and (a[0], i) not in locked and i != a[1]]
            if not targets:
                continue
            dest = targets[0]
            displaced = mixed[dest[0]][0][dest[1]]
            mixed[b[0]][0][b[1]] = displaced
            mixed[dest[0]][0][dest[1]] = right
            if displaced in slots:
                slots[displaced] = b
            slots[right] = dest
        locked.update((a, slots[right]))
    return mixed


def hard_mask(indices, flags, pair_set, device):
    active_indices = {index: position for position, (index, flag) in enumerate(zip(indices, flags)) if not flag}
    edges = [(active_indices[a], active_indices[b]) for a, b in pair_set if a in active_indices and b in active_indices]
    if not edges:
        return None
    mask = torch.zeros((len(indices), len(indices)), dtype=torch.bool, device=device)
    left, right = zip(*edges)
    mask[left, right] = True
    mask[right, left] = True
    return mask
