"""Clip lists, labels, groups and splits for the trimmed action datasets HMDB51, CCTV-HAR and MSRDailyActivity3D.

Pure helpers (no model loading). Rules fixed before extraction:
  - Only everyday, non-violent classes are kept (KEEP_CLASSES); weapons, fights and acrobatics are left out.
  - Licences (see D:/datasets/<name>/sources.json): CCTV-HAR uses `usable_clips.txt` (NTU_* and LIVELEAK_*
    excluded); MSRDailyActivity3D is non-commercial research only.
  - Holdout (never train): MSR subjects s09 and s10; for HMDB51 and CCTV-HAR, ~15% of source-video groups by
    a fixed md5 hash, so clips cut from one movie / CCTV recording never straddle train and holdout.
  - Frames: 8 evenly spaced over the clip, or over its centred 7 s window when longer; `step_sec` is recorded
    because these clips are shorter than the 1 Hz, 7 s training tubes.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STEPS = 8
WINDOW_SEC = 7.0
HOLDOUT_PERCENT = 15
MSR_HOLDOUT_SUBJECTS = frozenset({"s09", "s10"})

KEEP_CLASSES: dict[str, frozenset[str]] = {
    "hmdb51": frozenset({
        "brush_hair", "chew", "clap", "climb_stairs", "drink", "eat", "fall_floor", "hug", "laugh", "pick",
        "pour", "run", "shake_hands", "sit", "smile", "smoke", "stand", "talk", "turn", "walk", "wave",
    }),
    "cctv_har": frozenset({"sit", "stand", "walk", "grab", "lying_down", "fall", "run"}),
    "msr_daily3d": frozenset({
        "call cellphone", "cheer up", "drink", "eat", "lie down on sofa", "play game", "play guitar", "read book",
        "sit down", "sit still", "stand up", "toss paper", "use laptop", "use vacuum cleaner", "walk",
        "write on a paper",
    }),
}

# Source class -> shared action name (only where the meaning is the same; the rest keep their own name).
ACTION_MAP = {
    ("hmdb51", "sit"): "sit_down",
    ("hmdb51", "stand"): "stand_up",
    ("hmdb51", "pick"): "pick_up",
    ("msr_daily3d", "sit down"): "sit_down",
    ("msr_daily3d", "stand up"): "stand_up",
    ("cctv_har", "grab"): "pick_up",
}

HMDB_META_KEYS = ("body", "camera_motion", "people", "viewpoint", "quality")


@dataclass(frozen=True)
class Clip:
    dataset: str
    path: Path
    source_class: str
    action: str
    group: str
    split: str
    clip_id: str
    meta: dict[str, str]


def stable_holdout(group: str) -> bool:
    return int(hashlib.md5(group.encode("utf-8")).hexdigest(), 16) % 100 < HOLDOUT_PERCENT


def parse_hmdb_name(stem: str, cls: str) -> tuple[str, dict[str, str]]:
    """`April_09_brush_hair_u_nm_np1_ba_goo_0` -> ('April_09', {body: u, camera_motion: nm, people: np1, ...})."""
    tail = f"_{cls}_"
    head, sep, rest = stem.rpartition(tail)
    if not sep:
        return stem, {}
    parts = rest.split("_")
    meta = dict(zip(HMDB_META_KEYS, parts[: len(HMDB_META_KEYS)], strict=False))
    return head, meta


def cctv_group(stem: str, cls: str) -> str:
    """`UCFCRIME_Arrest041_fall_1` -> 'UCFCRIME_Arrest041'."""
    return re.sub(rf"_{re.escape(cls)}_\d+$", "", stem)


def msr_subject(stem: str) -> str:
    """`a04_s01_e02_rgb` -> 's01'."""
    m = re.search(r"_(s\d+)_", stem)
    return m.group(1) if m else "s??"


def make_clip(dataset: str, path: Path, cls: str) -> Clip:
    stem = path.stem
    meta: dict[str, str] = {}
    if dataset == "hmdb51":
        group, meta = parse_hmdb_name(stem, cls)
        split = "holdout" if stable_holdout(f"hmdb51/{group}") else "train"
    elif dataset == "cctv_har":
        group = cctv_group(stem, cls)
        meta = {"source": stem.split("_")[0]}
        split = "holdout" if stable_holdout(f"cctv_har/{group}") else "train"
    elif dataset == "msr_daily3d":
        group = msr_subject(stem)
        split = "holdout" if group in MSR_HOLDOUT_SUBJECTS else "train"
    else:
        raise ValueError(f"unknown dataset {dataset}")
    action = ACTION_MAP.get((dataset, cls), cls.replace(" ", "_"))
    clip_id = f"{dataset}__{cls.replace(' ', '_')}__{stem}"
    return Clip(dataset, path, cls, action, f"{dataset}/{group}", split, clip_id, meta)


def list_clips(dataset: str, root: Path) -> list[Clip]:
    """Clips of the kept classes. `root` is D:/datasets/<dataset>."""
    keep = KEEP_CLASSES[dataset]
    if dataset == "hmdb51":
        paths = sorted((root / "raw/hmdb51_org").glob("*/*.avi"))
    elif dataset == "cctv_har":
        lines = (root / "usable_clips.txt").read_text(encoding="utf-8").split()
        paths = [root / ln for ln in lines]
    elif dataset == "msr_daily3d":
        paths = sorted((root / "raw").glob("*/*.avi"))
    else:
        raise ValueError(f"unknown dataset {dataset}")
    return [make_clip(dataset, p, p.parent.name) for p in paths if p.parent.name in keep]


def sample_indices(n_frames: int, fps: float) -> tuple[list[int], float]:
    """8 frame indices over the clip (or its centred 7 s window) and the step length in seconds."""
    if n_frames < STEPS:
        return [], 0.0
    fps = fps if fps > 0 else 30.0
    win = min(n_frames, round(WINDOW_SEC * fps) + 1)
    start = (n_frames - win) // 2
    idx = np.linspace(start, start + win - 1, STEPS).round().astype(int).tolist()
    return idx, round((idx[-1] - idx[0]) / (STEPS - 1) / fps, 3)
