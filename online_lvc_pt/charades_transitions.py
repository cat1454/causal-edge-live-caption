"""Pure helpers for Charades sit-down / stand-up person tubes (no model loading; unit-tested).

Rules (fixed before extraction):
  - Main person: the largest confident box over the 8 steps, linked to neighbouring steps by IoU or
    centre distance. Linking only picks WHICH person; each step's crop uses that step's own box or the
    last earlier box (causal forward-fill), never a later one.
  - Person entering / leaving: leading and trailing steps without the main person are dropped; the
    remaining run must have >= MIN_RUN_STEPS steps and gaps inside it of <= MAX_GAP_STEPS.
  - Crowding: a tube is rejected only when another person of comparable size (area >= CROWD_AREA_RATIO
    of the main box) stands close (centre distance < CROWD_DIST_HEIGHTS main heights) in
    >= CROWD_MIN_STEPS steps. Duplicate boxes of the main person (IoU >= DUP_IOU) are ignored.
  - Pose check: per-step thigh ratio = vertical hip-knee extent / vertical shoulder-hip extent from
    COCO-17 keypoints. Sitting shortens it. delta = mean(last 2 measured steps) - mean(first 2);
    sit_down needs delta <= -threshold, stand_up needs delta >= +threshold.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

Box = list[float]
PersonDets = Sequence[tuple[Sequence[float], float]]

PERSON_MIN_SCORE = 0.40
PERSON_SOFT_SCORE = 0.25
PERSON_MIN_HEIGHT_PX = 36.0
LINK_MIN_IOU = 0.20
LINK_MAX_DIST_HEIGHTS = 0.50
MIN_RUN_STEPS = 5
MAX_GAP_STEPS = 2
DUP_IOU = 0.50
CROWD_AREA_RATIO = 0.50
CROWD_DIST_HEIGHTS = 1.00
CROWD_MIN_STEPS = 3
KP_MIN_CONF = 0.30
SHOULDERS, HIPS, KNEES = (5, 6), (11, 12), (13, 14)
MIN_TORSO_NORM = 0.03
ENDPOINT_STEPS = 2
ACTION_SIGN = {"sit_down": -1.0, "stand_up": 1.0}


def _area(b: Sequence[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.0


def _centre_dist_heights(a: Sequence[float], ref: Sequence[float]) -> float:
    ax, ay = 0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3])
    rx, ry = 0.5 * (ref[0] + ref[2]), 0.5 * (ref[1] + ref[3])
    return math.hypot(ax - rx, ay - ry) / max(1.0, ref[3] - ref[1])


def _scored_people(dets: PersonDets, min_score: float) -> list[Box]:
    keep = [(float(s), [float(v) for v in b]) for b, s in dets if float(s) >= min_score]
    keep = [(s, b) for s, b in keep if b[3] - b[1] >= PERSON_MIN_HEIGHT_PX]
    return [b for _, b in sorted(keep, key=lambda x: -x[0])]


def usable_people(dets: PersonDets) -> list[Box]:
    """Boxes with score >= PERSON_SOFT_SCORE and height >= PERSON_MIN_HEIGHT_PX, best score first."""
    return _scored_people(dets, PERSON_SOFT_SCORE)


def confident_people(dets: PersonDets) -> list[Box]:
    """Same as `usable_people` with score >= PERSON_MIN_SCORE (used to pick the seed)."""
    return _scored_people(dets, PERSON_MIN_SCORE)


def _best_link(prev: Sequence[float], cands: Sequence[Box]) -> Box | None:
    scored = [(_iou(prev, c), -_centre_dist_heights(c, prev), c) for c in cands]
    ok = [x for x in scored if x[0] >= LINK_MIN_IOU or -x[1] <= LINK_MAX_DIST_HEIGHTS]
    return max(ok, key=lambda x: (x[0], x[1]))[2] if ok else None


def link_main_track(steps: Sequence[PersonDets]) -> list[Box | None]:
    """Main-person box per step (None where not found). Seed = largest confident box over all steps."""
    people = [usable_people(d) for d in steps]
    seeds = [(i, b) for i, d in enumerate(steps) for b in confident_people(d)]
    if not seeds:
        return [None] * len(steps)
    seed_i, seed_b = max(seeds, key=lambda x: _area(x[1]))
    track: list[Box | None] = [None] * len(steps)
    track[seed_i] = seed_b
    for order in (range(seed_i + 1, len(steps)), range(seed_i - 1, -1, -1)):
        ref = seed_b
        for i in order:
            hit = _best_link(ref, people[i])
            if hit is not None:
                track[i], ref = hit, hit
    return track


def causal_run(track: Sequence[Box | None]) -> tuple[int, int, list[Box]] | None:
    """(first, last, boxes) of the seen run with inner gaps forward-filled; None if too short or gappy."""
    seen = [i for i, b in enumerate(track) if b is not None]
    if not seen:
        return None
    first, last = seen[0], seen[-1]
    if last - first + 1 < MIN_RUN_STEPS:
        return None
    filled: list[Box] = []
    gap = 0
    for i in range(first, last + 1):
        b = track[i]
        if b is None:
            gap += 1
            if gap > MAX_GAP_STEPS:
                return None
            filled.append(filled[-1])
        else:
            gap = 0
            filled.append(b)
    return first, last, filled


def crowded_steps(track: Sequence[Box | None], steps: Sequence[PersonDets]) -> int:
    """Steps where a comparable-size, non-duplicate person stands close to the main person."""
    n = 0
    for main, dets in zip(track, steps, strict=True):
        if main is None:
            continue
        for b in usable_people(dets):
            if _iou(b, main) >= DUP_IOU:
                continue
            if _area(b) >= CROWD_AREA_RATIO * _area(main) and _centre_dist_heights(b, main) < CROWD_DIST_HEIGHTS:
                n += 1
                break
    return n


def thigh_ratio(pose51: Sequence[float]) -> float:
    """Vertical hip-knee / shoulder-hip extent from crop-relative (x, y, conf) COCO-17; NaN if not visible."""
    kp = np.asarray(pose51, dtype=np.float64).reshape(17, 3)

    def mean_y(ids: tuple[int, int]) -> float:
        ys = [kp[i, 1] for i in ids if kp[i, 2] >= KP_MIN_CONF]
        return float(np.mean(ys)) if ys else math.nan

    sh, hip, knee = mean_y(SHOULDERS), mean_y(HIPS), mean_y(KNEES)
    torso = hip - sh
    if math.isnan(torso) or math.isnan(knee) or torso < MIN_TORSO_NORM:
        return math.nan
    return max(0.0, knee - hip) / torso


def posture_delta(ratios: Sequence[float]) -> float:
    """mean(last ENDPOINT_STEPS measured) - mean(first ENDPOINT_STEPS measured); NaN if < 2*ENDPOINT_STEPS."""
    vals = [r for r in ratios if not math.isnan(r)]
    if len(vals) < 2 * ENDPOINT_STEPS:
        return math.nan
    return float(np.mean(vals[-ENDPOINT_STEPS:]) - np.mean(vals[:ENDPOINT_STEPS]))


def verify_transition(action: str, delta: float, threshold: float) -> bool | None:
    """True/False against the expected direction; None when the pose could not be measured."""
    if math.isnan(delta):
        return None
    return ACTION_SIGN[action] * delta >= threshold
