"""Detect tubes whose first or last steps left the person (a TV, a picture, a wall after the person went away).

`end_link` compares the first 1-2 and the last 1-2 observed steps with the rest of the tube (tight-crop CLIP-L/14
cosine, best match). Threshold chosen on 2026-12-15 by viewing the lowest-ranked Charades strips: below 0.65 most
low tails are TVs, pictures or walls, and about a third of low heads; the rest are extreme close-ups.
"""

from __future__ import annotations

import numpy as np

MIN_END_LINK = 0.65
MIN_STEPS = 4


def end_link(tight: np.ndarray, run_steps: list[int]) -> float:
    """Lowest best-match cosine of a 1-2 step head or tail against the remaining observed steps (1.0 if too short)."""
    a, b = run_steps
    f = tight[a : b + 1].astype(np.float32)
    if len(f) < MIN_STEPS:
        return 1.0
    f /= np.linalg.norm(f, axis=-1, keepdims=True) + 1e-8
    sim = f @ f.T
    return min(float(block.max()) for k in (1, 2) for block in (sim[:k, k:], sim[-k:, :-k]))


def keeps_person(tight: np.ndarray, run_steps: list[int]) -> bool:
    return end_link(tight, run_steps) >= MIN_END_LINK
