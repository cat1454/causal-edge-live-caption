"""Play a person tube backwards: same person, clothes and room, opposite direction of movement (train-time negatives only)."""

from __future__ import annotations

import numpy as np

BOX = slice(0, 4)
VELOCITY = slice(4, 8)


def reverse_steps(arr: np.ndarray, n_obs: int) -> np.ndarray:
    """Reverse the `n_obs` observed steps of one `[T, D]` tube; the tail repeats the new last step, as in the tube banks."""
    if not 1 <= n_obs <= len(arr):
        raise ValueError(f"n_obs={n_obs} outside 1..{len(arr)}")
    order = np.r_[np.arange(n_obs)[::-1], np.zeros(len(arr) - n_obs, dtype=int)]
    return arr[order]


def reverse_trajectory(traj: np.ndarray, n_obs: int) -> np.ndarray:
    """Reverse `[cx, cy, w, h, dcx, dcy, dw, dh]` and recompute the backward differences."""
    out = reverse_steps(traj, n_obs).copy()
    out[0, VELOCITY] = 0.0
    out[1:, VELOCITY] = out[1:, BOX] - out[:-1, BOX]
    return out
