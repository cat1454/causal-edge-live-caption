"""Unit tests for online_lvc_pt.charades_transitions (main-person linking, causal fill, crowding, pose check)."""

from __future__ import annotations

import math

import numpy as np

from online_lvc_pt.charades_transitions import (
    causal_run,
    crowded_steps,
    link_main_track,
    posture_delta,
    thigh_ratio,
    verify_transition,
)

MAIN = [100.0, 50.0, 160.0, 250.0]
FAR_SMALL = [400.0, 100.0, 420.0, 150.0]


def _shift(b: list[float], dx: float) -> list[float]:
    return [b[0] + dx, b[1], b[2] + dx, b[3]]


def _pose(shoulder_y: float, hip_y: float, knee_y: float, conf: float = 0.9) -> list[float]:
    kp = np.zeros((17, 3))
    kp[:, 2] = 0.0
    for i, y in ((5, shoulder_y), (6, shoulder_y), (11, hip_y), (12, hip_y), (13, knee_y), (14, knee_y)):
        kp[i] = (0.5, y, conf)
    return kp.reshape(-1).tolist()


def test_link_follows_moving_person_and_ignores_far_small_box() -> None:
    # Arrange
    steps = [[(_shift(MAIN, 5 * t), 0.9), (FAR_SMALL, 0.8)] for t in range(8)]
    # Act
    track = link_main_track(steps)
    # Assert
    assert all(b is not None and abs(b[0] - (100 + 5 * t)) < 1e-6 for t, b in enumerate(track))


def test_link_handles_person_entering_late() -> None:
    # Arrange: nobody in the first 2 steps
    steps = [[] for _ in range(2)] + [[(_shift(MAIN, 3 * t), 0.9)] for t in range(6)]
    # Act
    track = link_main_track(steps)
    # Assert
    assert track[:2] == [None, None] and all(b is not None for b in track[2:])


def test_link_returns_all_none_without_confident_person() -> None:
    assert link_main_track([[(MAIN, 0.3)]] * 8) == [None] * 8


def test_causal_run_drops_leading_empty_and_forward_fills_gap() -> None:
    # Arrange
    a, b = MAIN, _shift(MAIN, 10)
    track = [None, a, a, None, b, b, None, None]
    # Act
    run = causal_run(track)
    # Assert: run is steps 1..5, the gap at 3 copies the EARLIER box (never the later one)
    assert run is not None
    first, last, boxes = run
    assert (first, last) == (1, 5)
    assert boxes[2] == a and boxes[3] == b


def test_causal_run_rejects_short_or_gappy_runs() -> None:
    assert causal_run([None, None, None, None, MAIN, MAIN, MAIN, MAIN]) is None
    assert causal_run([MAIN, None, None, None, MAIN, MAIN, MAIN, MAIN]) is None
    assert causal_run([None] * 8) is None


def test_crowded_counts_only_close_comparable_non_duplicate_people() -> None:
    # Arrange
    close_big = _shift(MAIN, 70)
    duplicate = [101.0, 52.0, 161.0, 249.0]
    steps_close = [[(MAIN, 0.9), (close_big, 0.8)]] * 8
    steps_far = [[(MAIN, 0.9), (FAR_SMALL, 0.8), (duplicate, 0.5)]] * 8
    track = [MAIN] * 8
    # Act / Assert
    assert crowded_steps(track, steps_close) == 8
    assert crowded_steps(track, steps_far) == 0


def test_thigh_ratio_standing_vs_sitting_and_hidden_legs() -> None:
    standing = thigh_ratio(_pose(0.25, 0.50, 0.75))
    sitting = thigh_ratio(_pose(0.25, 0.50, 0.55))
    hidden = thigh_ratio(_pose(0.25, 0.50, 0.75, conf=0.1))
    assert math.isclose(standing, 1.0) and math.isclose(sitting, 0.2)
    assert math.isnan(hidden)


def test_posture_delta_and_verify_direction() -> None:
    # Arrange
    sit_down = [1.0, 1.0, 0.8, math.nan, 0.4, 0.2, 0.2]
    # Act
    d = posture_delta(sit_down)
    # Assert
    assert math.isclose(d, -0.8)
    assert verify_transition("sit_down", d, 0.3) is True
    assert verify_transition("stand_up", d, 0.3) is False
    assert verify_transition("sit_down", posture_delta([1.0, math.nan, 0.2]), 0.3) is None


def test_pick_threshold_prefers_rejecting_wrong_windows() -> None:
    # Arrange: shown windows move strongly, the wrong one moves weakly
    from scripts.extract_pt_charades_transitions import pick_threshold

    deltas = [("shown", "sit_down", -0.6), ("shown", "stand_up", 0.5), ("wrong_or_unclear", "sit_down", -0.12), ("partial", "sit_down", -0.05)]
    # Act
    thr, table = pick_threshold(deltas)
    # Assert
    assert thr == 0.15
    assert next(r for r in table if r["threshold"] == thr)["wrong_pass"] == 0
