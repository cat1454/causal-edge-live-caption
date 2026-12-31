"""Scores and decision rule of the v8-direction comparison."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.compare_pt_c1_v8_direction import (
    claim_rate,
    decide_v8,
    net_parts,
    v7_gates,
)

SIT, STAND = "A person stands, then sits down.", "A person sits on a chair, then stands up."
PASSING = {
    "net_delta_per_seed": [5.0, 1.0, 2.0], "net_delta_ci95": [0.5, 9.0], "reversed_delta_per_seed": [-1.0, -2.0, -3.0],
    "other_added_delta": -3.0, "not_added_delta": 0.0, "claim_delta": 3.0, "v7_gates_against_v5": {"a": True},
}


def test_net_parts_scores_right_reversed_and_neither():
    rows = [{"family": f} for f in ("sit_down", "sit_down", "stand_up", "walk")]
    out = net_parts(rows, [SIT, STAND, "A person walks.", SIT])
    assert out[:3].tolist() == [1.0, -1.0, 0.0] and np.isnan(out[3])


def test_claim_rate_skips_sit_stand_and_lie_down():
    rows = [{"family": f} for f in ("sit_down", "lie_down", "walk", "object_use")]
    assert claim_rate(rows, [SIT, SIT, SIT, "A person holds a phone."]) == 50.0


@pytest.mark.parametrize(("change", "failed"), [
    ({}, None),
    ({"net_delta_per_seed": [5.0, 0.0, 2.0]}, "net_up_on_every_seed"),
    ({"net_delta_ci95": [-0.1, 9.0]}, "net_ci_above_zero"),
    ({"reversed_delta_per_seed": [-1.0, 0.0, -3.0]}, "reversed_down_on_every_seed"),
    ({"other_added_delta": -3.1}, "other_added_kept"),
    ({"not_added_delta": -3.1}, "not_added_kept"),
    ({"claim_delta": 3.1}, "claims_kept"),
    ({"v7_gates_against_v5": {"a": True, "b": False}}, "still_passes_v7_gates_against_v5"),
])
def test_decide_v8(change, failed):
    assert [k for k, ok in decide_v8({**PASSING, **change}).items() if not ok] == ([failed] if failed else [])


def test_v7_gates_compare_v8_with_v5():
    rows = [{"family": f, "dataset": "msr_daily3d", "session_key": f"g{i}"} for f in ("sit_down", "walk") for i in range(10)]
    hit = {"v5": np.zeros((3, 20)), "v8": np.tile(np.array([1.0] * 10 + [0.0] * 10), (3, 1))}
    fv = {"v5": {"METEOR": 23.5, "halluc_caption_pct": 12.0}, "v8": {"METEOR": 23.5, "halluc_caption_pct": 13.5}}
    m, gates = v7_gates(hit, fv, rows, {"added": ["sit_down"], "other": ["walk"], "added_slow": ["sit_down"]})
    assert m["added_delta_per_seed"] == [100.0] * 3
    assert [k for k, ok in gates.items() if not ok] == ["halluc_kept"]


