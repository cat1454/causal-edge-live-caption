"""Unit tests for the pure helpers of `scripts/eval_pt_c1_person_v5_paper_suite.py`."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.eval_pt_c1_person_v5_paper_suite import (
    T_STEPS,
    ablation_inputs,
    hallucinated_mentions,
    live_score_curves,
    prefix_view,
    traj_prefix_view,
)


def _seq(n: int = 2, d: int = 3) -> np.ndarray:
    return np.arange(n * T_STEPS * d, dtype=np.float32).reshape(n, T_STEPS, d)


def test_prefix_view_keeps_shape_and_uses_only_first_k_steps() -> None:
    x = _seq()
    out = prefix_view(x, 3)
    assert out.shape == x.shape
    np.testing.assert_array_equal(out[:, -3:], x[:, :3])
    np.testing.assert_array_equal(out[:, :5], np.repeat(x[:, :1], 5, axis=1))


def test_prefix_view_full_length_is_identity() -> None:
    x = _seq()
    np.testing.assert_array_equal(prefix_view(x, T_STEPS), x)


def test_prefix_view_never_reads_future_steps() -> None:
    x = _seq()
    y = x.copy()
    y[:, 4:] += 1000.0
    np.testing.assert_array_equal(prefix_view(x, 4), prefix_view(y, 4))


def test_traj_prefix_view_zeroes_velocity_on_padding_and_first_real_step() -> None:
    tr = np.random.default_rng(0).random((2, T_STEPS, 8)).astype(np.float32)
    out = traj_prefix_view(tr, 3)
    assert out.shape == tr.shape
    assert np.all(out[:, :6, 4:8] == 0.0)
    np.testing.assert_array_equal(out[:, :5, :4], np.repeat(tr[:, :1, :4], 5, axis=1))
    np.testing.assert_array_equal(out[:, 6:], tr[:, 1:3])


def test_hallucinated_mentions_counts_ungrounded_objects_and_colours() -> None:
    ref = "A person holds a cup near a table."
    assert hallucinated_mentions("A person in a red shirt holds a phone.", ref, []) == 2
    assert hallucinated_mentions("A person holds a cup.", ref, []) == 0
    assert hallucinated_mentions("A person uses a laptop.", ref, ["laptop"]) == 0


def test_live_score_curves_match_cumulative_and_window_means() -> None:
    inst = {"METEOR": np.array([[0.1, 0.3, 0.5]])}
    fp = np.array([[0.0, 1.0, 0.0]])
    out = live_score_curves(inst, fp, window=2)["METEOR"]
    assert out["LS"] == pytest.approx([10.0, 20.0, 30.0])
    assert out["hLS"] == pytest.approx([10.0, 20.0, 40.0])
    assert out["wLS"][0] == pytest.approx(10.0)
    assert out["wLS"][1] == pytest.approx(20.0 * np.exp(-0.5), abs=0.01)
    assert out["whLS"][2] == pytest.approx(40.0 * np.exp(-0.5), abs=0.01)


def test_ablation_no_temporal_repeats_newest_step() -> None:
    t, c, p = _seq(), _seq(), _seq(d=93)
    tr = np.random.default_rng(1).random((2, T_STEPS, 8)).astype(np.float32)
    co = np.ones((2, 15), dtype=np.float32)
    a_t, _, a_tr, a_co, _ = ablation_inputs("no_temporal", t, c, tr, co, p)
    np.testing.assert_array_equal(a_t, np.repeat(t[:, -1:], T_STEPS, axis=1))
    assert np.all(a_tr[..., 4:8] == 0.0)
    np.testing.assert_array_equal(a_co, co)


def test_ablation_rejects_unknown_variant() -> None:
    x = _seq()
    with pytest.raises(ValueError):
        ablation_inputs("bogus", x, x, x, x, x)
