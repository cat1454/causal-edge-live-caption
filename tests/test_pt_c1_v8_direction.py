"""Time reversal, dev split and direction loss of v8-direction."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from online_lvc_pt.time_reversal import reverse_steps, reverse_trajectory
from scripts.prepare_pt_daily_action_full import read_jsonl
from scripts.train_pt_c1_person_v8_direction import (
    TEMPLATES,
    V5_DIR,
    V7_DIR,
    dev_groups,
    direction_scores,
    false_direction,
    make_extra_loss,
    other_tubes,
    reversed_features,
)


def test_reverse_steps_keeps_padding_at_the_end():
    arr = np.array([[0], [1], [2], [2], [2]])
    assert reverse_steps(arr, 3).ravel().tolist() == [2, 1, 0, 0, 0]
    assert reverse_steps(reverse_steps(arr, 3), 3).ravel().tolist() == arr.ravel().tolist()
    with pytest.raises(ValueError, match="n_obs"):
        reverse_steps(arr, 0)


def test_reverse_trajectory_flips_velocity_and_zeroes_padding():
    traj = np.zeros((4, 8), dtype=np.float32)
    traj[:, 1] = [0.2, 0.5, 0.6, 0.6]
    traj[1:, 5] = [0.3, 0.1, 0.0]
    out = reverse_trajectory(traj, 3)
    assert np.allclose(out[:, 1], [0.6, 0.5, 0.2, 0.2])
    assert np.allclose(out[:, 5], [0.0, -0.1, -0.3, 0.0])
    assert np.allclose(reverse_trajectory(out, 3), traj)


@pytest.mark.skipif(not (V7_DIR / "extra_train.npz").is_file(), reason="needs the v7 data")
def test_reversed_features_match_the_packed_tubes():
    rows = read_jsonl(V7_DIR / "extra_train.jsonl")
    pick = [i for i, r in enumerate(rows) if r["run_steps"] in ([0, 7], [2, 7])][:40]
    with np.load(V5_DIR / "n4_v5_packed_cache.npz") as d:
        norm = {k[3:]: d[k] for k in d.files if k.startswith("ns_")}
    back = reversed_features([rows[i] for i in pick], norm)
    with np.load(V7_DIR / "extra_train.npz") as z:
        for j, i in enumerate(pick):
            n = rows[i]["run_steps"][1] - rows[i]["run_steps"][0] + 1
            assert np.allclose(back["t"][j], reverse_steps(z["t"][i], n))


def test_dev_groups_take_whole_groups_of_each_source():
    rows = [{"dataset": d, "session_key": f"g{i}", "family": f} for d in ("a", "b") for i in range(8) for f in ("sit_down", "stand_up")]
    held = dev_groups(rows)
    assert len(held) == 4 and {d for d, _ in held} == {"a", "b"}
    assert dev_groups(rows[:4]) == set()


def test_direction_scores_count_reversed_captions():
    rows = [{"family": "sit_down"}] * 2 + [{"family": "stand_up"}] * 2
    preds = ["A person stands, then sits down.", "A person sits on a chair, then stands up.", "A person sits on a chair, then stands up.", "A person walks."]
    s = direction_scores(rows, preds)
    assert (s["right"], s["reversed"], s["net"]) == (50.0, 25.0, 25.0)


class _FakeModel:
    """Caption loss that depends on whether the prefix says 'forward' (1) or 'backward' (0)."""

    def encode_prefix(self, t, c, tr, co, p):
        return t, None

    def sequence_nll(self, pref, ids, msk, label_smoothing=0.0):
        return 2.0 - pref[:, 0, 0]


def test_reverse_arm_penalises_only_when_backwards_fits_as_well(monkeypatch):
    import scripts.train_pt_c1_person_v8_direction as m

    monkeypatch.setattr(m, "_encode_lm_batch", lambda caps, tok, max_len: (torch.ones(len(caps), 3), torch.ones(len(caps), 3)))
    rows = [{"family": f, "caption": "x"} for f in ("sit_down", "stand_up") for _ in range(8)]
    ones, zeros = ({k: np.full((16, 1, 1), v, dtype=np.float32) for k in ("t", "c", "tr", "co", "p")} for v in (1.0, 0.0))
    over = make_extra_loss("oversample", rows, ones, {}, 0, "cpu")(_FakeModel(), None)
    assert make_extra_loss("reverse", rows, ones, zeros, 0, "cpu")(_FakeModel(), None) == pytest.approx(float(over))
    assert make_extra_loss("reverse", rows, ones, ones, 0, "cpu")(_FakeModel(), None) == pytest.approx(float(over) + 0.5 * 0.45)
    assert make_extra_loss("base", rows, ones, {}, 0, "cpu") is None


def test_templates_are_true_opposites():
    from online_lvc_pt.action_agreement import agrees

    for sit, stand in TEMPLATES:
        assert agrees(sit, "sit_down") and not agrees(sit, "stand_up")
        assert agrees(stand, "stand_up") and not agrees(stand, "sit_down")


def test_mix_arm_adds_the_caption_loss_of_other_families(monkeypatch):
    import scripts.train_pt_c1_person_v8_direction as m

    monkeypatch.setattr(m, "_encode_lm_batch", lambda caps, tok, max_len: (torch.ones(len(caps), 3), torch.ones(len(caps), 3)))
    rows = [{"family": f, "caption": "x"} for f in ("sit_down", "stand_up", "drink") for _ in range(16)]
    ones = {k: np.ones((48, 1, 1), dtype=np.float32) for k in ("t", "c", "tr", "co", "p")}
    plain = make_extra_loss("reverse", rows, ones, ones, 0, "cpu")(_FakeModel(), None)
    mixed = make_extra_loss("reverse_mix", rows, ones, ones, 0, "cpu")(_FakeModel(), None)
    assert float(mixed - plain) == pytest.approx(m.W_CAPTION * 1.0)


def test_other_tubes_gives_every_family_the_same_weight():
    rows = [{"family": f} for f in ("sit_down", "drink", "drink", "drink", "wave")]
    idx, weights = other_tubes(rows)
    assert idx.tolist() == [1, 2, 3, 4]
    assert np.allclose([weights[:3].sum(), weights[3]], [0.5, 0.5])


def test_false_direction_counts_only_claims_missing_from_the_reference():
    ref = "A person stands holding a phone."
    rows = [{"family": "object_use", "caption": ref}, {"family": "lie_down", "caption": "A person stands, then sits down."}, {"family": "sit_down", "caption": ref}]
    assert false_direction(rows, ["A person stands, then sits down."] * 3) == 50.0
