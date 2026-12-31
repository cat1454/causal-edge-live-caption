"""Scene branch of the per-person captioner: neutral start, causality, missing scene, dropout; and the tube lookup of H2."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from online_lvc_pt.c1_person_qwen25 import CausalPersonPrefixLM
from online_lvc_pt.scene_sources import match_rows, scene_at
from scripts.build_pt_c1_h2_scene_data import swap_index
from scripts.compare_pt_c1_h2_scene import decide_h2
from scripts.train_pt_c1_person_h2_scene import joined, scene_causality


class _Lm(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=32)


def build(use_scene: bool) -> CausalPersonPrefixLM:
    torch.manual_seed(0)
    return CausalPersonPrefixLM(_Lm(), clip_dim=16, d_vis=24, n_heads=2, enc_layers=1, use_scene=use_scene).eval()


def inputs(width: int = 32) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(1)
    return [torch.randn(3, 8, 16, generator=g), torch.randn(3, 8, width, generator=g), torch.rand(3, 8, 8, generator=g), torch.zeros(3, 15), torch.randn(3, 8, 93, generator=g)]


def opened() -> CausalPersonPrefixLM:
    model = build(use_scene=True)
    nn.init.constant_(model.scene_gate, 1.0)
    return model


def test_starts_identical_to_the_model_without_scene():
    x = inputs()
    plain = [x[0], x[1][..., :16], *x[2:]]
    assert torch.equal(build(use_scene=True).encode_prefix(*x)[0], build(use_scene=False).encode_prefix(*plain)[0])


def test_open_gate_uses_the_scene_and_zero_scene_means_none():
    model, x = opened(), inputs()
    none = [x[0], torch.cat([x[1][..., :16], torch.zeros(3, 8, 16)], dim=-1), *x[2:]]
    plain = [x[0], x[1][..., :16], *x[2:]]
    assert not torch.allclose(model.encode_prefix(*x)[0], model.encode_prefix(*none)[0])
    assert torch.equal(model.encode_prefix(*none)[0], model.encode_prefix(*plain)[0])


def test_future_scene_frames_change_nothing_before_them():
    model, x = opened(), inputs()
    later = [v.clone() for v in x]
    later[1][:, 4:, 16:] = 9.0
    gone = [v.clone() for v in x]
    gone[1][:, 4:, 16:] = 0.0
    base = model.encode_prefix(*x)[0][:, :4]
    for other in (later, gone):
        assert (model.encode_prefix(*other)[0][:, :4] - base).abs().max() < 1e-5


def test_scene_dropout_hides_whole_tubes_only_in_training():
    model = opened()
    model.scene_dropout = 1.0
    scene = torch.randn(3, 8, 16)
    assert model.scene_term(scene).abs().sum() > 0
    assert model.train().scene_term(scene).abs().sum() == 0


def test_match_rows_breaks_ties_by_feature_and_refuses_unknown_rows():
    traj = np.stack([np.full((8, 8), v, dtype=np.float32) for v in (1, 2, 2)])
    tight = np.stack([np.full((8, 4), v, dtype=np.float32) for v in (0, 5, 7)])
    assert match_rows(traj[[2, 0]], tight[[2, 0]], traj, tight) == [2, 0]
    with pytest.raises(LookupError):
        match_rows(traj[:1] + 9, tight[:1], traj, tight)


def test_scene_at_needs_every_frame():
    known = {1: np.ones(4), 2: np.zeros(4)}
    assert scene_at([1, 2, 2], known).shape == (3, 4)
    assert scene_at([1, 3], known) is None


def test_swap_takes_another_recording_of_the_same_pool():
    groups, pools = ["a", "a", "b", "c", "d"], ["x", "x", "x", "y", "y"]
    swap = swap_index(groups, pools)
    assert all(groups[i] != groups[j] and pools[i] == pools[j] for i, j in enumerate(swap))
    with pytest.raises(ValueError, match="no other recording"):
        swap_index(["a", "a"], ["x", "x"])


def test_joined_refuses_rows_that_do_not_match():
    assert joined(np.zeros((2, 8, 4), np.float16), np.ones((2, 8, 4))).shape == (2, 8, 8)
    with pytest.raises(ValueError, match="crops"):
        joined(np.zeros((2, 8, 4)), np.ones((3, 8, 4)))


def test_scene_causality_of_the_real_width_model():
    torch.manual_seed(0)
    model = CausalPersonPrefixLM(_Lm(), d_vis=24, n_heads=2, enc_layers=1, use_scene=True).eval()
    nn.init.constant_(model.scene_gate, 1.0)
    assert scene_causality(model, "cpu") < 1e-5


GOOD = {"action_delta_per_seed": [1.0, 2.0, 3.0], "action_delta_ci95": [0.5, 3.0], "own_minus_swapped_ci95": [0.1, 2.0], "meteor_delta": -0.3,
        "halluc_delta": 1.0, "false_fall_delta": 2.0, "net_delta": -5.0, "scene_causality": 0.0, "model_causality": 0.0}


@pytest.mark.parametrize(("change", "failed"), [
    ({}, None),
    ({"action_delta_per_seed": [1.0, -0.1, 3.0]}, "actions_up_on_every_seed"),
    ({"own_minus_swapped_ci95": [-0.1, 2.0]}, "scene_is_used"),
    ({"false_fall_delta": 2.1}, "false_fall_kept"),
    ({"scene_causality": 1e-4}, "causal"),
])
def test_each_gate_can_reject(change, failed):
    assert [k for k, ok in decide_h2({**GOOD, **change}).items() if not ok] == ([failed] if failed else [])
