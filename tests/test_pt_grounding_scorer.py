"""Unit tests for `online_lvc_pt/grounding_scorer.py` and the v6 grounding-rerank scripts (CPU only, no downloads)."""

from __future__ import annotations

import math
import re

import numpy as np
import pytest
import torch

from online_lvc_pt.grounding_scorer import (
    COLOR_WORDS,
    SMALL_OBJS,
    GroundingScorer,
    crossfit_pick,
    fold_of,
    make_hallucination_negative,
    postprocess_caption,
)
from scripts.eval_pt_c1_person_rerank import main as rerank_main
from scripts.eval_pt_c1_person_rerank import validate_split
from scripts.train_pt_grounding_scorer import grounding_loss

_TARGET_WORDS = set(SMALL_OBJS) | set(COLOR_WORDS)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


@pytest.mark.parametrize(
    "caption",
    [
        "A person holds a cup near a table.",
        "A person holds two cups and talks.",
        "A person wears a red shirt near a wall.",
        "A person wears a jacket and looks down.",
        "A person wears a t-shirt in a bright room.",
        "A person stands quietly near a doorway.",
        "A person walks across the hallway",
    ],
)
def test_make_hallucination_negative_differs_and_adds_unseen_word(caption: str) -> None:
    in_words = _words(caption)
    for seed in range(10):
        rng = np.random.default_rng(seed)
        neg = make_hallucination_negative(caption, rng)
        assert neg != caption
        assert neg.endswith(".")
        added = (_words(neg) - in_words) & _TARGET_WORDS
        assert added, f"Expected a new SMALL_OBJS/COLOR_WORDS word in {neg!r} (from {caption!r})"


def test_make_hallucination_negative_does_not_split_t_shirt() -> None:
    rng = np.random.default_rng(0)
    neg = make_hallucination_negative("A person wears a t-shirt.", rng)
    assert "t-shirt" in neg
    assert any(f"{c} t-shirt" in neg for c in COLOR_WORDS)


def test_grounding_scorer_unit_norm_shapes_and_scale_clamp() -> None:
    torch.manual_seed(0)
    scorer = GroundingScorer(clip_dim=1024, pose_dim=93, coco_dim=15, text_dim=768, d=256, dropout=0.2)
    scorer.eval()
    bsz, steps = 4, 8
    tight = torch.randn(bsz, steps, 1024)
    pose = torch.randn(bsz, steps, 93)
    coco = torch.randint(0, 2, (bsz, 15)).float()
    txt = torch.randn(bsz, 768)

    v = scorer.embed_visual(tight, pose, coco)
    t = scorer.embed_text(txt)
    assert v.shape == (bsz, 256)
    assert t.shape == (bsz, 256)
    assert torch.allclose(v.norm(dim=-1), torch.ones(bsz), atol=1e-5)
    assert torch.allclose(t.norm(dim=-1), torch.ones(bsz), atol=1e-5)

    logits = scorer.logits(v, t)
    assert logits.shape == (bsz, bsz)

    with torch.no_grad():
        scorer.logit_scale.fill_(10.0)
    assert float(scorer.scale().item()) == pytest.approx(100.0, rel=1e-5)
    assert math.log(float(scorer.scale().item())) <= math.log(100.0) + 1e-5


def test_grounding_scorer_optimizer_step_updates_weights() -> None:
    torch.manual_seed(1)
    scorer = GroundingScorer()
    before = {k: v.detach().clone() for k, v in scorer.named_parameters()}
    opt = torch.optim.AdamW(scorer.parameters(), lr=1e-2)

    tight = torch.randn(8, 8, 1024)
    pose = torch.randn(8, 8, 93)
    coco = torch.rand(8, 15)
    t_pos = torch.randn(8, 768)
    t_neg = torch.randn(8, 768)

    v = scorer.embed_visual(tight, pose, coco)
    loss = grounding_loss(scorer, v, scorer.embed_text(t_pos), scorer.embed_text(t_neg))
    opt.zero_grad()
    loss.backward()
    opt.step()

    sq_delta = sum(float(((p.detach() - before[k]) ** 2).sum().item()) for k, p in scorer.named_parameters())
    assert sq_delta**0.5 > 0.0


def test_grounding_scorer_window_causality() -> None:
    torch.manual_seed(2)
    scorer = GroundingScorer()
    scorer.eval()
    tight_full = torch.randn(3, 12, 1024)
    pose_full = torch.randn(3, 12, 93)
    coco = torch.rand(3, 15)

    tight_perturbed = tight_full.clone()
    pose_perturbed = pose_full.clone()
    tight_perturbed[:, 8:] += 50.0
    pose_perturbed[:, 8:] -= 50.0

    with torch.no_grad():
        v1 = scorer.embed_visual(tight_full[:, :8], pose_full[:, :8], coco)
        v2 = scorer.embed_visual(tight_perturbed[:, :8], pose_perturbed[:, :8], coco)
    assert float((v1 - v2).abs().max().item()) < 1e-6


def test_fold_of_deterministic_and_balanced() -> None:
    ids = [f"tube_{i:04d}" for i in range(1000)]
    folds_first = [fold_of(tid) for tid in ids]
    folds_second = [fold_of(tid) for tid in ids]
    assert folds_first == folds_second
    assert set(folds_first) == {0, 1}
    n_zero = sum(1 for f in folds_first if f == 0)
    assert 420 <= n_zero <= 580


def test_crossfit_pick_uses_opposite_fold() -> None:
    per_fold = {
        0: {0.0: 10.0, 0.5: 15.0, 1.0: 12.0},
        1: {0.0: 14.0, 0.5: 11.0, 1.0: 18.0},
    }
    picked = crossfit_pick(per_fold)
    assert picked[0] == 1.0  # best on fold 1
    assert picked[1] == 0.5  # best on fold 0


def test_postprocess_caption_collapses_spaces_and_cuts_at_first_period() -> None:
    raw = "  A   person sits   at a desk.  Second sentence here.  "
    assert postprocess_caption(raw) == "A person sits at a desk."
    assert postprocess_caption("  No period   here ") == "No period here"


def test_rerank_script_refuses_locked_test_split() -> None:
    assert validate_split("va") == "va"
    with pytest.raises(ValueError, match="va"):
        validate_split("te")
    with pytest.raises(ValueError, match="va"):
        rerank_main(["--split", "te"])
