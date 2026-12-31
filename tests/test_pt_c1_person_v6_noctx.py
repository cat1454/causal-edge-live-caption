"""Unit tests for hypothesis `v6-noctx` (`CausalPersonPrefixLM(use_ctx=False)` & training helpers)."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from online_lvc_pt.c1_person_qwen25 import CausalPersonPrefixLM
from scripts.train_pt_c1_person_v5 import load_packed_cache, train_one_backbone
from scripts.train_pt_c1_person_v6_noctx import (
    adapter_param_count,
    build_comparison_report,
    format_report_markdown,
    selection_score,
)


def _tiny_gpt2() -> GPT2LMHeadModel:
    cfg = GPT2Config(vocab_size=256, n_embd=64, n_layer=1, n_head=4)
    return GPT2LMHeadModel(cfg)


def _build_model(*, use_ctx: bool = True) -> CausalPersonPrefixLM:
    return CausalPersonPrefixLM(
        _tiny_gpt2(),
        d_vis=64,
        n_heads=4,
        enc_layers=2,
        pose_dim=93,
        use_ctx=use_ctx,
    )


def _sample_inputs(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    tight = torch.randn(2, 8, 1024, generator=g)
    ctx = torch.randn(2, 8, 1024, generator=g)
    traj = torch.rand(2, 8, 8, generator=g)
    coco = torch.zeros(2, 15)
    pose = torch.randn(2, 8, 93, generator=g)
    return tight, ctx, traj, coco, pose


def test_vis_norm_shape_with_and_without_ctx() -> None:
    m_default = _build_model()
    m_noctx = _build_model(use_ctx=False)
    assert m_default.use_ctx is True
    assert m_noctx.use_ctx is False
    assert m_default.vis_norm.normalized_shape == (3 * 1024 + 12 + 93,)
    assert m_noctx.vis_norm.normalized_shape == (2 * 1024 + 12 + 93,)


def test_noctx_ignores_ctx_cls_completely() -> None:
    model = _build_model(use_ctx=False)
    model.eval()
    tight, ctx_a, traj, coco, pose = _sample_inputs(seed=7)
    ctx_b = torch.randn_like(ctx_a) * 100.0 + 42.0

    with torch.no_grad():
        pref_a, clar_a = model.encode_prefix(tight, ctx_a, traj, coco, pose)
        pref_b, clar_b = model.encode_prefix(tight, ctx_b, traj, coco, pose)

    assert float((pref_a - pref_b).abs().max().item()) == 0.0
    assert float((clar_a - clar_b).abs().max().item()) == 0.0


def test_noctx_strict_causality() -> None:
    model = _build_model(use_ctx=False)
    model.eval()
    t1, c1, tr1, co1, p1 = _sample_inputs(seed=11)
    t2, tr2, p2 = t1.clone(), tr1.clone(), p1.clone()
    t2[:, 4:] = torch.randn_like(t2[:, 4:]) * 5.0
    tr2[:, 4:] = torch.rand_like(tr2[:, 4:])
    p2[:, 4:] = torch.randn_like(p2[:, 4:]) * 5.0

    with torch.no_grad():
        pref1, _ = model.encode_prefix(t1, c1, tr1, co1, p1)
        pref2, _ = model.encode_prefix(t2, c1, tr2, co1, p2)

    diff = float((pref1[:, :4] - pref2[:, :4]).abs().max().item())
    assert diff < 1e-5, f"Causality violation with use_ctx=False: {diff}"


def test_noctx_optimizer_step_updates_adapter_weights() -> None:
    model = _build_model(use_ctx=False)
    model.train()
    adapter_named = [(n, p) for n, p in model.named_parameters() if not n.startswith("lm.") and p.requires_grad]
    init_w = {n: p.detach().clone() for n, p in adapter_named}

    opt = torch.optim.AdamW([p for _, p in adapter_named], lr=1e-3)
    tight, ctx, traj, coco, pose = _sample_inputs(seed=19)
    pref, clar = model.encode_prefix(tight, ctx, traj, coco, pose)
    ids = torch.randint(1, 200, (2, 10))
    msk = torch.ones((2, 10), dtype=torch.long)
    loss = model.sequence_nll(pref, ids, msk).mean() + torch.nn.functional.cross_entropy(clar, torch.tensor([0, 2]))

    opt.zero_grad()
    loss.backward()
    opt.step()

    dw = sum(float((p.detach() - init_w[n]).norm().item()) for n, p in adapter_named)
    assert dw > 0.0


def test_train_one_backbone_signature_defaults() -> None:
    sig = inspect.signature(train_one_backbone)
    assert "model_kwargs" in sig.parameters
    assert "ckpt_stem" in sig.parameters
    assert sig.parameters["model_kwargs"].default is None
    assert sig.parameters["ckpt_stem"].default == "c1_person_v5"


def test_load_packed_cache_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_packed_cache(tmp_path)


def test_v6_noctx_report_and_param_counts() -> None:
    p_v5 = adapter_param_count(use_ctx=True)
    p_v6 = adapter_param_count(use_ctx=False)
    assert p_v5 - p_v6 == 1024 * (2 + 384)

    m_v5 = {
        "rouge_l": 47.0,
        "grounding_gap_rl": 16.0,
        "unique_ratio": 0.75,
        "clarity_acc": 95.0,
        "defect_pct": 1.0,
        "red_mention_pct": 3.0,
        "small_obj_pct": 17.0,
        "ms_per_person": 20.0,
    }
    m_v6 = {**m_v5, "rouge_l": 48.0, "grounding_gap_rl": 17.0, "defect_pct": 0.5}
    v5_by_seed = {42: {"seed": 42, "best_epoch": 12, "causality_diff": 0.0, "weight_delta": 270.0, "val_metrics": m_v5}}
    v6_runs = [
        {
            "backbone_tag": "distilgpt2",
            "seed": 42,
            "best_epoch": 10,
            "causality_diff": 0.0,
            "weight_delta": 250.0,
            "val_metrics": m_v6,
            "ckpt_path": "c1_person_v6noctx_distilgpt2_s42.pt",
        }
    ]
    report = build_comparison_report(v6_runs, v5_by_seed, elapsed_min=0.5)
    assert report["locked_test_touched"] is False
    delta = report["per_seed"][0]["delta_v6_minus_v5"]
    assert delta["rouge_l"] == pytest.approx(1.0)
    assert delta["grounding_gap_rl"] == pytest.approx(1.0)
    assert delta["defect_pct"] == pytest.approx(-0.5)
    assert delta["selection_score"] == pytest.approx(selection_score(m_v6) - selection_score(m_v5))
    md = format_report_markdown(report)
    assert "v6-noctx" in md
    assert "Locked-Test" in md
