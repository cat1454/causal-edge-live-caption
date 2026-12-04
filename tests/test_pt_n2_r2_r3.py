"""CPU unit tests for Stage 2 N2: R2 interaction head, R3 carry/clothing attributes, and D-FINE object detection."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from online_lvc_pt.r2_interaction import (
    OBJ_CTX_DIM,
    R2Config,
    R2ObjectInteractionHead,
    compute_person_object_context,
    map_meva_label_to_r2,
    pure_distance_interaction_rule,
    spatial_trajectory_rule_predict,
)
from online_lvc_pt.r3_attributes import (
    CLOTHING_COLORS,
    PRIVACY_BANNED_TERMS,
    R3CarryAttributeHead,
    R3CarryConfig,
    auroc_binary,
    average_precision_binary,
    extract_upper_clothing_color_from_crop,
    format_privacy_safe_clothing_phrase,
    meva_label_to_r3_carry_vector,
)
from scripts.fetch_meva_kf1_subset import LABELS
from scripts.train_pt_n2_r2_r3 import verify_r2_causality, verify_r3_causality


def test_all_meva_labels_map_cleanly_to_r2_and_r3():
    for lbl in LABELS:
        idx = map_meva_label_to_r2(lbl)
        assert 0 <= idx < 6
        v = meva_label_to_r3_carry_vector(lbl)
        assert v.shape == (4,)
        assert set(v.tolist()) <= {0.0, 1.0}


@pytest.mark.parametrize(
    "cfg",
    [
        R2Config(clip_dim=16, d_model=32, traj_d_model=16, num_heads=4, num_layers=1, use_appearance=True, use_trajectory=False, use_temporal=False),
        R2Config(clip_dim=16, d_model=32, traj_d_model=16, num_heads=4, num_layers=1, use_appearance=True, use_trajectory=True, use_temporal=True),
        R2Config(clip_dim=16, d_model=32, traj_d_model=16, obj_ctx_dim=OBJ_CTX_DIM, num_heads=4, num_layers=1, use_appearance=True, use_trajectory=True, use_temporal=True),
    ],
)
def test_r2_strict_causality_and_gradients(cfg: R2Config):
    model = R2ObjectInteractionHead(cfg)
    assert verify_r2_causality(model, t_len=8) < 1e-5

    model.train()
    c = torch.randn(3, 8, cfg.clip_dim)
    t = torch.rand(3, 8, 8) * 0.3 + 0.1
    vm = torch.ones(3, 8)
    o = torch.rand(3, 8, cfg.obj_ctx_dim) if cfg.obj_ctx_dim > 0 else None
    out = model(c, t if cfg.use_trajectory else None, valid_mask=vm, obj_ctx_seq=o)
    loss = torch.nn.functional.cross_entropy(out["logits"], torch.tensor([0, 1, 2]))
    loss.backward()
    assert sum(float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None) > 0.0


def test_r2_coco_context_and_distance_rule():
    person_box = [100.0, 100.0, 180.0, 300.0]
    obj_boxes = np.array([[110.0, 120.0, 140.0, 160.0], [500.0, 500.0, 700.0, 650.0]], dtype=np.float32)
    obj_scores = np.array([0.92, 0.85], dtype=np.float32)
    obj_groups = ["phone", "vehicle"]
    ctx = compute_person_object_context(person_box, obj_boxes, obj_scores, obj_groups)
    assert ctx.shape == (OBJ_CTX_DIM,)
    pred, conf = pure_distance_interaction_rule(ctx)
    assert pred == "phone"
    assert conf > 0.45

    tr = np.zeros((2, 8, 8), dtype=np.float32)
    tr[0, :, :4] = [0.03, 0.5, 0.05, 0.12]  # right at border -> facility_door
    p_rule = spatial_trajectory_rule_predict(tr)
    assert p_rule.shape == (2, 6)
    assert np.allclose(p_rule.sum(axis=1), 1.0)


@pytest.mark.parametrize("use_temporal", [False, True])
def test_r3_carry_strict_causality_and_metrics(use_temporal: bool):
    cfg = R3CarryConfig(clip_dim=16, d_model=32, num_heads=4, num_layers=1, use_temporal=use_temporal, use_clip_diff=use_temporal)
    model = R3CarryAttributeHead(cfg)
    assert verify_r3_causality(model, t_len=8) < 1e-5
    y = np.array([1, 1, 0, 0], dtype=np.float32)
    s = np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float32)
    assert average_precision_binary(y, s) == pytest.approx(1.0)
    assert auroc_binary(y, s) == pytest.approx(1.0)


def test_r3_clothing_color_and_strict_privacy_guard():
    # Pure blue torso crop
    blue_crop = np.zeros((64, 64, 3), dtype=np.uint8)
    blue_crop[:, :, 2] = 200
    blue_crop[:, :, 0] = 20
    blue_crop[:, :, 1] = 30
    color, conf = extract_upper_clothing_color_from_crop(blue_crop)
    assert color == "blue"
    assert conf > 0.9

    # Dark torso crop
    dark_crop = np.full((64, 64, 3), 30, dtype=np.uint8)
    color_d, conf_d = extract_upper_clothing_color_from_crop(dark_crop)
    assert color_d == "dark"
    assert conf_d > 0.9

    # Verify zero banned demographic terms across all color/carry combinations.
    banned = set(PRIVACY_BANNED_TERMS)
    for c in (*CLOTHING_COLORS, "unknown"):
        phrase = format_privacy_safe_clothing_phrase(c, ["carrying an object", "holding a phone"])
        words = set(phrase.lower().replace("/", " ").replace(",", " ").split())
        assert not (words & banned), f"Privacy leak in {phrase!r}"
