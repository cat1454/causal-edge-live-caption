"""CPU unit tests for Stage 2 R1 causal person-action head (`online_lvc_pt/r1_model.py` & `scripts/train_pt_r1_meva.py`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from online_lvc_pt.r1_model import (
    R1Config,
    R1PersonActionHead,
    apply_temperature,
    camera_invariant_trajectory,
    causal_ema_smooth_traj,
    causal_forward_fill_det,
    causal_frame_diff,
    compute_ece,
    fit_temperature_oof,
    risk_coverage_summary,
    select_abstention_threshold_oof,
)
from scripts.train_pt_r1_meva import reversed_pair_diagnostics, verify_model_causality
from scripts.train_pt_r1_part_a import verify_r1_strict_causality


def test_camera_invariant_trajectory_is_shift_invariant_and_causal():
    # Two identical motions at different camera positions (shifted by +0.3, +0.2) must yield identical rel_dx/dy/vel.
    t1 = torch.tensor([[[0.2, 0.3, 0.1, 0.2, 0.0, 0.0, 0.0, 0.0],
                        [0.25, 0.32, 0.1, 0.2, 0.05, 0.02, 0.0, 0.0],
                        [0.30, 0.35, 0.11, 0.22, 0.05, 0.03, 0.01, 0.02]]])
    t2 = t1.clone()
    t2[..., 0] += 0.3
    t2[..., 1] += 0.2
    f1 = camera_invariant_trajectory(t1)
    f2 = camera_invariant_trajectory(t2)
    assert f1.shape == (1, 3, 12)
    # First 11 features (displacement, log-scale, velocities, speed, aspect) are strictly shift-invariant.
    assert torch.allclose(f1[..., :11], f2[..., :11], atol=1e-6)

    # Strict causality: changing step 2 must not alter steps 0..1.
    t_mut = t1.clone()
    t_mut[:, 2] = torch.tensor([0.9, 0.9, 0.4, 0.5, 0.6, 0.5, 0.3, 0.3])
    f_mut = camera_invariant_trajectory(t_mut)
    assert torch.allclose(f1[:, :2], f_mut[:, :2], atol=1e-6)

    x = torch.randn(2, 5, 8)
    xm = x.clone()
    xm[:, 3:] = 99.0
    assert torch.allclose(causal_frame_diff(x)[:, :3], causal_frame_diff(xm)[:, :3])


@pytest.mark.parametrize(
    "cfg",
    [
        R1Config(num_classes=6, clip_dim=16, d_model=32, num_heads=4, num_layers=1, use_appearance=False, use_trajectory=True, use_temporal=True),
        R1Config(num_classes=6, clip_dim=16, d_model=32, num_heads=4, num_layers=1, use_appearance=True, use_trajectory=False, use_temporal=False),
        R1Config(num_classes=6, clip_dim=16, d_model=32, num_heads=4, num_layers=1, use_appearance=True, use_trajectory=True, use_temporal=True),
        R1Config(num_classes=6, clip_dim=16, d_model=32, num_heads=4, num_layers=1, use_appearance=True, use_trajectory=True, use_temporal=True, num_cameras_adv=4),
    ],
)
def test_r1_strict_causality_and_gradients(cfg: R1Config):
    model = R1PersonActionHead(cfg)
    diff = verify_model_causality(model, t_len=8)
    assert diff < 1e-5

    model.train()
    c = torch.randn(4, 8, cfg.clip_dim)
    t = torch.rand(4, 8, 8) * 0.3 + 0.1
    y = torch.randint(0, cfg.num_classes, (4,))
    out = model(c if cfg.use_appearance else None, t if cfg.use_trajectory else None, grl_lambda=0.4)
    loss = torch.nn.functional.cross_entropy(out["logits"], y)
    if "cam_logits" in out:
        loss = loss + 0.1 * torch.nn.functional.cross_entropy(out["cam_logits"], torch.zeros(4, dtype=torch.long))
    loss.backward()
    grad_norm = sum(float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0


def test_r1_optional_pose_stream_and_reversed_diagnostics():
    cfg = R1Config(num_classes=6, clip_dim=16, pose_dim=34, d_model=32, num_heads=4, num_layers=1)
    model = R1PersonActionHead(cfg).eval()
    out = model(torch.randn(2, 8, 16), torch.rand(2, 8, 8) * 0.3 + 0.1, torch.randn(2, 8, 34))
    assert out["logits"].shape == (2, 6)

    classes = sorted([
        "person_sits_down", "person_stands_up",
        "person_enters_scene_through_structure", "person_exits_scene_through_structure",
        "person_enters_vehicle", "person_exits_vehicle",
        "person_opens_vehicle_door", "person_closes_vehicle_door",
        "person_opens_facility_door", "person_closes_facility_door",
        "person_picks_up_object", "person_puts_down_object",
    ])
    c2i = {c: i for i, c in enumerate(classes)}
    y_true = np.array([c2i["person_sits_down"], c2i["person_stands_up"], c2i["person_sits_down"]])
    y_pred = np.array([c2i["person_sits_down"], c2i["person_sits_down"], c2i["person_stands_up"]])
    diag = reversed_pair_diagnostics(y_true, y_pred, classes)
    assert diag["n_events"] == 3
    assert diag["overall_acc"] == pytest.approx(1 / 3, abs=1e-4)
    assert diag["reversed_err_rate"] == pytest.approx(2 / 3, abs=1e-4)


def test_causal_forward_fill_and_ema_smoothing_are_strictly_causal():
    det_cls = np.arange(1 * 6 * 4, dtype=np.float32).reshape(1, 6, 4)
    full_cls = np.ones((1, 6, 4), dtype=np.float32) * -5.0
    det_traj = np.zeros((1, 6, 8), dtype=np.float32)
    det_traj[0, 2, :4] = [0.4, 0.5, 0.1, 0.2]
    det_traj[0, 4, :4] = [0.5, 0.55, 0.12, 0.22]
    matched = np.array([[False, False, True, False, True, False]])

    c1, t1 = causal_forward_fill_det(det_cls, full_cls, det_traj, matched)
    # Leading unmatched steps 0..1 must use full_cls and zero boxes (never peeking at step 2!).
    assert np.allclose(c1[0, :2], -5.0)
    assert np.allclose(t1[0, :2], 0.0)
    # First matched step 2 must have zero fake jump velocity.
    assert np.allclose(t1[0, 2, 4:8], 0.0)
    # Step 3 forward-fills from step 2 with zero velocity.
    assert np.allclose(c1[0, 3], det_cls[0, 2])
    assert np.allclose(t1[0, 3, :4], det_traj[0, 2, :4])
    assert np.allclose(t1[0, 3, 4:8], 0.0)

    # Mutating future step 4 must not alter steps 0..3.
    det_cls2, det_traj2 = det_cls.copy(), det_traj.copy()
    det_cls2[0, 4:] = 999.0
    det_traj2[0, 4:, :4] = 0.9
    c2, t2 = causal_forward_fill_det(det_cls2, full_cls, det_traj2, matched)
    assert np.allclose(c1[:, :4], c2[:, :4])
    assert np.allclose(t1[:, :4], t2[:, :4])

    # Causal EMA box smoothing must also be strictly causal.
    tr_t = torch.from_numpy(t1)
    tr_t2 = torch.from_numpy(t2)
    vm = torch.from_numpy(matched.astype(np.float32))
    sm1 = causal_ema_smooth_traj(tr_t, valid_mask=vm, alpha=0.65)
    sm2 = causal_ema_smooth_traj(tr_t2, valid_mask=vm, alpha=0.65)
    assert torch.allclose(sm1[:, :4], sm2[:, :4], atol=1e-6)


def test_late_gated_strict_causality_zero_det_fallback_and_calibration():
    cfg = R1Config(
        num_classes=6, clip_dim=16, d_model=32, traj_d_model=16, num_heads=4, num_layers=1,
        use_appearance=True, use_trajectory=True, use_temporal=True,
        fusion_mode="late_gated", use_valid_mask=True, ema_alpha=0.65,
    )
    model = R1PersonActionHead(cfg)
    assert verify_r1_strict_causality(model, t_len=8) < 1e-5

    # When valid_mask is all zeros (no detection), gate must be identically 0 -> logits == logits_app.
    model.eval()
    c = torch.randn(2, 8, 16)
    t = torch.zeros(2, 8, 8)
    vm_zero = torch.zeros(2, 8)
    with torch.no_grad():
        out = model(c, t, valid_mask=vm_zero)
    assert torch.allclose(out["gate"], torch.zeros_like(out["gate"]))
    assert torch.allclose(out["logits"], out["logits_app"], atol=1e-6)

    # Gradients flow through both branches + gate.
    model.train()
    vm_mix = torch.tensor([[0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0], [1.0] * 8])
    t_live = torch.rand(2, 8, 8) * 0.3 + 0.1
    out_tr = model(c, t_live, valid_mask=vm_mix)
    y = torch.tensor([1, 3])
    loss = (
        torch.nn.functional.cross_entropy(out_tr["logits"], y)
        + 0.5 * torch.nn.functional.cross_entropy(out_tr["logits_app"], y)
        + 0.3 * torch.nn.functional.cross_entropy(out_tr["logits_tr"], y)
    )
    loss.backward()
    assert float(model.gate_mlp[-1].weight.grad.norm().item()) > 0.0

    # OOF temperature scaling + abstention utilities.
    rng = np.random.default_rng(0)
    y_cal = rng.integers(0, 4, size=200)
    logits = rng.normal(0.0, 1.0, size=(200, 4)).astype(np.float32)
    logits[np.arange(200), y_cal] += 2.5
    logits *= 3.0  # artificially overconfident
    raw_ece = compute_ece(y_cal, apply_temperature(logits, 1.0))
    temp = fit_temperature_oof(logits, y_cal)
    assert temp > 1.2
    cal_probs = apply_temperature(logits, temp)
    assert compute_ece(y_cal, cal_probs) <= raw_ece + 0.02
    rc = risk_coverage_summary(y_cal, cal_probs)
    assert 0.0 <= rc["aurc"] <= 1.0
    sel = select_abstention_threshold_oof(cal_probs, y_cal, target_selective_acc=0.80, min_coverage=0.20)
    assert 0.15 <= sel["threshold"] <= 0.85
