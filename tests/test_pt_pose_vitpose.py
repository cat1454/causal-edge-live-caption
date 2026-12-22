"""Unit tests for Apache-2.0 FrozenViTPoseEstimator & strictly causal pose kinematics."""

from __future__ import annotations

import torch

from online_lvc_pt.infra.pose_vitpose import (
    POSE_KIN_DIM,
    POSE_RAW_DIM,
    VITPOSE_PLUS_SMALL,
    camera_invariant_pose_features,
    decode_heatmaps_normalized,
    pose_aspect_box,
)


def test_vitpose_provenance_apache2() -> None:
    assert "apache-2.0" in VITPOSE_PLUS_SMALL.license.lower()
    assert len(VITPOSE_PLUS_SMALL.revision) == 40
    assert len(VITPOSE_PLUS_SMALL.weights_sha256) == 64


def test_pose_aspect_box_valid() -> None:
    x1, y1, x2, y2 = pose_aspect_box([100.0, 200.0, 140.0, 280.0], 1920, 1080)
    assert 0 <= x1 < x2 <= 1920
    assert 0 <= y1 < y2 <= 1080


def test_decode_heatmaps_peak() -> None:
    hm = torch.zeros((2, 17, 64, 48), dtype=torch.float32)
    hm[:, :, 32, 24] = 0.92
    out = decode_heatmaps_normalized(hm)
    assert out.shape == (2, 17, 3)
    assert torch.allclose(out[..., 2], torch.full((2, 17), 0.92), atol=1e-4)
    assert (out[..., 0] > 0.45).all() and (out[..., 0] < 0.55).all()
    assert (out[..., 1] > 0.45).all() and (out[..., 1] < 0.55).all()


def test_camera_invariant_pose_strictly_causal() -> None:
    g = torch.Generator().manual_seed(42)
    p1 = torch.rand((3, 8, POSE_RAW_DIM), generator=g)
    p2 = p1.clone()
    p2[:, 4:] = torch.rand((3, 4, POSE_RAW_DIM), generator=g)
    f1 = camera_invariant_pose_features(p1)
    f2 = camera_invariant_pose_features(p2)
    assert f1.shape == (3, 8, POSE_KIN_DIM)
    max_diff = float((f1[:, :4] - f2[:, :4]).abs().max().item())
    assert max_diff < 1e-6, f"Pose kinematics causality leak: {max_diff}"
