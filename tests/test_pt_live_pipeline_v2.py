"""Unit and causality tests for Live v2 (`SAHI 2x2 + ViTPose + R1 v2 + C1-Person v3`)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from online_lvc_pt.c1_person_gpt2 import C1PersonGPT2Config, CausalVisualPrefixAdapter
from online_lvc_pt.infra.detector_dfine import FrozenDFinePersonDetector
from online_lvc_pt.infra.pose_vitpose import (
    POSE_RAW_DIM,
    camera_invariant_pose_features,
)
from online_lvc_pt.live_pipeline import (
    DEFAULT_C1_PERSON_CKPT,
    DEFAULT_R1_V2_CKPT,
    LivePerPersonPipeline,
    LiveStreamState,
    _left_pad_boxes,
    _left_pad_window,
    _TrackHistory,
    nearby_coco_objects,
    sanitize_privacy_caption,
    steady_objects,
)
from online_lvc_pt.r1_model import R1Config, R1PersonActionHead

ROOT = Path(__file__).resolve().parents[1]


class _MockDFineBackbone(nn.Module):
    """Deterministic mock D-FINE returning known person + COCO object detections per view."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.last_batch_shape: tuple[int, ...] = ()

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        self.last_batch_shape = tuple(pixel_values.shape)
        bsz = pixel_values.shape[0]
        logits = torch.full((bsz, 4, 80), -10.0, device=pixel_values.device)
        boxes = torch.zeros((bsz, 4, 4), device=pixel_values.device)
        # View 0 (full frame): 1 person at center + 1 cup (class 41) + 1 cell_phone (class 67)
        logits[0, 0, 0] = 3.0
        boxes[0, 0] = torch.tensor([0.50, 0.50, 0.20, 0.40], device=pixel_values.device)
        logits[0, 1, 41] = 2.5
        boxes[0, 1] = torch.tensor([0.55, 0.55, 0.06, 0.08], device=pixel_values.device)
        logits[0, 2, 67] = 2.0
        boxes[0, 2] = torch.tensor([0.48, 0.48, 0.04, 0.05], device=pixel_values.device)
        # Tile view 4 (bottom-right) detects an extra small person missed in full view
        if bsz >= 5:
            logits[4, 0, 0] = 2.2
            boxes[4, 0] = torch.tensor([0.80, 0.80, 0.10, 0.20], device=pixel_values.device)
        return SimpleNamespace(logits=logits, pred_boxes=boxes)


def test_sahi_2x2_persons_and_objects_single_pass_schema():
    mock_backbone = _MockDFineBackbone()
    det = FrozenDFinePersonDetector(mock_backbone)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    out_std = det.detect_persons_and_objects(frame[None], person_threshold=0.25, object_threshold=0.30)[0]
    out_sahi = det.detect_persons_and_objects_sahi_2x2(frame, person_threshold=0.25, object_threshold=0.30)

    assert mock_backbone.last_batch_shape == (5, 3, 640, 640)
    assert set(out_sahi.keys()) == set(out_std.keys())
    # Standard view sees 1 person; SAHI 2x2 sees 2 (full-frame person + tile-4 small person)
    assert len(out_std["person_boxes"]) == 1
    assert len(out_sahi["person_boxes"]) == 2
    # View-0 COCO surveillance objects must match identically
    assert out_sahi["object_labels"] == out_std["object_labels"] == ["cup", "cell_phone"]
    assert out_sahi["object_groups"] == ["handheld_object", "phone"]

    # Nearby COCO helper finds both objects near center person box
    p0 = out_sahi["person_boxes"][0].tolist()
    near = nearby_coco_objects(p0, out_sahi)
    assert "cup" in near and "cell_phone" in near


def test_privacy_sanitizer_and_causal_left_padding():
    clean, leaks = sanitize_privacy_caption("A young man is holding a white cup near a black box.")
    assert leaks == ["black", "man", "white", "young"]
    assert clean == "A person is holding a light cup near a dark box."

    ok_cap = "A person in a dark top is standing near the counter."
    clean2, leaks2 = sanitize_privacy_caption(ok_cap)
    assert leaks2 == [] and clean2 == ok_cap

    seq = [np.full((4,), float(i), dtype=np.float32) for i in range(3)]
    padded = _left_pad_window(seq, 8)
    assert padded.shape == (8, 4)
    assert np.allclose(padded[:6], 0.0) and np.allclose(padded[6], 1.0) and np.allclose(padded[7], 2.0)

    b_pad = _left_pad_boxes([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], 8)
    assert len(b_pad) == 8 and b_pad[0] == [1.0, 2.0, 3.0, 4.0] and b_pad[-1] == [5.0, 6.0, 7.0, 8.0]


@pytest.mark.skipif(not (ROOT / DEFAULT_R1_V2_CKPT).is_file(), reason="R1 v2 checkpoint not present")
def test_locked_r1_v2_checkpoint_causality_and_batched_parity():
    raw = torch.load(ROOT / DEFAULT_R1_V2_CKPT, map_location="cpu", weights_only=False)
    cfg = R1Config(**raw["config"])
    assert cfg.pose_dim == 93 and cfg.d_model == 384
    m = R1PersonActionHead(cfg).eval()
    m.load_state_dict(raw["folds"][0]["state_dict"])

    torch.manual_seed(7)
    clip = torch.randn(1, 8, 1024)
    traj = torch.rand(1, 8, 8) * 0.2 + 0.1
    pose_raw = torch.rand(1, 8, POSE_RAW_DIM) * 0.8 + 0.1
    pose_kin = camera_invariant_pose_features(pose_raw)

    # Strict causality: perturbing steps 4..7 must leave logits at steps 0..3 bit-identical
    clip2, traj2, pose_raw2 = clip.clone(), traj.clone(), pose_raw.clone()
    clip2[:, 4:] = torch.randn_like(clip2[:, 4:]) * 5.0
    traj2[:, 4:] = torch.rand_like(traj2[:, 4:])
    pose_raw2[:, 4:] = torch.rand_like(pose_raw2[:, 4:])
    pose_kin2 = camera_invariant_pose_features(pose_raw2)

    with torch.no_grad():
        lg1 = m.forward_sequence(clip, traj, pose_kin)["logits"]
        lg2 = m.forward_sequence(clip2, traj2, pose_kin2)["logits"]
    max_diff = float((lg1[:, :4] - lg2[:, :4]).abs().max().item())
    assert max_diff < 1e-5, f"R1 v2 causality violation: {max_diff}"

    # Zero-right-padded batched parity vs exact short prefix (length=3)
    c_pad = torch.zeros(1, 8, 1024)
    t_pad = torch.zeros(1, 8, 8)
    p_pad = torch.zeros(1, 8, POSE_RAW_DIM)
    c_pad[:, :3] = clip[:, :3]
    t_pad[:, :3] = traj[:, :3]
    p_pad[:, :3] = pose_raw[:, :3]
    with torch.no_grad():
        lg_short = m.forward_sequence(clip[:, :3], traj[:, :3], camera_invariant_pose_features(pose_raw[:, :3]))["logits"]
        lg_pad = m.forward_sequence(c_pad, t_pad, camera_invariant_pose_features(p_pad))["logits"]
    assert float((lg_short[:, 2] - lg_pad[:, 2]).abs().max().item()) < 1e-5


@pytest.mark.skipif(not (ROOT / DEFAULT_C1_PERSON_CKPT).is_file(), reason="C1-Person default checkpoint not present")
def test_locked_c1_person_v3_adapter_strict_causality():
    ck = torch.load(ROOT / DEFAULT_C1_PERSON_CKPT, map_location="cpu", weights_only=False)
    torch.manual_seed(11)
    tight = torch.randn(1, 8, 1024)
    ctx = torch.randn(1, 8, 1024)
    traj = torch.rand(1, 8, 8) * 0.2 + 0.1
    pose = torch.rand(1, 8, POSE_RAW_DIM) * 0.8 + 0.1
    tight2, ctx2, traj2, pose2 = tight.clone(), ctx.clone(), traj.clone(), pose.clone()
    tight2[:, 5:] = torch.randn_like(tight2[:, 5:]) * 4.0
    ctx2[:, 5:] = torch.randn_like(ctx2[:, 5:]) * 4.0
    traj2[:, 5:] = torch.rand_like(traj2[:, 5:])
    pose2[:, 5:] = torch.rand_like(pose2[:, 5:])

    if ck.get("arch") in ("A_gru", "B_transformer"):
        from online_lvc_pt.c1_arch_loader import load_c1_person_checkpoint

        loaded = load_c1_person_checkpoint(ROOT / DEFAULT_C1_PERSON_CKPT)
        coco = torch.zeros(1, loaded.coco_dim)
        with torch.no_grad():
            p1, _ = loaded.model.encode_prefix(tight, ctx, traj, coco, camera_invariant_pose_features(pose))
            p2, _ = loaded.model.encode_prefix(tight2, ctx2, traj2, coco, camera_invariant_pose_features(pose2))
    elif "backbone_tag" in ck and "norm_stats" in ck:
        from online_lvc_pt.c1_person_qwen25 import CausalPersonPrefixLM
        from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone

        lm, _, _ = load_distilgpt2_backbone(device="cpu", verify=False, unfreeze_top_blocks=2)
        m = CausalPersonPrefixLM(lm, d_vis=384, n_heads=6, enc_layers=2, pose_dim=93).eval()
        sd = m.state_dict()
        for k, v in ck["state_dict_trainable"].items():
            sd[k] = v
        m.load_state_dict(sd)
        coco = torch.zeros(1, 15)
        coco[0, 3] = 1.0
        p_kin1 = camera_invariant_pose_features(pose)
        p_kin2 = camera_invariant_pose_features(pose2)
        with torch.no_grad():
            p1, _ = m.encode_prefix(tight, ctx, traj, coco, p_kin1)
            p2, _ = m.encode_prefix(tight2, ctx2, traj2, coco, p_kin2)
    else:
        cfg = C1PersonGPT2Config(**ck["config"])
        assert cfg.pose_dim == 93 and ck.get("leak_free_verified") is True
        adapter = CausalVisualPrefixAdapter(cfg).eval()
        prefix_sd = {k[len("adapter.") :]: v for k, v in ck["state_dict_trainable"].items() if k.startswith("adapter.")}
        adapter.load_state_dict(prefix_sd)
        coco = torch.zeros(1, cfg.coco_dim)
        coco[0, 3] = 1.0
        with torch.no_grad():
            p1, _ = adapter(tight, ctx, traj, coco, pose_seq=pose)
            p2, _ = adapter(tight2, ctx2, traj2, coco, pose_seq=pose2)
    # Visual prefix tokens 0..4 must have zero dependence on frames 5..7
    max_diff = float((p1[:, :5] - p2[:, :5]).abs().max().item())
    assert max_diff < 1e-5, f"C1-Person default adapter causality violation: {max_diff}"


def test_direction_a_zero_agpl_static_audit():
    for rel in (
        "online_lvc_pt/live_pipeline.py",
        "online_lvc_pt/infra/detector_dfine.py",
        "online_lvc_pt/infra/pose_vitpose.py",
    ):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        for forbidden in ("ultralytics", "boxmot", "from ultralytics", "import YOLO"):
            assert forbidden not in txt, f"AGPL token {forbidden!r} found in {rel}"


def test_scene_summary_only_uses_what_the_stream_saw_before_the_window_end():
    state = LiveStreamState(place="café")
    state.object_seen = {"chair": [(2.0, 1), (9.0, 3), (40.0, 6)], "bench": [(20.0, 1)]}
    hist = _TrackHistory(track_id=1, timestamps=[float(t) for t in range(31)])
    hist.c1_history = [{"t_sec": 1.0, "caption": "A person sits at a table."}, {"t_sec": 9.0, "caption": "A person sits at a table."},
                       {"t_sec": 25.0, "caption": "A person falls to the ground."}]
    state.histories[1] = hist
    out = LivePerPersonPipeline.scene_summary(state, 0.0, 15.0)
    assert out["text"] == "In the café, one person was in view, with chairs around. One person sat at a table the whole time."
    assert out["objects"] == {"chair": 3}


def test_passing_vehicles_are_not_part_of_the_scene():
    static = LiveStreamState().static_objects
    for step in range(40):
        seen = [([100.0, 100.0, 200.0, 200.0], "chair", 0.7)] + ([([300.0, 10.0, 360.0, 60.0], "motorcycle", 0.8)] if step < 6 else [])
        static.update([b for b, _, _ in seen], [x for _, x, _ in seen], [c for _, _, c in seen])
    assert dict(steady_objects(static)) == {"chair": 1}
