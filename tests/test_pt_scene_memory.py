"""Unit & strict causality tests for Approach #4 OnlineSceneZoneMemory."""

from __future__ import annotations

import numpy as np
import torch

from online_lvc_pt.r1_model import R1Config, R1PersonActionHead
from online_lvc_pt.scene_memory import (
    SCENE_FEAT_DIM,
    SMOOTH_4D_DIM,
    CameraMotionGuard,
    CausalSceneZoneHeatmap,
    OnlineSceneZoneMemory,
    PerspectiveScaleField,
    SceneMemoryConfig,
    StaticObjectMap,
    build_causal_meva_scene_features,
    build_causal_smooth_4d_features,
)


def test_camera_motion_guard_resets_only_on_persistent_shift() -> None:
    guard = CameraMotionGuard(mad_thresh=0.20, confirm_frames=3)
    rng = np.random.default_rng(7)
    base = np.full((180, 320, 3), 80, dtype=np.uint8)
    assert not guard.update(base)
    # Single-frame flash should NOT trigger reset
    flash = np.full((180, 320, 3), 220, dtype=np.uint8)
    assert not guard.update(flash)
    assert not guard.update(base)
    assert guard.resets == 0

    # Persistent camera cut (3 consecutive frames) MUST trigger reset
    new_scene = rng.integers(180, 255, size=(180, 320, 3), dtype=np.uint8)
    assert not guard.update(new_scene)
    assert not guard.update(new_scene)
    assert guard.update(new_scene)
    assert guard.resets == 1


def test_perspective_scale_field_adapts_tiles_and_falls_back_cold() -> None:
    cfg = SceneMemoryConfig(persp_min_samples=10, persp_min_y_span=0.15, sahi_small_px_thresh=76.0, sahi_full_refresh_every=0)
    pf = PerspectiveScaleField(cfg)
    # Cold start -> must run all 4 tiles
    assert pf.select_sahi_tiles(1920, 1080, step_idx=1) == [0, 1, 2, 3]

    # Feed realistic perspective boxes: far (y_bot=0.25 -> h=45px), near (y_bot=0.90 -> h=260px)
    for k in range(12):
        y_bot = 0.25 + (k / 11.0) * 0.65
        h_px = 45.0 + ((y_bot - 0.25) / 0.65) * 215.0
        y2 = y_bot * 1080.0
        y1 = max(0.0, y2 - h_px)
        w_px = h_px * 0.45
        pf.update_from_boxes([[500.0, y1, 500.0 + w_px, y2]], [0.85], 1920, 1080)

    assert pf.is_calibrated
    # Top tiles (far, small) should stay active; bottom tiles (near, tall >76px) should be skipped
    tiles = pf.select_sahi_tiles(1920, 1080, step_idx=13)
    assert 0 in tiles and 1 in tiles
    assert 2 not in tiles and 3 not in tiles


def test_static_fp_suppressor_preserves_seated_high_conf_person() -> None:
    cfg = SceneMemoryConfig(fp_confirm_hits=5, static_obj_min_hits=2)
    mem = OnlineSceneZoneMemory(cfg)
    frame = np.full((360, 640, 3), 120, dtype=np.uint8)

    chair_box = np.array([[100.0, 100.0, 180.0, 220.0]], dtype=np.float32)
    # Two detections: (0) real seated person high conf 0.72 overlapping chair; (1) chronic ghost low conf 0.27 overlapping chair
    for _ in range(8):
        mem.pre_detect(frame)
        det = {
            "person_boxes": np.array(
                [[102.0, 102.0, 178.0, 218.0], [100.0, 100.0, 180.0, 220.0]],
                dtype=np.float32,
            ),
            "person_scores": np.array([0.72, 0.27], dtype=np.float32),
            "object_boxes": chair_box,
            "object_labels": ["chair"],
            "object_scores": np.array([0.80], dtype=np.float32),
        }
        out, _ = mem.post_detect(frame, det)
    # High-confidence seated person MUST ALWAYS survive (and protects its cell)
    assert len(out["person_boxes"]) >= 1
    assert float(out["person_scores"][0]) >= 0.70

    # Separate un-occupied chair cell with ONLY chronic low-conf ghost MUST be suppressed after confirm_hits
    chair2 = np.array([[420.0, 120.0, 500.0, 240.0]], dtype=np.float32)
    suppressed_sum = 0
    for _ in range(10):
        mem.pre_detect(frame)
        det = {
            "person_boxes": np.array([[422.0, 122.0, 498.0, 238.0]], dtype=np.float32),
            "person_scores": np.array([0.26], dtype=np.float32),
            "object_boxes": chair2,
            "object_labels": ["chair"],
            "object_scores": np.array([0.80], dtype=np.float32),
        }
        out2, n_sup = mem.post_detect(frame, det)
        suppressed_sum += n_sup
    assert suppressed_sum > 0
    assert len(out2["person_boxes"]) == 0


def test_static_object_map_persists_under_occlusion() -> None:
    cfg = SceneMemoryConfig(static_obj_min_hits=3)
    smap = StaticObjectMap(cfg)
    table = np.array([[200.0, 200.0, 400.0, 320.0]], dtype=np.float32)
    for _ in range(4):
        smap.update(table, ["dining table"], [0.75])
    # Next frame: table completely occluded -> empty detections
    smap.update([], [], [])
    zone, nearby = smap.semantic_zone([250.0, 150.0, 340.0, 310.0], 640, 360)
    assert zone == "near_dining_table"
    assert "dining table" in nearby


def test_build_causal_meva_scene_features_strict_causality() -> None:
    rng = np.random.default_rng(42)
    n_ev, t_len = 10, 8
    vids = ["v1"] * n_ev
    cams = ["G300"] * n_ev
    starts = [i * 100 for i in range(n_ev)]
    traj = np.zeros((n_ev, t_len, 8), dtype=np.float32)
    traj[..., 0] = rng.uniform(0.15, 0.85, size=(n_ev, t_len))
    traj[..., 1] = rng.uniform(0.20, 0.85, size=(n_ev, t_len))
    traj[..., 2] = 0.06
    traj[..., 3] = 0.08 + 0.15 * traj[..., 1]
    traj[:, 1:, 4:8] = traj[:, 1:, 0:4] - traj[:, :-1, 0:4]
    matched = np.ones((n_ev, t_len), dtype=bool)
    scores = np.full((n_ev, t_len), 0.75, dtype=np.float32)
    hs = [1080] * n_ev
    ws = [1920] * n_ev

    f1 = build_causal_meva_scene_features(vids, cams, starts, traj, matched, scores, hs, ws)
    assert f1.shape == (n_ev, t_len, SCENE_FEAT_DIM)

    # Perturb future events (events 5..9) -> events 0..4 MUST be bit-identical
    traj_mod = traj.copy()
    traj_mod[5:] = rng.uniform(0.05, 0.95, size=traj_mod[5:].shape).astype(np.float32)
    f2 = build_causal_meva_scene_features(vids, cams, starts, traj_mod, matched, scores, hs, ws)
    assert float(np.max(np.abs(f1[:5] - f2[:5]))) == 0.0

    # Perturb future steps t=4..7 inside event 6 -> steps t=0..3 of event 6 MUST be bit-identical
    traj_mod2 = traj.copy()
    traj_mod2[6, 4:] = rng.uniform(0.05, 0.95, size=(4, 8)).astype(np.float32)
    f3 = build_causal_meva_scene_features(vids, cams, starts, traj_mod2, matched, scores, hs, ws)
    assert float(np.max(np.abs(f1[6, :4] - f3[6, :4]))) == 0.0


def test_smooth_4d_bounded_on_single_doorway_and_strictly_causal() -> None:
    # Simulate G509 single-doorway concentration: 100 events all starting at exact same door (0.5, 0.1)
    hmap = CausalSceneZoneHeatmap(grid_size=8, splat_sigma=0.75)
    tr = np.zeros((8, 8), dtype=np.float32)
    tr[:, 0] = 0.5
    tr[:, 1] = np.linspace(0.1, 0.6, 8)
    tr[:, 2] = 0.08
    tr[:, 3] = 0.18
    mk = np.ones(8, dtype=bool)
    for _ in range(100):
        hmap.update_event(tr, mk, smooth=True)
    bo, do, wo, po, conf = hmap.query_smooth_odds(0.5, 0.1)
    assert -1.0 <= bo <= 1.0 and -1.0 <= do <= 1.0 and -1.0 <= wo <= 1.0 and -1.0 <= po <= 1.0
    assert conf == 1.0

    # Strict causality across multi-video camera stream
    rng = np.random.default_rng(123)
    n_ev, t_len = 12, 8
    vids = ["2018-03-05.13-00.G509"] * 6 + ["2018-03-05.13-05.G509"] * 6
    cams = ["G509"] * n_ev
    starts = [i * 50 for i in range(6)] + [i * 50 for i in range(6)]
    traj = np.zeros((n_ev, t_len, 8), dtype=np.float32)
    traj[..., 0] = rng.uniform(0.1, 0.9, size=(n_ev, t_len))
    traj[..., 1] = rng.uniform(0.1, 0.9, size=(n_ev, t_len))
    traj[..., 2] = 0.06
    traj[..., 3] = 0.14
    matched = np.ones((n_ev, t_len), dtype=bool)

    s1 = build_causal_smooth_4d_features(vids, cams, starts, traj, matched, stream_by_camera=True)
    assert s1.shape == (n_ev, t_len, SMOOTH_4D_DIM)
    assert np.all(np.abs(s1) <= 2.01)
    # First event in stream has conf==0 -> identically zero
    assert float(np.max(np.abs(s1[0]))) == 0.0

    # Perturb second video (events 6..11) -> first video (events 0..5) MUST be bit-identical
    traj2 = traj.copy()
    traj2[6:] = rng.uniform(0.05, 0.95, size=traj2[6:].shape).astype(np.float32)
    s2 = build_causal_smooth_4d_features(vids, cams, starts, traj2, matched, stream_by_camera=True)
    assert float(np.max(np.abs(s1[:6] - s2[:6]))) == 0.0


def test_r1_scene_dim_cold_start_exact_and_causal() -> None:
    torch.manual_seed(0)
    cfg = R1Config(num_classes=22, clip_dim=16, pose_dim=8, scene_dim=SMOOTH_4D_DIM, d_model=32, num_heads=4, num_layers=1)
    model = R1PersonActionHead(cfg).eval()
    c = torch.randn(2, 8, 16)
    tr = torch.zeros(2, 8, 8)
    tr[..., :4] = torch.tensor([0.5, 0.5, 0.1, 0.2])
    p = torch.randn(2, 8, 8)
    sc_zero = torch.zeros(2, 8, SMOOTH_4D_DIM)
    sc_warm = torch.randn(2, 8, SMOOTH_4D_DIM)
    sc_warm[..., -1] = 1.0

    with torch.no_grad():
        out_none = model.forward_sequence(c, tr, p, scene_seq=None)["logits"]
        out_zero = model.forward_sequence(c, tr, p, scene_seq=sc_zero)["logits"]
        assert float((out_none - out_zero).abs().max().item()) == 0.0

        # Causality test on scene_seq: perturb steps 4..7 -> steps 0..3 must be bit-identical
        sc_pert = sc_warm.clone()
        sc_pert[:, 4:] = torch.randn_like(sc_pert[:, 4:])
        o1 = model.forward_sequence(c, tr, p, scene_seq=sc_warm)["logits"]
        o2 = model.forward_sequence(c, tr, p, scene_seq=sc_pert)["logits"]
        assert float((o1[:, :4] - o2[:, :4]).abs().max().item()) < 1e-5
