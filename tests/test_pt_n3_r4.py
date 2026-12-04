"""CPU unit tests for Stage 2 N3 — R4 causal state, anti-flicker, boundary detection & Event Table emitter."""

from __future__ import annotations

import numpy as np
import torch

from online_lvc_pt.r4_state_model import (
    R4_OBS_DIM,
    R4Config,
    R4StateBoundaryModel,
    build_r4_step_features,
    causal_ema_hysteresis_decode,
    causal_median_filter_decode,
    decode_r4_online,
    emit_event_table_causal,
    match_boundaries_1to1,
)
from scripts.train_pt_n3_r4 import (
    causal_resample_event,
    duration_frames_to_ticks,
    verify_r4_strict_causality,
)


def test_r4_obs_builder_and_model_strict_causality():
    p1 = np.random.default_rng(0).dirichlet(np.ones(22), size=16).astype(np.float32)
    p2 = np.random.default_rng(1).dirichlet(np.ones(6), size=16).astype(np.float32)
    p3 = np.random.default_rng(2).uniform(0, 1, size=(16, 4)).astype(np.float32)
    vm = np.ones(16, dtype=np.float32)
    obs1 = build_r4_step_features(p1, p2, p3, vm)
    assert obs1.shape == (16, R4_OBS_DIM)

    # Mutating future ticks must not change earlier step features
    p1_m = p1.copy()
    p1_m[8:] = 1.0 / 22.0
    obs2 = build_r4_step_features(p1_m, p2, p3, vm)
    assert np.allclose(obs1[:8], obs2[:8])

    cfg = R4Config(d_model=32, num_heads=4, num_layers=1)
    model = R4StateBoundaryModel(cfg)
    assert verify_r4_strict_causality(model, seq_len=16) < 1e-5

    model.train()
    x = torch.from_numpy(obs1[None])
    out = model(x)
    loss = out["state_logits"].mean() + out["boundary_logits"].mean()
    loss.backward()
    assert sum(float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None) > 0.0


def test_r4_baselines_boundary_matching_and_event_table():
    # Two clean 6-tick segments with one single-tick spike noise in the middle of segment 0
    probs = np.zeros((12, 22), dtype=np.float32)
    probs[:6, 2] = 0.85
    probs[2, 2] = 0.10
    probs[2, 7] = 0.85  # 1-tick flicker spike
    probs[6:, 9] = 0.85
    probs = (probs + 0.01) / (probs + 0.01).sum(axis=1, keepdims=True)

    med_l, _med_b = causal_median_filter_decode(probs, window=3)
    assert med_l[0] == 2 and med_l[-1] == 9
    ema_l, _ema_b, _ = causal_ema_hysteresis_decode(probs)
    assert ema_l[2] == 2  # anti-flicker suppresses single-tick spike
    assert ema_l[-1] == 9

    tp, fp, fn = match_boundaries_1to1([6, 15], [7, 15, 22], tol=1)
    assert (tp, fp, fn) == (2, 1, 0)

    # Event Table emitter must emit "unknown" when confidence < threshold (RULES §3)
    low_probs = np.full((6, 22), 1.0 / 22.0, dtype=np.float32)
    bnds = np.array([False, False, False, True, False, False])
    r2_p = np.zeros((6, 6), dtype=np.float32)
    r2_p[:, 1] = 0.90
    r3_p = np.zeros((6, 4), dtype=np.float32)
    r3_p[:, 1] = 0.80
    rows = emit_event_table_causal(
        track_id=7,
        timestamps_sec=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        r4_state_probs=low_probs,
        r4_boundaries=bnds,
        r2_probs=r2_p,
        r3_probs=r3_p,
        action_names=[f"act_{i}" for i in range(22)],
        object_names=["none", "vehicle", "facility_door", "handheld_object", "phone", "bicycle"],
        carry_names=["carrying_obj", "holding_phone", "vehicle", "bicycle"],
        clothing="dark",
        action_unknown_thresh=0.45,
        object_unknown_thresh=0.50,
    )
    assert len(rows) == 2
    assert rows[0].action == "unknown"  # below threshold -> unknown
    assert rows[0].object_interaction == "vehicle"
    assert rows[0].start_sec == 0.0 and rows[0].end_sec == 3.0
    assert rows[1].start_sec == 3.0 and rows[1].end_sec == 6.0

    # Variable duration & causal resampling
    assert 4 <= duration_frames_to_ticks(0, 60) <= 12
    assert duration_frames_to_ticks(0, 300) > duration_frames_to_ticks(0, 45)
    src = np.arange(8)
    rs = causal_resample_event(src, 10)
    assert len(rs) == 10 and np.all(np.diff(rs) >= 0)
    _pl, pb = decode_r4_online(probs, np.array([0.0] * 6 + [0.9] + [0.0] * 5), boundary_thresh=0.5, min_dwell=3)
    assert bool(pb[6]) and int(pb.sum()) == 1
    # Verify strict online causality of segment-pooled decode: mutating t>=6 must not change t<6.
    probs_mut = probs.copy()
    probs_mut[6:] = 1.0 / 22.0
    pl1, pb1 = decode_r4_online(probs, np.array([0.0] * 6 + [0.9] + [0.0] * 5), boundary_thresh=0.5, min_dwell=3, segment_pool=True)
    pl2, pb2 = decode_r4_online(probs_mut, np.array([0.0] * 6 + [0.9] + [0.0] * 5), boundary_thresh=0.5, min_dwell=3, segment_pool=True)
    assert np.array_equal(pl1[:6], pl2[:6]) and np.array_equal(pb1[:6], pb2[:6])
    assert pl1[2] == 2  # single-tick flicker spike suppressed causally
