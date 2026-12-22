"""CPU integration tests verifying LivePerPersonPipeline supports scratch A_gru/B_transformer + R1 v3 + R4 v2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from online_lvc_pt.c1_person_model import CLARITY_LABELS, encode_coco_nearby_multihot
from online_lvc_pt.infra.pose_vitpose import camera_invariant_pose_features
from online_lvc_pt.live_pipeline import (
    DEFAULT_R1_BEST_CKPT,
    LivePerPersonPipeline,
    _left_pad_boxes,
    _left_pad_window,
    _TrackHistory,
    c1_needs_context_crop,
    resolve_c1_beams,
    validate_c1_decoder,
)
from online_lvc_pt.meva_crops import trajectory_features

ROOT = Path(__file__).resolve().parents[1]


def test_validate_and_resolve_scratch_decoder() -> None:
    assert validate_c1_decoder("scratch") == "scratch"
    assert resolve_c1_beams(None, None, "scratch") == 2


@pytest.mark.parametrize(
    "ckpt_rel,exp_arch",
    [
        ("output/pt_c1_arch/kaggle_out/out/A_gru_s42_lr0.5_f1.pt", "A_gru"),
        ("output/pt_c1_arch/kaggle_out/out/B_transformer_s42_lr2_f1.pt", "B_transformer"),
    ],
)
def test_live_pipeline_loads_scratch_and_matches_offline_caption(ckpt_rel: str, exp_arch: str) -> None:
    ckpt = ROOT / ckpt_rel
    if not ckpt.is_file():
        pytest.skip(f"missing {ckpt}")

    # Load full pipeline on CPU with minimal infra skip via mock-free real heads
    pipe = LivePerPersonPipeline(
        device="cpu",
        r1_v2_ckpt=DEFAULT_R1_BEST_CKPT,
        c1_person_ckpt=ckpt,
        c1_person_beams=2,
        c1_no_repeat_ngram=3,
        verify_provenance=False,
    )
    cfg = pipe.describe_config()
    assert cfg["c1_person_arch"] == exp_arch
    assert cfg["c1_decoder"] == "scratch"
    assert c1_needs_context_crop(pipe.c1_person_model) is True
    if (ROOT / "output/pt_scene_memory_full/r1_v3_scene4d_dev_winner.pt").is_file():
        assert cfg["r1_mode"] == "r1_v3_sahi_pose_scene4d"
        assert pipe.r4_ckpt_name == "r4_v2_causal_trained.pt"

    rng = np.random.default_rng(17)
    hist = _TrackHistory(track_id=1)
    for step in range(5):
        hist.timestamps.append(float(step))
        hist.boxes.append([100.0 + step * 5.0, 120.0, 220.0 + step * 5.0, 380.0])
        hist.clip_cls.append(rng.standard_normal(1024).astype(np.float32))
        hist.ctx_cls.append(rng.standard_normal(1024).astype(np.float32))
        hist.pose_raw.append(rng.standard_normal(51).astype(np.float32))
        hist.det_valid.append(1.0)
        hist.zones.append("center")
    hist.coco_nearby_counts["chair"] = 3

    live_cap, live_clarity, leaks = pipe._infer_c1_person_batch([hist], 1280, 720)[0]
    assert live_cap and isinstance(live_cap, str)
    assert live_clarity in CLARITY_LABELS
    assert leaks == 0

    # Offline reference with exact same padded inputs
    st = pipe.c1_person_stats
    t_t = (torch.from_numpy(_left_pad_window(hist.clip_cls, 8)).unsqueeze(0) - st["tight_mean"]) / st["tight_std"]
    c_t = (torch.from_numpy(_left_pad_window(hist.ctx_cls, 8)).unsqueeze(0) - st["ctx_mean"]) / st["ctx_std"]
    tr_t = torch.from_numpy(trajectory_features(_left_pad_boxes(hist.boxes, 8), 1280, 720)).unsqueeze(0)
    co_t = torch.from_numpy(encode_coco_nearby_multihot(["chair"])).unsqueeze(0)
    p_kin = camera_invariant_pose_features(torch.from_numpy(_left_pad_window(hist.pose_raw, 8)).unsqueeze(0))
    p_t = (p_kin - st["pose_mean"]) / st["pose_std"]
    with torch.no_grad():
        pref, _ = pipe.c1_person_model.encode_prefix(t_t, c_t, tr_t, co_t, p_t)
        off_cap = pipe.c1_person_model.generate_captions(
            pref, pipe.c1_person_tok, num_beams=2, no_repeat_ngram_size=3
        )[0]
    assert live_cap == off_cap
