"""CPU unit tests for Stage 2 N0 (MEVA KPF crop geometry, D-FINE detector infra, Kaggle runner, probe)."""

from __future__ import annotations

import json
import tarfile

import numpy as np
import pytest
import torch

import scripts.kaggle_pt_meva_n0_runner as runner
from online_lvc_pt.infra.clip_encoder import CLIP_L14
from online_lvc_pt.infra.detector_dfine import (
    DFINE_M_COCO,
    _cxcywh_to_xyxy_scaled,
    preprocess_detector_frames,
)
from online_lvc_pt.meva_crops import (
    box_iou,
    crop_frame_rgb,
    extract_video_events_with_boxes,
    match_detector_tube,
    merge_recall_counts,
    square_padded_box,
    trajectory_features,
)
from scripts.eval_pt_n0_meva_probe import (
    fit_l2_linear_probe,
    load_n0_dataset,
    paired_video_bootstrap,
)

SAMPLE_TYPES = """
- {'types': {'cset3': {'person': 1.0}, 'id1': 4}}
- {'types': {'cset3': {'vehicle': 1.0}, 'id1': 6}}
"""

SAMPLE_ACTS = """
- {'act': {'act2': {'person_opens_facility_door': 1.0}, 'actors': [{'id1': 4, 'timespan': [{'tsr0': [10, 30]}]}], 'id2': 1, 'src_status': 'good', 'timespan': [{'tsr0': [10, 30]}]}}
- {'act': {'act2': {'vehicle_stops': 1.0}, 'actors': [{'id1': 6, 'timespan': [{'tsr0': [0, 40]}]}], 'id2': 2, 'src_status': 'good', 'timespan': [{'tsr0': [0, 40]}]}}
"""

SAMPLE_GEOM = "\n".join(
    f"- {{'geom': {{'g0': '{100 + t} 50 {160 + t} 170', 'id0': {t}, 'id1': 4, 'keyframe': False, 'ts0': {t}}}}}"
    for t in range(10, 30)
)


def test_kpf_event_box_extraction_filters_to_person_labels():
    events = extract_video_events_with_boxes(SAMPLE_ACTS, SAMPLE_TYPES, SAMPLE_GEOM, n_frames=8)
    assert len(events) == 1
    ev = events[0]
    assert ev["label"] == "person_opens_facility_door"
    assert len(ev["frame_indices"]) == 8 and ev["frame_indices"][0] == 10 and ev["frame_indices"][-1] == 29
    assert ev["gt_tube_box"] == [110.0, 50.0, 189.0, 170.0]


def test_square_padded_box_13pct_and_image_clamping():
    # 100x200 box centered at (500, 500) on 1920x1080 -> side = 200 * 1.13 = 226
    x1, y1, x2, y2 = square_padded_box([450, 400, 550, 600], 1920, 1080, pad_ratio=0.13)
    assert (x2 - x1) == 226 and (y2 - y1) == 226
    # Corner box must stay within [0, 1920] x [0, 1080] without shrinking
    cx1, cy1, cx2, cy2 = square_padded_box([1880, 10, 1919, 80], 1920, 1080, pad_ratio=0.13)
    assert 0 <= cx1 < cx2 <= 1920 and 0 <= cy1 < cy2 <= 1080
    assert (cx2 - cx1) == (cy2 - cy1)
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    crop = crop_frame_rgb(img, [1880, 10, 1919, 80])
    assert crop.shape[0] == crop.shape[1] and crop.shape[2] == 3


def test_detector_matching_recall_and_trajectory_causality():
    gt = [[100, 100, 150, 200], [110, 100, 160, 200], [120, 100, 170, 200]]  # medium height=100
    dets = [
        np.array([[102, 100, 152, 200]], dtype=np.float32),  # high IoU >= 0.5
        np.array([[135, 100, 185, 200]], dtype=np.float32),  # IoU = 0.33 (>=0.3, <0.5)
        np.zeros((0, 4), dtype=np.float32),                  # miss
    ]
    m = match_detector_tube(gt, dets, iou_match_thresh=0.3)
    assert m["event_matched"] is True
    assert m["det_matched"] == [True, True, False]
    agg = merge_recall_counts([m["recall_counts"]])
    assert agg["counts"]["total"] == 3 and agg["counts"]["hit_05"] == 1 and agg["counts"]["hit_03"] == 2
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)

    # Trajectory features must be strictly causal (changing step 2 does not alter steps 0..1)
    t1 = trajectory_features(gt, 1000, 1000)
    gt_mut = [gt[0], gt[1], [900, 900, 950, 980]]
    t2 = trajectory_features(gt_mut, 1000, 1000)
    assert np.allclose(t1[:2], t2[:2]) and not np.allclose(t1[2], t2[2])


def test_dfine_infra_preprocess_and_provenance_pinning():
    frames = np.full((2, 1080, 1920, 3), 128, dtype=np.uint8)
    pix = preprocess_detector_frames(frames)
    assert pix.shape == (2, 3, 640, 640) and pix.dtype == torch.float32
    assert float(pix.min()) == pytest.approx(128 / 255.0, abs=1e-4)
    xyxy = _cxcywh_to_xyxy_scaled(torch.tensor([[0.5, 0.5, 0.2, 0.4]]), 1000, 2000)
    assert xyxy[0].tolist() == pytest.approx([800.0, 300.0, 1200.0, 700.0])

    assert runner.EXPECTED_CLIP_REV == CLIP_L14.revision
    assert runner.EXPECTED_CLIP_SHA == CLIP_L14.weights_sha256
    assert runner.EXPECTED_DFINE_REV == DFINE_M_COCO.revision
    assert runner.EXPECTED_DFINE_SHA == DFINE_M_COCO.weights_sha256
    assert "Apache-2.0" in DFINE_M_COCO.license


def test_kaggle_n0_packager_and_pack_outputs(tmp_path):
    from scripts.package_kaggle_pt_meva_n0 import kernel_metadata

    s1, s2 = kernel_metadata(1, "u"), kernel_metadata(2, "u")
    assert s1["id"] == "u/pbl6-pt-meva-n0-crop-clip-a" and s1["kernel_sources"] == []
    assert s2["id"] == "u/pbl6-pt-meva-n0-crop-clip-b" and s2["kernel_sources"] == ["u/pbl6-pt-meva-n0-crop-clip-a"]
    assert s1["enable_gpu"] and s1["enable_internet"] and s1["is_private"]

    out = tmp_path / runner.FEATURES
    out.mkdir()
    (out / "provenance.json").write_text("{}", encoding="utf-8")
    (out / "v1.npz").write_bytes(b"npz1")
    (out / "v2.tmp9.npz").write_bytes(b"skip")
    pack = tmp_path / runner.PACK_NAME
    stats = runner.pack_outputs(out, pack, cleanup_loose_npz=True)
    assert stats == {"files_archived": 2, "npz_archived": 1, "loose_npz_removed": 1}
    assert not (out / "v1.npz").exists()
    with tarfile.open(pack, "r") as tf:
        assert set(tf.getnames()) == {f"{runner.FEATURES}/provenance.json", f"{runner.FEATURES}/v1.npz"}


def test_probe_rejects_camera_leakage_and_fits_linear_head(tmp_path):
    rng = np.random.default_rng(0)
    for vid, sp, cam in (("v1", "train", "G1"), ("v2", "validation", "G1")):
        meta = {
            "video_id": vid, "split": sp, "camera": cam,
            "recall": {"counts": {"total": 1, "hit_05": 1, "hit_03": 1}},
            "events": [{"event_id": "1_0", "label": "person_sits_down", "lo": 0, "hi": 10}],
        }
        np.savez(
            tmp_path / f"{vid}.npz",
            full_cls=rng.normal(size=(1, 2, 4)).astype(np.float16),
            full_proj=rng.normal(size=(1, 4)).astype(np.float16),
            gt_cls=rng.normal(size=(1, 2, 4)).astype(np.float16),
            gt_proj=rng.normal(size=(1, 4)).astype(np.float16),
            det_cls=rng.normal(size=(1, 2, 4)).astype(np.float16),
            det_proj=rng.normal(size=(1, 4)).astype(np.float16),
            gt_traj=np.zeros((1, 2, 8), dtype=np.float32),
            det_traj=np.zeros((1, 2, 8), dtype=np.float32),
            event_matched=np.array([True]),
            meta_json=np.array(json.dumps(meta)),
        )
    with pytest.raises(ValueError, match="share cameras"):
        load_n0_dataset(tmp_path)

    x_tr = np.vstack([rng.normal(-2.0, 0.3, (40, 8)), rng.normal(2.0, 0.3, (40, 8))]).astype(np.float32)
    y_tr = np.array([0] * 40 + [1] * 40, dtype=np.int64)
    x_va = np.vstack([rng.normal(-2.0, 0.3, (20, 8)), rng.normal(2.0, 0.3, (20, 8))]).astype(np.float32)
    y_va = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    probs, delta = fit_l2_linear_probe(x_tr, y_tr, x_va, 2, 1e-2, "cpu", steps=40)
    assert delta > 0.0 and float((probs.argmax(1) == y_va).mean()) > 0.95
    boot = paired_video_bootstrap(y_va, probs.argmax(1), np.zeros_like(y_va), [f"v{i // 4}" for i in range(40)], 2, n_iters=100)
    assert boot["acc_diff"] > 0.4 and boot["acc_ci95"][0] > 0.0


def test_gpu_square_crop_parity_and_camera_interleaving():
    from online_lvc_pt.infra.clip_encoder import CLIP_MEAN, CLIP_STD, preprocess_frames
    from scripts.extract_pt_meva_n0_features import (
        cap_events_per_label,
        interleave_videos_by_split,
        preprocess_square_crop_gpu,
    )

    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    sq = square_padded_box([100, 120, 200, 260], 640, 480, pad_ratio=0.13)
    crop_np = frame[sq[1]:sq[3], sq[0]:sq[2]]
    ref = preprocess_frames(crop_np[None], device="cpu")
    f_t = torch.from_numpy(frame[None]).permute(0, 3, 1, 2).float() / 255.0
    got = preprocess_square_crop_gpu(
        f_t, sq, torch.tensor(CLIP_MEAN).view(1, 3, 1, 1), torch.tensor(CLIP_STD).view(1, 3, 1, 1)
    )
    assert torch.allclose(got, ref, atol=1e-5)

    vids = [
        {"video_id": f"v{i}", "split": "train" if i < 6 else "validation", "camera": f"G{i % 3}"}
        for i in range(9)
    ]
    ordered = interleave_videos_by_split(vids)
    assert len(ordered) == 9
    assert ordered[0]["split"] == "validation" and ordered[1]["split"] == "train" and ordered[2]["split"] == "train"

    evs = [{"label": "a", "lo": i, "event_id": f"{i}_0"} for i in range(20)]
    assert len(cap_events_per_label(evs, 12)) == 12
