"""Synthetic end-to-end unit test for Chặng 2 MEVA Dev Pilot evaluation suite (`eval_pt_ch2_meva_pilot`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from online_lvc_pt.infra.pose_vitpose import POSE_RAW_DIM
from scripts.eval_pt_ch2_meva_pilot import (
    load_pilot_dataset,
    summarize_p2_detection,
    train_and_eval_config,
)
from scripts.extract_pt_ch2_meva_pilot import _accumulate_frame_p2, _empty_p2_counters
from scripts.fetch_meva_kf1_subset import LABELS


def _make_fake_npz(path: Path, vid: str, split: str, cam: str, labels: list[str], add_p2: bool) -> None:
    n_ev = len(labels)
    t_len = 8
    rng = np.random.default_rng(abs(hash(vid)) % (2**31))
    p2 = _empty_p2_counters() if add_p2 else None
    if p2 is not None:
        gt = [[10, 10, 40, 50], [100, 100, 200, 280]]
        pred = np.array([[10, 10, 40, 50], [100, 100, 200, 280], [300, 300, 340, 360]], dtype=np.float32)
        sc = np.array([0.9, 0.8, 0.3], dtype=np.float32)
        _accumulate_frame_p2(p2, "std", pred[:2], sc[:2], gt)
        _accumulate_frame_p2(p2, "sahi", pred, sc, gt)

    meta = {
        "video_id": vid,
        "split": split,
        "camera": cam,
        "width": 1920,
        "height": 1080,
        "events": [
            {
                "event_id": f"{vid}_e{i}",
                "label": lbl,
                "lo": i * 10,
                "hi": i * 10 + 7,
                "frame_indices": list(range(i * 10, i * 10 + 8)),
                "gt_frame_boxes": [[10.0, 10.0, 40.0, 55.0]] * t_len,
            }
            for i, lbl in enumerate(labels)
        ],
        "p2_det_eval": p2,
    }
    np.savez(
        path,
        full_cls=rng.standard_normal((n_ev, t_len, 1024)).astype(np.float16),
        gt_tight=rng.standard_normal((n_ev, t_len, 1024)).astype(np.float16),
        gt_ctx=rng.standard_normal((n_ev, t_len, 1024)).astype(np.float16),
        gt_pose=rng.random((n_ev, t_len, POSE_RAW_DIM)).astype(np.float16),
        gt_traj=rng.random((n_ev, t_len, 8)).astype(np.float32),
        std_tight=rng.standard_normal((n_ev, t_len, 1024)).astype(np.float16),
        std_ctx=rng.standard_normal((n_ev, t_len, 1024)).astype(np.float16),
        std_pose=rng.random((n_ev, t_len, POSE_RAW_DIM)).astype(np.float16),
        std_traj=rng.random((n_ev, t_len, 8)).astype(np.float32),
        std_matched=np.ones((n_ev, t_len), dtype=bool),
        sahi_tight=rng.standard_normal((n_ev, t_len, 1024)).astype(np.float16),
        sahi_ctx=rng.standard_normal((n_ev, t_len, 1024)).astype(np.float16),
        sahi_pose=rng.random((n_ev, t_len, POSE_RAW_DIM)).astype(np.float16),
        sahi_traj=rng.random((n_ev, t_len, 8)).astype(np.float32),
        sahi_matched=np.ones((n_ev, t_len), dtype=bool),
        meta_json=np.array(json.dumps(meta)),
    )


def test_ch2_pilot_eval_synthetic_pipeline(tmp_path: Path) -> None:
    lbls = sorted(LABELS)[:4]
    for ci in range(4):
        _make_fake_npz(tmp_path / f"tr_c{ci}.npz", f"tr_c{ci}", "train", f"TR{ci}", lbls * 2, add_p2=False)
    for ci in range(2):
        _make_fake_npz(tmp_path / f"va_c{ci}.npz", f"va_c{ci}", "validation", f"VA{ci}", lbls, add_p2=True)

    data = load_pilot_dataset(tmp_path)
    p2 = summarize_p2_detection(data["p2_counters"])
    assert p2["std"]["0.25"]["recall_05"] == 100.0
    assert p2["std"]["0.25"]["precision_05"] == 100.0
    assert p2["sahi"]["0.25"]["fp_per_frame_05"] == 1.0
    assert p2["sahi"]["0.35"]["fp_per_frame_05"] == 0.0

    tr, va = data["train"], data["validation"]
    from scripts.eval_pt_ch2_meva_pilot import _compute_pose_kin_np

    tr_dual = np.concatenate([tr["std_tight"], tr["std_ctx"]], axis=-1)
    va_dual = np.concatenate([va["std_tight"], va["std_ctx"]], axis=-1)
    res = train_and_eval_config(
        "smoke_dual_pose",
        tr_dual,
        tr["std_traj"],
        _compute_pose_kin_np(tr["std_pose"]),
        va_dual,
        va["std_traj"],
        _compute_pose_kin_np(va["std_pose"]),
        data,
        device="cpu",
        epochs=2,
        batch_size=8,
    )
    assert res["max_causality_diff"] < 1e-5
    assert res["min_delta_w_l2"] > 0.0
    assert res["va_pred"].shape == (len(va["y"]),)
