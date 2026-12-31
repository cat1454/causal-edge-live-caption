"""Chặng 2 MEVA Dev Pilot single-pass GPU extractor (P1 Dual-crop + P2 SAHI 2x2 vs GT + P3 ViTPose).

Downloads one MEVA `.r13.avi` at a time from Kitware public S3 (prefetched in background thread),
decodes only the needed event frames at full 1080p resolution, runs ONE batched 5-view D-FINE-M pass
returning BOTH standard 640 and SAHI 2x2 person detections, evaluates exact 1-to-1 frame-level
Precision / Recall (small/medium/large) / FP-per-frame against ALL Kitware GT persons on validation
frames (across thresholds 0.25 / 0.35 / 0.45), and extracts GPU-resident:
  - CLIP ViT-L/14 tight (pad=0.13) + 2.5x context (pad=1.50) CLS features
  - Apache-2.0 ViTPose+ Small COCO-17 keypoints [x_rel, y_rel, conf] (51-dim)
for GT, D-FINE standard, and D-FINE SAHI 2x2 (deduplicating identical boxes to save ~45% GPU time).

Deletes each `.avi` immediately after atomic `<video_id>.npz` write.

  python -m scripts.extract_pt_ch2_meva_pilot --manifest output/pt_ch2_pilot/meva_pilot_manifest.json.gz \
      --out-dir output/pt_ch2_pilot/features --limit 2
"""

from __future__ import annotations

import argparse
import gc
import json
import tempfile
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from online_lvc_pt.infra.clip_encoder import (
    CLIP_MEAN,
    CLIP_STD,
    FrozenClipImageEncoder,
    preprocess_frames,
)
from online_lvc_pt.infra.detector_dfine import (
    INPUT_SIZE as DET_INPUT_SIZE,
)
from online_lvc_pt.infra.detector_dfine import (
    PERSON_CLASS_ID,
    FrozenDFinePersonDetector,
    _cxcywh_to_xyxy_scaled,
    preprocess_detector_frames,
)
from online_lvc_pt.infra.pose_vitpose import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    POSE_RAW_DIM,
    FrozenViTPoseEstimator,
    preprocess_pose_crop_gpu,
)
from online_lvc_pt.meva_crops import (
    DEFAULT_PAD_RATIO,
    box_iou,
    size_bucket,
    square_padded_box,
    trajectory_features,
)
from scripts.extract_pt_meva_n0_features import (
    _atomic_save_npz,
    _match_frame_box,
    download_s3_video,
    interleave_videos_by_split,
    load_events_bundle,
    preprocess_square_crop_gpu,
)
from scripts.fetch_meva_kf1_subset import BUCKET

CTX_PAD_RATIO = 1.50
EVAL_THRESHOLDS = (0.25, 0.35, 0.45)


def _empty_p2_counters() -> dict[str, dict[str, dict[str, int]]]:
    def _one() -> dict[str, int]:
        return {
            "frames": 0,
            "raw_dets": 0,
            "gt_total": 0,
            "gt_small": 0,
            "gt_medium": 0,
            "gt_large": 0,
            "tp_05": 0,
            "fp_05": 0,
            "hit_05_small": 0,
            "hit_05_medium": 0,
            "hit_05_large": 0,
            "tp_03": 0,
            "fp_03": 0,
            "hit_03_small": 0,
            "hit_03_medium": 0,
            "hit_03_large": 0,
        }

    return {
        mode: {f"{th:.2f}": _one() for th in EVAL_THRESHOLDS}
        for mode in ("std", "sahi")
    }


def _merge_p2_counters(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for mode, th_map in src.items():
        for th_s, counts in th_map.items():
            for k, v in counts.items():
                dst[mode][th_s][k] += int(v)


def _greedy_match_1to1(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: list[list[int]],
    iou_thresh: float,
) -> tuple[int, int, list[int]]:
    """Exact 1-to-1 greedy matching (score-descending) returning `(tp, fp, matched_gt_indices)`."""
    if len(pred_boxes) == 0:
        return 0, 0, []
    if not gt_boxes:
        return 0, len(pred_boxes), []
    order = np.argsort(-pred_scores)
    used_gt: set[int] = set()
    tp = 0
    fp = 0
    matched_gt: list[int] = []
    for idx in order.tolist():
        pb = pred_boxes[idx]
        best_j = -1
        best_iou = 0.0
        for j, gb in enumerate(gt_boxes):
            if j in used_gt:
                continue
            ov = box_iou(pb, gb)
            if ov > best_iou:
                best_iou = ov
                best_j = j
        if best_j >= 0 and best_iou >= iou_thresh:
            used_gt.add(best_j)
            matched_gt.append(best_j)
            tp += 1
        else:
            fp += 1
    return tp, fp, matched_gt


def _accumulate_frame_p2(
    counters: dict[str, dict[str, dict[str, int]]],
    mode: str,
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: list[list[int]],
) -> None:
    gt_buckets = [size_bucket(g) for g in gt_boxes]
    n_s = sum(1 for b in gt_buckets if b == "small")
    n_m = sum(1 for b in gt_buckets if b == "medium")
    n_l = sum(1 for b in gt_buckets if b == "large")

    for th in EVAL_THRESHOLDS:
        c = counters[mode][f"{th:.2f}"]
        c["frames"] += 1
        c["gt_total"] += len(gt_boxes)
        c["gt_small"] += n_s
        c["gt_medium"] += n_m
        c["gt_large"] += n_l
        if len(pred_scores) > 0:
            keep = pred_scores >= th
            pb = pred_boxes[keep]
            ps = pred_scores[keep]
        else:
            pb = pred_boxes
            ps = pred_scores
        c["raw_dets"] += len(pb)

        tp05, fp05, m05 = _greedy_match_1to1(pb, ps, gt_boxes, 0.5)
        c["tp_05"] += tp05
        c["fp_05"] += fp05
        for j in m05:
            c[f"hit_05_{gt_buckets[j]}"] += 1

        tp03, fp03, m03 = _greedy_match_1to1(pb, ps, gt_boxes, 0.3)
        c["tp_03"] += tp03
        c["fp_03"] += fp03
        for j in m03:
            c[f"hit_03_{gt_buckets[j]}"] += 1


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> tuple[np.ndarray, np.ndarray]:
    if len(boxes) == 0:
        return boxes, scores
    order = np.argsort(-scores)
    kept: list[int] = []
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    for idx in order.tolist():
        b = boxes[idx]
        drop = False
        for k in kept:
            kb = boxes[k]
            ix1, iy1 = max(b[0], kb[0]), max(b[1], kb[1])
            ix2, iy2 = min(b[2], kb[2]), min(b[3], kb[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = areas[idx] + areas[k] - inter
            if union > 0.0 and (inter / union) >= iou_thresh:
                drop = True
                break
        if not drop:
            kept.append(idx)
    return boxes[kept], scores[kept]


@torch.no_grad()
def detect_std_and_sahi_batch(
    detector: FrozenDFinePersonDetector,
    frames_u8: np.ndarray,
    score_threshold: float = 0.25,
    overlap: float = 0.18,
    nms_iou: float = 0.55,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]:
    """Single batched 5-view D-FINE-M pass returning BOTH `(std_list, sahi_list)` per frame."""
    if len(frames_u8) == 0:
        return [], []
    bsz, h, w, _ = frames_u8.shape
    tw = round(w * (0.5 + 0.5 * overlap))
    th = round(h * (0.5 + 0.5 * overlap))
    xs = [0, max(0, w - tw)]
    ys = [0, max(0, h - th)]
    tile_coords = [(0, 0, w, h)]
    for y0 in ys:
        for x0 in xs:
            tile_coords.append((x0, y0, tw, th))

    p = next(detector.parameters())
    device, dtype = p.device, p.dtype

    # Build [B*5, 3, 640, 640] tensor directly on GPU
    pix_views: list[torch.Tensor] = []
    pix_views.append(preprocess_detector_frames(frames_u8, DET_INPUT_SIZE, device=device))
    for x0, y0, cw, ch in tile_coords[1:]:
        crops = frames_u8[:, y0 : y0 + ch, x0 : x0 + cw, :]
        pix_views.append(preprocess_detector_frames(crops, DET_INPUT_SIZE, device=device))
    # Interleave per view: [5*B, 3, 640, 640]
    pix = torch.cat(pix_views, dim=0).to(dtype=dtype)
    out = detector.model(pixel_values=pix)
    probs = out.logits.float().sigmoid()[:, :, PERSON_CLASS_ID]  # [5*B, Q]
    pred_boxes = out.pred_boxes.float()  # [5*B, Q, 4]

    std_out: list[tuple[np.ndarray, np.ndarray]] = []
    sahi_out: list[tuple[np.ndarray, np.ndarray]] = []
    for b in range(bsz):
        all_b: list[np.ndarray] = []
        all_s: list[np.ndarray] = []
        std_b = np.zeros((0, 4), dtype=np.float32)
        std_s = np.zeros((0,), dtype=np.float32)
        for vi, (ox, oy, vw, vh) in enumerate(tile_coords):
            row = vi * bsz + b
            keep = probs[row] >= score_threshold
            if not bool(keep.any()):
                continue
            bx = _cxcywh_to_xyxy_scaled(pred_boxes[row, keep], vh, vw).cpu().numpy().astype(np.float32)
            sc = probs[row, keep].cpu().numpy().astype(np.float32)
            bx[:, [0, 2]] += float(ox)
            bx[:, [1, 3]] += float(oy)
            if vi == 0:
                ord0 = np.argsort(-sc)
                std_b, std_s = bx[ord0], sc[ord0]
            all_b.append(bx)
            all_s.append(sc)
        std_out.append((std_b, std_s))
        if all_b:
            s_bx, s_sc = _nms_xyxy(np.concatenate(all_b, axis=0), np.concatenate(all_s, axis=0), nms_iou)
            sahi_out.append((s_bx, s_sc))
        else:
            sahi_out.append((np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)))
    return std_out, sahi_out


@torch.no_grad()
def _flush_clip_buf(
    enc: FrozenClipImageEncoder,
    pix_list: list[torch.Tensor],
    slots: list[tuple[np.ndarray, int, int]],
    batch_size: int,
) -> None:
    if not pix_list:
        return
    for i in range(0, len(pix_list), batch_size):
        batch = torch.cat(pix_list[i : i + batch_size], dim=0)
        cls_np = enc.encode(batch)["cls"].float().cpu().numpy().astype(np.float16)
        for k, (arr, ei, sj) in enumerate(slots[i : i + batch_size]):
            arr[ei, sj] = cls_np[k]
    pix_list.clear()
    slots.clear()


@torch.no_grad()
def _flush_pose_buf(
    pose_est: FrozenViTPoseEstimator,
    pix_list: list[torch.Tensor],
    slots: list[tuple[np.ndarray, int, int]],
    batch_size: int,
) -> None:
    if not pix_list:
        return
    for i in range(0, len(pix_list), batch_size):
        batch = torch.cat(pix_list[i : i + batch_size], dim=0)
        kp_np = pose_est.encode_crops(batch).float().cpu().numpy().astype(np.float16)
        for k, (arr, ei, sj) in enumerate(slots[i : i + batch_size]):
            arr[ei, sj] = kp_np[k]
    pix_list.clear()
    slots.clear()


@torch.no_grad()
def process_pilot_video(
    entry: dict[str, Any],
    video_path: Path,
    enc: FrozenClipImageEncoder,
    detector: FrozenDFinePersonDetector,
    pose_est: FrozenViTPoseEstimator,
    out_dir: Path,
    device: str,
    clip_batch: int = 128,
    pose_batch: int = 64,
    det_batch: int = 6,
    det_thresh: float = 0.25,
    iou_thresh: float = 0.3,
) -> dict[str, Any]:
    events = entry["events"]
    if not events:
        return {"vid": entry["video_id"], "split": entry["split"], "status": "no_events", "events": 0}
    n_ev = len(events)
    n_f = len(events[0]["frame_indices"])
    uniq_sorted = sorted({int(f) for ev in events for f in ev["frame_indices"]})
    all_gt_map: dict[str, list[list[int]]] | None = entry.get("all_gt_person_boxes")

    frame_to_slots: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for ei, ev in enumerate(events):
        for sj, fid in enumerate(ev["frame_indices"]):
            frame_to_slots[int(fid)].append((ei, sj))

    full_cls_by_frame: dict[int, np.ndarray] = {}
    gt_tight = np.zeros((n_ev, n_f, 1024), dtype=np.float16)
    gt_ctx = np.zeros((n_ev, n_f, 1024), dtype=np.float16)
    gt_pose = np.zeros((n_ev, n_f, POSE_RAW_DIM), dtype=np.float16)

    std_tight = np.zeros((n_ev, n_f, 1024), dtype=np.float16)
    std_ctx = np.zeros((n_ev, n_f, 1024), dtype=np.float16)
    std_pose = np.zeros((n_ev, n_f, POSE_RAW_DIM), dtype=np.float16)
    std_matched = np.zeros((n_ev, n_f), dtype=bool)
    std_boxes: list[list[list[float]]] = [[[0.0, 0.0, 0.0, 0.0]] * n_f for _ in range(n_ev)]

    sahi_tight = np.zeros((n_ev, n_f, 1024), dtype=np.float16)
    sahi_ctx = np.zeros((n_ev, n_f, 1024), dtype=np.float16)
    sahi_pose = np.zeros((n_ev, n_f, POSE_RAW_DIM), dtype=np.float16)
    sahi_matched = np.zeros((n_ev, n_f), dtype=bool)
    sahi_alias_std = np.zeros((n_ev, n_f), dtype=bool)
    sahi_boxes: list[list[list[float]]] = [[[0.0, 0.0, 0.0, 0.0]] * n_f for _ in range(n_ev)]

    p2_counts = _empty_p2_counters()

    clip_mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    clip_std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    pose_mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    pose_std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    clip_pix_buf: list[torch.Tensor] = []
    clip_slot_buf: list[tuple[np.ndarray, int, int]] = []
    pose_pix_buf: list[torch.Tensor] = []
    pose_slot_buf: list[tuple[np.ndarray, int, int]] = []

    height, width = 0, 0
    cap = cv2.VideoCapture(str(video_path))
    try:
        cursor = -1
        for start in range(0, len(uniq_sorted), det_batch):
            batch_ids = uniq_sorted[start : start + det_batch]
            got_ids: list[int] = []
            got_rgb: list[np.ndarray] = []
            for fid in batch_ids:
                if cursor < 0 or fid - cursor > 24:
                    if not cap.set(cv2.CAP_PROP_POS_FRAMES, fid):
                        continue
                else:
                    for _ in range(fid - cursor - 1):
                        cap.grab()
                ok, bgr = cap.read()
                cursor = fid if ok else -1
                if ok and bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    height, width = int(rgb.shape[0]), int(rgb.shape[1])
                    got_ids.append(fid)
                    got_rgb.append(rgb)
            if not got_rgb:
                continue

            stack_u8 = np.stack(got_rgb, axis=0)
            std_det_list, sahi_det_list = detect_std_and_sahi_batch(
                detector, stack_u8, score_threshold=det_thresh
            )
            full_pix = preprocess_frames(stack_u8, device=device)
            fcls_np = enc.encode(full_pix)["cls"].float().cpu().numpy().astype(np.float16)
            frames_gpu = torch.from_numpy(stack_u8).to(device).permute(0, 3, 1, 2).float() / 255.0

            for bi, fid in enumerate(got_ids):
                full_cls_by_frame[fid] = fcls_np[bi]
                frame_1 = frames_gpu[bi : bi + 1]
                std_b_arr, std_s_arr = std_det_list[bi]
                sahi_b_arr, sahi_s_arr = sahi_det_list[bi]

                if all_gt_map is not None and str(fid) in all_gt_map:
                    gt_all = all_gt_map[str(fid)]
                    _accumulate_frame_p2(p2_counts, "std", std_b_arr, std_s_arr, gt_all)
                    _accumulate_frame_p2(p2_counts, "sahi", sahi_b_arr, sahi_s_arr, gt_all)

                for ei, sj in frame_to_slots[fid]:
                    gt_b = events[ei]["gt_frame_boxes"][sj]
                    # 1) GT dual-crop + pose
                    gt_tsq = square_padded_box(gt_b, width, height, pad_ratio=DEFAULT_PAD_RATIO)
                    gt_csq = square_padded_box(gt_b, width, height, pad_ratio=CTX_PAD_RATIO)
                    clip_pix_buf.append(preprocess_square_crop_gpu(frame_1, gt_tsq, clip_mean, clip_std))
                    clip_slot_buf.append((gt_tight, ei, sj))
                    clip_pix_buf.append(preprocess_square_crop_gpu(frame_1, gt_csq, clip_mean, clip_std))
                    clip_slot_buf.append((gt_ctx, ei, sj))
                    pose_pix_buf.append(preprocess_pose_crop_gpu(frame_1, gt_b, pose_mean, pose_std))
                    pose_slot_buf.append((gt_pose, ei, sj))

                    # 2) Standard D-FINE-M 640
                    m_std, _ = _match_frame_box(gt_b, std_b_arr, iou_thresh)
                    if m_std is not None:
                        std_matched[ei, sj] = True
                        std_boxes[ei][sj] = m_std
                        st_tsq = square_padded_box(m_std, width, height, pad_ratio=DEFAULT_PAD_RATIO)
                        st_csq = square_padded_box(m_std, width, height, pad_ratio=CTX_PAD_RATIO)
                        clip_pix_buf.append(preprocess_square_crop_gpu(frame_1, st_tsq, clip_mean, clip_std))
                        clip_slot_buf.append((std_tight, ei, sj))
                        clip_pix_buf.append(preprocess_square_crop_gpu(frame_1, st_csq, clip_mean, clip_std))
                        clip_slot_buf.append((std_ctx, ei, sj))
                        pose_pix_buf.append(preprocess_pose_crop_gpu(frame_1, m_std, pose_mean, pose_std))
                        pose_slot_buf.append((std_pose, ei, sj))

                    # 3) SAHI 2x2 (dedup if identical box to std!)
                    m_sahi, _ = _match_frame_box(gt_b, sahi_b_arr, iou_thresh)
                    if m_sahi is not None:
                        sahi_matched[ei, sj] = True
                        sahi_boxes[ei][sj] = m_sahi
                        if m_std is not None and box_iou(m_std, m_sahi) >= 0.98:
                            sahi_alias_std[ei, sj] = True
                        else:
                            sh_tsq = square_padded_box(m_sahi, width, height, pad_ratio=DEFAULT_PAD_RATIO)
                            sh_csq = square_padded_box(m_sahi, width, height, pad_ratio=CTX_PAD_RATIO)
                            clip_pix_buf.append(preprocess_square_crop_gpu(frame_1, sh_tsq, clip_mean, clip_std))
                            clip_slot_buf.append((sahi_tight, ei, sj))
                            clip_pix_buf.append(preprocess_square_crop_gpu(frame_1, sh_csq, clip_mean, clip_std))
                            clip_slot_buf.append((sahi_ctx, ei, sj))
                            pose_pix_buf.append(preprocess_pose_crop_gpu(frame_1, m_sahi, pose_mean, pose_std))
                            pose_slot_buf.append((sahi_pose, ei, sj))

            if len(clip_pix_buf) >= clip_batch:
                _flush_clip_buf(enc, clip_pix_buf, clip_slot_buf, clip_batch)
            if len(pose_pix_buf) >= pose_batch:
                _flush_pose_buf(pose_est, pose_pix_buf, pose_slot_buf, pose_batch)
            del frames_gpu, full_pix
    finally:
        cap.release()

    _flush_clip_buf(enc, clip_pix_buf, clip_slot_buf, clip_batch)
    _flush_pose_buf(pose_est, pose_pix_buf, pose_slot_buf, pose_batch)

    # Copy aliased std -> sahi tensors
    for ei in range(n_ev):
        for sj in range(n_f):
            if sahi_alias_std[ei, sj]:
                sahi_tight[ei, sj] = std_tight[ei, sj]
                sahi_ctx[ei, sj] = std_ctx[ei, sj]
                sahi_pose[ei, sj] = std_pose[ei, sj]

    valid_idx = [ei for ei, ev in enumerate(events) if all(int(f) in full_cls_by_frame for f in ev["frame_indices"])]
    if not valid_idx:
        raise ValueError(f"no events decoded completely for {entry['video_id']}")

    nv = len(valid_idx)
    full_cls_v = np.zeros((nv, n_f, 1024), dtype=np.float16)
    gt_traj_v = np.zeros((nv, n_f, 8), dtype=np.float32)
    std_traj_v = np.zeros((nv, n_f, 8), dtype=np.float32)
    sahi_traj_v = np.zeros((nv, n_f, 8), dtype=np.float32)
    ev_meta: list[dict[str, Any]] = []

    for vi, ei in enumerate(valid_idx):
        ev = events[ei]
        fids = [int(f) for f in ev["frame_indices"]]
        full_cls_v[vi] = np.stack([full_cls_by_frame[f] for f in fids], axis=0)
        gt_traj_v[vi] = trajectory_features(ev["gt_frame_boxes"], width, height)
        std_traj_v[vi] = trajectory_features(std_boxes[ei], width, height)
        sahi_traj_v[vi] = trajectory_features(sahi_boxes[ei], width, height)
        ev_meta.append(
            {
                "event_id": ev["event_id"],
                "label": ev["label"],
                "lo": ev["lo"],
                "hi": ev["hi"],
                "frame_indices": fids,
                "gt_frame_boxes": ev["gt_frame_boxes"],
            }
        )

    idx_arr = np.asarray(valid_idx, dtype=np.int64)
    meta = {
        "video_id": entry["video_id"],
        "split": entry["split"],
        "camera": entry["camera"],
        "width": width,
        "height": height,
        "events": ev_meta,
        "p2_det_eval": p2_counts if all_gt_map is not None else None,
    }
    _atomic_save_npz(
        out_dir / f"{entry['video_id']}.npz",
        full_cls=full_cls_v,
        gt_tight=gt_tight[idx_arr],
        gt_ctx=gt_ctx[idx_arr],
        gt_pose=gt_pose[idx_arr],
        gt_traj=gt_traj_v,
        std_tight=std_tight[idx_arr],
        std_ctx=std_ctx[idx_arr],
        std_pose=std_pose[idx_arr],
        std_traj=std_traj_v,
        std_matched=std_matched[idx_arr],
        sahi_tight=sahi_tight[idx_arr],
        sahi_ctx=sahi_ctx[idx_arr],
        sahi_pose=sahi_pose[idx_arr],
        sahi_traj=sahi_traj_v,
        sahi_matched=sahi_matched[idx_arr],
        meta_json=np.array(json.dumps(meta)),
    )
    return {
        "vid": entry["video_id"],
        "split": entry["split"],
        "camera": entry["camera"],
        "status": "ok",
        "events": nv,
        "frames": len(uniq_sorted),
        "std_matched_rate": round(float(std_matched[idx_arr].mean()), 4),
        "sahi_matched_rate": round(float(sahi_matched[idx_arr].mean()), 4),
        "p2_det_eval": p2_counts if all_gt_map is not None else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-minutes", type=float, default=600.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tmp-dir", type=Path, default=None)
    ap.add_argument("--clip-batch", type=int, default=128)
    ap.add_argument("--pose-batch", type=int, default=64)
    ap.add_argument("--det-batch", type=int, default=6)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.tmp_dir or Path(tempfile.mkdtemp(prefix="meva_ch2_pilot_"))
    tmp_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_events_bundle(args.manifest)
    videos = interleave_videos_by_split(bundle["videos"])
    shard_videos = [v for i, v in enumerate(videos) if i % args.num_shards == args.shard]
    if args.limit > 0:
        shard_videos = shard_videos[: args.limit]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    enc = FrozenClipImageEncoder.from_pretrained(device=device, dtype=dtype, verify=True)
    det = FrozenDFinePersonDetector.from_pretrained(device=device, dtype=dtype, verify=True)
    pose = FrozenViTPoseEstimator.from_pretrained(device=device, dtype=dtype, verify=True)

    prov_path = args.out_dir / "provenance.json"
    if not prov_path.exists():
        prov_path.write_text(
            json.dumps(
                {
                    "clip": enc.provenance.as_record(),
                    "detector": det.provenance.as_record(),
                    "pose": pose.provenance.as_record(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    pending = [v for v in shard_videos if not (args.out_dir / f"{v['video_id']}.npz").exists()]
    print(
        f"[CH2-PILOT s{args.shard}/{args.num_shards}] total={len(shard_videos)} pending={len(pending)} "
        f"device={device} dtype={dtype}",
        flush=True,
    )

    idx_path = args.out_dir / f"index_shard{args.shard}.jsonl"
    p2_agg = _empty_p2_counters()
    done_ok = 0

    with ThreadPoolExecutor(max_workers=1) as pool:
        def _submit_dl(v: dict[str, Any]) -> Future[Path]:
            url = f"{BUCKET}/{v['s3_key']}"
            dest = tmp_dir / f"{v['video_id']}.avi"
            return pool.submit(download_s3_video, url, dest, int(v.get("s3_size", 0)))

        nxt_fut: Future[Path] | None = _submit_dl(pending[0]) if pending else None
        for i, v in enumerate(pending):
            if (time.monotonic() - t0) / 60.0 >= args.max_minutes:
                print(f"[CH2-PILOT s{args.shard}] max_minutes reached at {i}/{len(pending)}", flush=True)
                break
            cur_fut = nxt_fut
            nxt_fut = _submit_dl(pending[i + 1]) if (i + 1) < len(pending) else None
            vid_path: Path | None = None
            t_vid = time.monotonic()
            try:
                assert cur_fut is not None
                vid_path = cur_fut.result()
                res = process_pilot_video(
                    v,
                    vid_path,
                    enc,
                    det,
                    pose,
                    args.out_dir,
                    device=device,
                    clip_batch=args.clip_batch,
                    pose_batch=args.pose_batch,
                    det_batch=args.det_batch,
                )
                if res.get("p2_det_eval") is not None:
                    _merge_p2_counters(p2_agg, res["p2_det_eval"])
                done_ok += 1
            except Exception as exc:  # noqa: BLE001
                res = {"vid": v["video_id"], "split": v["split"], "status": f"error:{type(exc).__name__}:{exc}"}
            finally:
                if vid_path is not None:
                    vid_path.unlink(missing_ok=True)
                gc.collect()
            res["elapsed_s"] = round(time.monotonic() - t_vid, 1)
            row_light = {k: val for k, val in res.items() if k != "p2_det_eval"}
            with idx_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row_light) + "\n")
            if (i + 1) % 5 == 0 or (i + 1) == len(pending):
                print(
                    f"[CH2-PILOT s{args.shard}] {i + 1}/{len(pending)} ok={done_ok} "
                    f"last={row_light.get('vid')} ({row_light.get('status')}, {row_light.get('elapsed_s')}s) "
                    f"total={(time.monotonic() - t0) / 60.0:.1f}m",
                    flush=True,
                )

    (args.out_dir / f"p2_det_eval_shard{args.shard}.json").write_text(
        json.dumps(p2_agg, indent=2), encoding="utf-8"
    )
    print(f"[CH2-PILOT s{args.shard}] DONE ok={done_ok}/{len(pending)} elapsed={(time.monotonic() - t0) / 60.0:.2f}m")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
