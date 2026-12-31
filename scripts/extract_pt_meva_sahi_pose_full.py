"""Lean full MEVA split-v3 single-pass extractor: SAHI 2x2 (tight-only) + Apache-2.0 ViTPose+ Small.

Designed from the Chặng 2 MEVA Dev Pilot winner (`A2b_sahi_tight_pose`: +5.93% Top-1 CI95 [+1.48, +9.07],
rejecting 2.5x dual-crop on wide-angle MEVA CCTV).

Each video is processed strictly independently with 100% frozen pretrained models (CLIP ViT-L/14,
D-FINE-M COCO, ViTPose+ Small Apache-2.0) and deleted immediately after atomic `.npz` save:
  - Batched 5-view D-FINE-M returning BOTH `std` (view 0) and `sahi` (5-view NMS) boxes/scores.
  - Records actor-event Recall@0.5/0.3 by size bucket (`small/medium/large`) for BOTH `std` and `sahi`.
  - Encodes ONLY `sahi_tight` (`pad=0.13`) CLIP CLS, `sahi_pose` (51-dim COCO-17), `full_cls` fallback,
    `sahi_traj`, `sahi_matched`, `sahi_scores` (enabling local dev threshold ablation without re-extraction),
    and `gt_traj`.
  - Saves `train`/`validation` into `--trainval-dir` and `test_new_camera` into `--test-dir`
    (physically separated directories so dev training can never touch test).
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
from online_lvc_pt.infra.detector_dfine import FrozenDFinePersonDetector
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
from scripts.extract_pt_ch2_meva_pilot import (
    _flush_clip_buf,
    _flush_pose_buf,
    detect_std_and_sahi_batch,
)
from scripts.extract_pt_meva_n0_features import (
    _atomic_save_npz,
    cap_events_per_label,
    download_s3_video,
    interleave_videos_by_split,
    load_events_bundle,
    preprocess_square_crop_gpu,
    read_selected_frames_cv2,
)
from scripts.fetch_meva_kf1_subset import BUCKET


def _empty_actor_recall() -> dict[str, int]:
    return {
        "total": 0,
        "hit_05": 0,
        "hit_03": 0,
        "small_total": 0,
        "small_hit_05": 0,
        "small_hit_03": 0,
        "medium_total": 0,
        "medium_hit_05": 0,
        "medium_hit_03": 0,
        "large_total": 0,
        "large_hit_05": 0,
        "large_hit_03": 0,
    }


def _match_box_with_score(
    gt_box: list[float],
    det_boxes: np.ndarray,
    det_scores: np.ndarray,
    iou_thresh: float,
) -> tuple[list[float] | None, float, float]:
    best_iou = 0.0
    best_idx = -1
    for i, d in enumerate(det_boxes):
        ov = box_iou(gt_box, d)
        if ov > best_iou:
            best_iou = ov
            best_idx = i
    if best_idx >= 0 and best_iou >= iou_thresh:
        return [float(x) for x in det_boxes[best_idx][:4]], best_iou, float(det_scores[best_idx])
    return None, best_iou, 0.0


def _update_actor_recall(counts: dict[str, int], gt_box: list[float], best_iou: float) -> None:
    bkt = size_bucket(gt_box)
    counts["total"] += 1
    counts[f"{bkt}_total"] += 1
    if best_iou >= 0.5:
        counts["hit_05"] += 1
        counts[f"{bkt}_hit_05"] += 1
    if best_iou >= 0.3:
        counts["hit_03"] += 1
        counts[f"{bkt}_hit_03"] += 1


@torch.no_grad()
def process_full_video(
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
    max_per_label: int = 12,
) -> dict[str, Any]:
    events = cap_events_per_label(entry["events"], max_per_label)
    if not events:
        return {"vid": entry["video_id"], "split": entry["split"], "status": "no_events", "events": 0}
    n_ev = len(events)
    n_f = len(events[0]["frame_indices"])
    uniq_sorted = sorted({int(f) for ev in events for f in ev["frame_indices"]})

    # Fast 3-frame IR/chroma check matching N0 protocol
    sample_pos = sorted({uniq_sorted[0], uniq_sorted[len(uniq_sorted) // 2], uniq_sorted[-1]})
    sample_map, (height, width) = read_selected_frames_cv2(video_path, sample_pos)
    if not sample_map or height <= 0 or width <= 0:
        raise ValueError(f"no frames decoded from {video_path}")
    chroma = max(float(np.ptp(f.astype(np.int16), axis=2).mean()) for f in sample_map.values())
    if chroma < 1.5:
        return {"vid": entry["video_id"], "split": entry["split"], "status": "skipped_ir", "events": 0}

    frame_to_slots: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for ei, ev in enumerate(events):
        for sj, fid in enumerate(ev["frame_indices"]):
            frame_to_slots[int(fid)].append((ei, sj))

    full_cls_by_frame: dict[int, np.ndarray] = {}
    sahi_tight = np.zeros((n_ev, n_f, 1024), dtype=np.float16)
    sahi_pose = np.zeros((n_ev, n_f, POSE_RAW_DIM), dtype=np.float16)
    sahi_matched = np.zeros((n_ev, n_f), dtype=bool)
    sahi_scores = np.zeros((n_ev, n_f), dtype=np.float16)
    sahi_boxes: list[list[list[float]]] = [[[0.0, 0.0, 0.0, 0.0]] * n_f for _ in range(n_ev)]
    std_matched = np.zeros((n_ev, n_f), dtype=bool)
    rec_std = _empty_actor_recall()
    rec_sahi = _empty_actor_recall()

    clip_mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    clip_std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    pose_mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    pose_std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    clip_pix_buf: list[torch.Tensor] = []
    clip_slot_buf: list[tuple[np.ndarray, int, int]] = []
    pose_pix_buf: list[torch.Tensor] = []
    pose_slot_buf: list[tuple[np.ndarray, int, int]] = []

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

                for ei, sj in frame_to_slots[fid]:
                    gt_b = events[ei]["gt_frame_boxes"][sj]
                    m_std, ov_std, _ = _match_box_with_score(gt_b, std_b_arr, std_s_arr, iou_thresh)
                    _update_actor_recall(rec_std, gt_b, ov_std)
                    if m_std is not None:
                        std_matched[ei, sj] = True

                    m_sahi, ov_sahi, sc_sahi = _match_box_with_score(gt_b, sahi_b_arr, sahi_s_arr, iou_thresh)
                    _update_actor_recall(rec_sahi, gt_b, ov_sahi)
                    if m_sahi is not None:
                        sahi_matched[ei, sj] = True
                        sahi_scores[ei, sj] = np.float16(sc_sahi)
                        sahi_boxes[ei][sj] = m_sahi
                        tsq = square_padded_box(m_sahi, width, height, pad_ratio=DEFAULT_PAD_RATIO)
                        clip_pix_buf.append(preprocess_square_crop_gpu(frame_1, tsq, clip_mean, clip_std))
                        clip_slot_buf.append((sahi_tight, ei, sj))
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

    valid_idx = [ei for ei, ev in enumerate(events) if all(int(f) in full_cls_by_frame for f in ev["frame_indices"])]
    if not valid_idx:
        raise ValueError(f"no events decoded completely for {entry['video_id']}")

    nv = len(valid_idx)
    full_cls_v = np.zeros((nv, n_f, 1024), dtype=np.float16)
    gt_traj_v = np.zeros((nv, n_f, 8), dtype=np.float32)
    sahi_traj_v = np.zeros((nv, n_f, 8), dtype=np.float32)
    ev_meta: list[dict[str, Any]] = []

    for vi, ei in enumerate(valid_idx):
        ev = events[ei]
        fids = [int(f) for f in ev["frame_indices"]]
        full_cls_v[vi] = np.stack([full_cls_by_frame[f] for f in fids], axis=0)
        gt_traj_v[vi] = trajectory_features(ev["gt_frame_boxes"], width, height)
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
        "recall_std": rec_std,
        "recall_sahi": rec_sahi,
        "events": ev_meta,
    }
    _atomic_save_npz(
        out_dir / f"{entry['video_id']}.npz",
        full_cls=full_cls_v,
        sahi_tight=sahi_tight[idx_arr],
        sahi_pose=sahi_pose[idx_arr],
        sahi_traj=sahi_traj_v,
        sahi_matched=sahi_matched[idx_arr],
        sahi_scores=sahi_scores[idx_arr],
        std_matched=std_matched[idx_arr],
        gt_traj=gt_traj_v,
        meta_json=np.array(json.dumps(meta)),
    )
    return {
        "vid": entry["video_id"],
        "split": entry["split"],
        "camera": entry["camera"],
        "status": "ok",
        "events": nv,
        "frames": len(uniq_sorted),
        "std_match_rate": round(float(std_matched[idx_arr].mean()), 4),
        "sahi_match_rate": round(float(sahi_matched[idx_arr].mean()), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trainval-events", type=Path, required=True)
    ap.add_argument("--test-events", type=Path, required=True)
    ap.add_argument("--trainval-dir", type=Path, required=True)
    ap.add_argument("--test-dir", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-minutes", type=float, default=600.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tmp-dir", type=Path, default=None)
    ap.add_argument("--clip-batch", type=int, default=128)
    ap.add_argument("--pose-batch", type=int, default=64)
    ap.add_argument("--det-batch", type=int, default=6)
    ap.add_argument("--max-per-label", type=int, default=12)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.trainval_dir.mkdir(parents=True, exist_ok=True)
    args.test_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.tmp_dir or Path(tempfile.mkdtemp(prefix="meva_full_sp_"))
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Order: test_new_camera first (291 videos, ~1.3h), then interleaved val+train (927 videos, ~4.0h)
    test_vids = sorted(load_events_bundle(args.test_events)["videos"], key=lambda x: (x["camera"], x["video_id"]))
    tv_vids = interleave_videos_by_split(load_events_bundle(args.trainval_events)["videos"])
    all_vids = test_vids + tv_vids
    shard_videos = [v for i, v in enumerate(all_vids) if i % args.num_shards == args.shard]
    if args.limit > 0:
        shard_videos = shard_videos[: args.limit]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    enc = FrozenClipImageEncoder.from_pretrained(device=device, dtype=dtype, verify=True)
    det = FrozenDFinePersonDetector.from_pretrained(device=device, dtype=dtype, verify=True)
    pose = FrozenViTPoseEstimator.from_pretrained(device=device, dtype=dtype, verify=True)

    prov = {
        "clip": enc.provenance.as_record(),
        "detector": det.provenance.as_record(),
        "pose": pose.provenance.as_record(),
        "config": {"sahi_2x2": True, "dual_crop": False, "pad_ratio": DEFAULT_PAD_RATIO, "det_thresh": 0.25},
    }
    for d in (args.trainval_dir, args.test_dir):
        p = d / "provenance.json"
        if not p.exists():
            p.write_text(json.dumps(prov, indent=2), encoding="utf-8")

    def _out_dir_for(v: dict[str, Any]) -> Path:
        return args.test_dir if v["split"] == "test_new_camera" else args.trainval_dir

    pending = [v for v in shard_videos if not (_out_dir_for(v) / f"{v['video_id']}.npz").exists()]
    print(
        f"[MEVA-FULL-SP s{args.shard}/{args.num_shards}] total={len(shard_videos)} pending={len(pending)} "
        f"device={device} dtype={dtype}",
        flush=True,
    )

    idx_path = args.trainval_dir / f"index_shard{args.shard}.jsonl"
    done_ok = 0
    skipped_ir = 0

    with ThreadPoolExecutor(max_workers=1) as pool:
        def _submit_dl(v: dict[str, Any]) -> Future[Path]:
            url = f"{BUCKET}/{v['s3_key']}"
            dest = tmp_dir / f"{v['video_id']}.avi"
            return pool.submit(download_s3_video, url, dest, int(v.get("s3_size", 0)))

        nxt_fut: Future[Path] | None = _submit_dl(pending[0]) if pending else None
        for i, v in enumerate(pending):
            if (time.monotonic() - t0) / 60.0 >= args.max_minutes:
                print(f"[MEVA-FULL-SP s{args.shard}] max_minutes reached at {i}/{len(pending)}", flush=True)
                break
            cur_fut = nxt_fut
            nxt_fut = _submit_dl(pending[i + 1]) if (i + 1) < len(pending) else None
            vid_path: Path | None = None
            t_vid = time.monotonic()
            try:
                assert cur_fut is not None
                vid_path = cur_fut.result()
                res = process_full_video(
                    v,
                    vid_path,
                    enc,
                    det,
                    pose,
                    _out_dir_for(v),
                    device=device,
                    clip_batch=args.clip_batch,
                    pose_batch=args.pose_batch,
                    det_batch=args.det_batch,
                    max_per_label=args.max_per_label,
                )
                if res["status"] == "ok":
                    done_ok += 1
                elif res["status"] == "skipped_ir":
                    skipped_ir += 1
            except Exception as exc:  # noqa: BLE001
                res = {"vid": v["video_id"], "split": v["split"], "status": f"error:{type(exc).__name__}:{exc}"}
            finally:
                if vid_path is not None:
                    vid_path.unlink(missing_ok=True)
                gc.collect()
            res["elapsed_s"] = round(time.monotonic() - t_vid, 1)
            with idx_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(res) + "\n")
            if (i + 1) % 20 == 0 or (i + 1) == len(pending):
                print(
                    f"[MEVA-FULL-SP s{args.shard}] {i + 1}/{len(pending)} ok={done_ok} ir={skipped_ir} "
                    f"last={res.get('vid')}({res.get('split')},{res.get('status')},{res.get('elapsed_s')}s) "
                    f"elapsed={(time.monotonic() - t0) / 60.0:.1f}m",
                    flush=True,
                )

    print(
        f"[MEVA-FULL-SP s{args.shard}] DONE ok={done_ok} ir={skipped_ir} "
        f"elapsed={(time.monotonic() - t0) / 60.0:.2f}m",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
