"""Stage 2 N0: fast single-pass extraction of full-frame, GT-crop, and D-FINE-crop CLIP ViT-L/14 features on MEVA.

Downloads one MEVA `.r13.avi` video at a time from the public Kitware S3 bucket, reads only the
needed event frames via `cv2.VideoCapture` seek+grab at full resolution (1920x1080), uploads each
small frame batch once to GPU, runs frozen D-FINE-M (Apache-2.0), slices 13%-padded square GT and
D-FINE crops directly on GPU (mathematically identical to `clip_encoder.preprocess_frames`), encodes
all 3 views with frozen CLIP ViT-L/14 (MIT), saves an atomic `<video_id>.npz`, and deletes the `.avi`.

  python -m scripts.extract_pt_meva_n0_features --events output/pt_n0/meva_n0_events.json.gz \
      --out-dir output/pt_n0/features --max-per-label 12
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import subprocess
import tempfile
import time
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from online_lvc_pt.infra.clip_encoder import (
    CLIP_MEAN,
    CLIP_STD,
    INPUT_SIZE,
    FrozenClipImageEncoder,
    preprocess_frames,
)
from online_lvc_pt.infra.detector_dfine import FrozenDFinePersonDetector
from online_lvc_pt.meva_crops import (
    DEFAULT_PAD_RATIO,
    box_iou,
    merge_recall_counts,
    size_bucket,
    square_padded_box,
    trajectory_features,
)
from scripts.fetch_meva_kf1_subset import BUCKET


def load_events_bundle(path: Path) -> dict[str, Any]:
    """Load `.json.gz` or plain `.json` twin (Kaggle may auto-decompress `.gz`)."""
    path = Path(path)
    plain = path.with_suffix("") if path.suffix == ".gz" else path
    if path.suffix == ".gz" and path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(plain.read_text(encoding="utf-8"))


def interleave_videos_by_split(videos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Interleave `validation` and `train` round-robin by camera so partial runs cover all cameras/splits."""
    by_sp_cam: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for v in sorted(videos, key=lambda x: x["video_id"]):
        by_sp_cam[v["split"]][v["camera"]].append(v)

    split_queues: dict[str, deque[dict[str, Any]]] = {}
    for sp, cam_map in by_sp_cam.items():
        cams = sorted(cam_map)
        q: deque[dict[str, Any]] = deque()
        idx = 0
        while True:
            added = False
            for c in cams:
                if idx < len(cam_map[c]):
                    q.append(cam_map[c][idx])
                    added = True
            if not added:
                break
            idx += 1
        split_queues[sp] = q

    out: list[dict[str, Any]] = []
    # Ratio: 1 validation video per 2 train videos (matches 278 : 649 split ratio).
    pattern = ["validation", "train", "train"] + [sp for sp in sorted(split_queues) if sp not in ("validation", "train")]
    while any(split_queues.values()):
        for sp in pattern:
            q = split_queues.get(sp)
            if q:
                out.append(q.popleft())
    return out


def cap_events_per_label(events: list[dict[str, Any]], max_per_label: int) -> list[dict[str, Any]]:
    """Deterministically cap repetitive labels per video (same balanced protocol as prepare_wide_fixed_camera)."""
    if max_per_label <= 0:
        return events
    by_lbl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in events:
        by_lbl[ev["label"]].append(ev)
    selected: list[dict[str, Any]] = []
    for lbl in sorted(by_lbl):
        rows = sorted(by_lbl[lbl], key=lambda e: (e["lo"], e["event_id"]))
        if len(rows) <= max_per_label:
            selected.extend(rows)
        else:
            picks = np.linspace(0, len(rows) - 1, max_per_label).round().astype(int).tolist()
            selected.extend(rows[i] for i in picks)
    selected.sort(key=lambda e: (e["lo"], e["event_id"]))
    return selected


def download_s3_video(url: str, dest: Path, expected_size: int) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "900", "-o", str(dest), url], check=True)
    if expected_size > 0 and dest.stat().st_size != expected_size:
        dest.unlink(missing_ok=True)
        raise OSError(f"size mismatch for {url}: {dest.stat().st_size} != {expected_size}")
    return dest


def read_selected_frames_cv2(
    video_path: Path, frame_indices: list[int]
) -> tuple[dict[int, np.ndarray], tuple[int, int]]:
    """Read only `frame_indices` via `cv2.VideoCapture` seek+grab (exact protocol of prepare_wide_fixed_camera)."""
    cap = cv2.VideoCapture(str(video_path))
    frames: dict[int, np.ndarray] = {}
    hw = (0, 0)
    try:
        cursor = -1
        for i in frame_indices:
            if cursor < 0 or i - cursor > 24:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, i):
                    continue
            else:
                for _ in range(i - cursor - 1):
                    cap.grab()
            ok, bgr = cap.read()
            cursor = i if ok else -1
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                hw = (int(rgb.shape[0]), int(rgb.shape[1]))
                frames[i] = rgb
    finally:
        cap.release()
    return frames, hw


def preprocess_square_crop_gpu(
    frame_chw_01: torch.Tensor,
    box: tuple[int, int, int, int],
    mean: torch.Tensor,
    std: torch.Tensor,
    size: int = INPUT_SIZE,
) -> torch.Tensor:
    """Slice square crop from GPU `[1, 3, H, W]` float32 in [0,1] -> `[1, 3, size, size]` CLIP-normalized."""
    x1, y1, x2, y2 = box
    crop = frame_chw_01[:, :, y1:y2, x1:x2]
    h, w = crop.shape[-2:]
    scale = size / min(h, w)
    nh, nw = max(size, round(h * scale)), max(size, round(w * scale))
    resized = F.interpolate(crop, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
    top, left = (nh - size) // 2, (nw - size) // 2
    cropped = resized[:, :, top:top + size, left:left + size]
    return (cropped - mean) / std


def _mean_norm_proj(proj_seq: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(proj_seq, axis=-1, keepdims=True)
    unit = proj_seq / np.maximum(norms, 1e-8)
    mean = unit.mean(axis=0)
    m_norm = float(np.linalg.norm(mean))
    if m_norm > 1e-8:
        mean = mean / m_norm
    return mean.astype(np.float16)


def _atomic_save_npz(path: Path, **arrays: Any) -> None:
    tmp = path.with_name(f"{path.stem}.tmp{os.getpid()}.npz")
    with tmp.open("wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def _match_frame_box(gt_box: list[float], dets: np.ndarray, iou_thresh: float) -> tuple[list[float] | None, float]:
    best_iou, best_box = 0.0, None
    for d in dets:
        ov = box_iou(gt_box, d)
        if ov > best_iou:
            best_iou, best_box = ov, [float(x) for x in d[:4]]
    return (best_box if (best_box is not None and best_iou >= iou_thresh) else None), best_iou


@torch.no_grad()
def _flush_clip_tensors(
    enc: FrozenClipImageEncoder,
    pix_list: list[torch.Tensor],
    slots: list[tuple[int, int]],
    cls_out: np.ndarray,
    proj_out: np.ndarray,
    clip_batch: int,
) -> None:
    if not pix_list:
        return
    for i in range(0, len(pix_list), clip_batch):
        batch = torch.cat(pix_list[i:i + clip_batch], dim=0)
        out = enc.encode(batch)
        cls_np = out["cls"].float().cpu().numpy()
        proj_np = out["proj"].float().cpu().numpy()
        for k, (ei, sj) in enumerate(slots[i:i + clip_batch]):
            cls_out[ei, sj] = cls_np[k].astype(np.float16)
            proj_out[ei, sj] = proj_np[k]
    pix_list.clear()
    slots.clear()


@torch.no_grad()
def process_video_entry(
    entry: dict[str, Any],
    video_path: Path,
    enc: FrozenClipImageEncoder,
    detector: FrozenDFinePersonDetector,
    out_dir: Path,
    device: str,
    clip_batch: int = 128,
    det_batch: int = 32,
    det_thresh: float = 0.25,
    iou_thresh: float = 0.3,
    pad_ratio: float = DEFAULT_PAD_RATIO,
    max_per_label: int = 12,
) -> dict[str, Any]:
    """Single-pass cv2 seek + GPU-resident cropping for full-frame, GT-crop, and D-FINE-crop CLIP features."""
    events = cap_events_per_label(entry["events"], max_per_label)
    if not events:
        return {"vid": entry["video_id"], "split": entry["split"], "status": "no_events", "events": 0}
    n_ev = len(events)
    n_f = len(events[0]["frame_indices"])

    # Quick chroma check on 3 frames before decoding all event frames.
    uniq_sorted = sorted({int(f) for ev in events for f in ev["frame_indices"]})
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
    full_proj_by_frame: dict[int, np.ndarray] = {}
    gt_cls_all = np.zeros((n_ev, n_f, 1024), dtype=np.float16)
    gt_proj_seq = np.zeros((n_ev, n_f, 768), dtype=np.float32)
    det_cls_all = np.zeros((n_ev, n_f, 1024), dtype=np.float16)
    det_proj_seq = np.zeros((n_ev, n_f, 768), dtype=np.float32)
    det_matched_all = np.zeros((n_ev, n_f), dtype=bool)
    det_boxes_all: list[list[list[float]]] = [[[0.0, 0.0, 0.0, 0.0]] * n_f for _ in range(n_ev)]
    recall_counts = {
        "total": 0, "hit_05": 0, "hit_03": 0,
        "small_total": 0, "small_hit_05": 0, "small_hit_03": 0,
        "medium_total": 0, "medium_hit_05": 0, "medium_hit_03": 0,
        "large_total": 0, "large_hit_05": 0, "large_hit_03": 0,
    }

    mean_t = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    gt_pix_buf: list[torch.Tensor] = []
    gt_slot_buf: list[tuple[int, int]] = []
    det_pix_buf: list[torch.Tensor] = []
    det_slot_buf: list[tuple[int, int]] = []

    # Process unique frames in small batches of `det_batch` so peak CPU/GPU RAM stays < 400 MB.
    cap = cv2.VideoCapture(str(video_path))
    try:
        cursor = -1
        for start in range(0, len(uniq_sorted), det_batch):
            batch_ids = uniq_sorted[start:start + det_batch]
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
                    got_ids.append(fid)
                    got_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if not got_rgb:
                continue

            stack_u8 = np.stack(got_rgb, axis=0)
            # 1. D-FINE-M person detection on this small batch
            det_list = detector.detect_persons(stack_u8, score_threshold=det_thresh, batch_size=det_batch)
            # 2. Full-frame CLIP encoding on this small batch
            full_pix = preprocess_frames(stack_u8, device=device)
            full_out = enc.encode(full_pix)
            fcls_np = full_out["cls"].float().cpu().numpy()
            fproj_np = full_out["proj"].float().cpu().numpy()
            # 3. Upload 1080p batch ONCE to GPU and slice all GT + D-FINE crops directly on GPU
            frames_gpu = torch.from_numpy(stack_u8).to(device).permute(0, 3, 1, 2).float() / 255.0

            for bi, fid in enumerate(got_ids):
                full_cls_by_frame[fid] = fcls_np[bi].astype(np.float16)
                full_proj_by_frame[fid] = fproj_np[bi]
                frame_1 = frames_gpu[bi:bi + 1]
                dets_b = det_list[bi][0]
                for ei, sj in frame_to_slots[fid]:
                    gt_b = events[ei]["gt_frame_boxes"][sj]
                    gt_sq = square_padded_box(gt_b, width, height, pad_ratio=pad_ratio)
                    gt_pix_buf.append(preprocess_square_crop_gpu(frame_1, gt_sq, mean_t, std_t))
                    gt_slot_buf.append((ei, sj))

                    matched_b, ov = _match_frame_box(gt_b, dets_b, iou_thresh)
                    bkt = size_bucket(gt_b)
                    recall_counts["total"] += 1
                    recall_counts[f"{bkt}_total"] += 1
                    if ov >= 0.5:
                        recall_counts["hit_05"] += 1
                        recall_counts[f"{bkt}_hit_05"] += 1
                    if ov >= 0.3:
                        recall_counts["hit_03"] += 1
                        recall_counts[f"{bkt}_hit_03"] += 1

                    if matched_b is not None:
                        det_matched_all[ei, sj] = True
                        det_boxes_all[ei][sj] = matched_b
                        det_sq = square_padded_box(matched_b, width, height, pad_ratio=pad_ratio)
                        det_pix_buf.append(preprocess_square_crop_gpu(frame_1, det_sq, mean_t, std_t))
                        det_slot_buf.append((ei, sj))

            if len(gt_pix_buf) >= clip_batch:
                _flush_clip_tensors(enc, gt_pix_buf, gt_slot_buf, gt_cls_all, gt_proj_seq, clip_batch)
            if len(det_pix_buf) >= clip_batch:
                _flush_clip_tensors(enc, det_pix_buf, det_slot_buf, det_cls_all, det_proj_seq, clip_batch)
            del frames_gpu, full_pix, full_out
    finally:
        cap.release()

    _flush_clip_tensors(enc, gt_pix_buf, gt_slot_buf, gt_cls_all, gt_proj_seq, clip_batch)
    _flush_clip_tensors(enc, det_pix_buf, det_slot_buf, det_cls_all, det_proj_seq, clip_batch)

    valid_indices = [
        ei for ei, ev in enumerate(events) if all(int(f) in full_cls_by_frame for f in ev["frame_indices"])
    ]
    if not valid_indices:
        raise ValueError(f"no events had all sampled frames decoded in {entry['video_id']}")

    n_valid = len(valid_indices)
    full_cls = np.zeros((n_valid, n_f, 1024), dtype=np.float16)
    full_proj = np.zeros((n_valid, 768), dtype=np.float16)
    gt_cls = np.zeros((n_valid, n_f, 1024), dtype=np.float16)
    gt_proj = np.zeros((n_valid, 768), dtype=np.float16)
    det_cls = np.zeros((n_valid, n_f, 1024), dtype=np.float16)
    det_proj = np.zeros((n_valid, 768), dtype=np.float16)
    gt_traj = np.zeros((n_valid, n_f, 8), dtype=np.float32)
    det_traj = np.zeros((n_valid, n_f, 8), dtype=np.float32)
    event_matched = np.zeros((n_valid,), dtype=bool)
    det_matched_frames = np.zeros((n_valid, n_f), dtype=bool)
    ev_meta: list[dict[str, Any]] = []

    for vi, ei in enumerate(valid_indices):
        ev = events[ei]
        fids = [int(f) for f in ev["frame_indices"]]
        full_cls[vi] = np.stack([full_cls_by_frame[f] for f in fids], axis=0)
        fproj_ev = np.stack([full_proj_by_frame[f] for f in fids], axis=0)
        full_proj[vi] = _mean_norm_proj(fproj_ev)
        gt_cls[vi] = gt_cls_all[ei]
        gt_proj[vi] = _mean_norm_proj(gt_proj_seq[ei])
        gt_traj[vi] = trajectory_features(ev["gt_frame_boxes"], width, height)

        m_mask = det_matched_all[ei]
        det_matched_frames[vi] = m_mask
        has_any = bool(m_mask.any())
        event_matched[vi] = has_any
        if has_any:
            # Strictly causal forward-fill: step j uses ONLY detections from s <= j (never future s > j).
            # Before the first matched frame, fall back to full_cls[j] and zero box so causality holds strictly.
            dproj_ev = np.zeros((n_f, 768), dtype=np.float32)
            filled_boxes = [[0.0, 0.0, 0.0, 0.0] for _ in range(n_f)]
            last_s = -1
            for j in range(n_f):
                if m_mask[j]:
                    last_s = j
                    det_cls[vi, j] = det_cls_all[ei, j]
                    dproj_ev[j] = det_proj_seq[ei, j]
                    filled_boxes[j] = det_boxes_all[ei][j]
                elif last_s >= 0:
                    det_cls[vi, j] = det_cls_all[ei, last_s]
                    dproj_ev[j] = det_proj_seq[ei, last_s]
                    filled_boxes[j] = det_boxes_all[ei][last_s]
                else:
                    det_cls[vi, j] = full_cls[vi, j]
                    dproj_ev[j] = fproj_ev[j]
            det_proj[vi] = _mean_norm_proj(dproj_ev)
            tr = trajectory_features(filled_boxes, width, height)
            for j in range(1, n_f):
                if tr[j - 1, 2] <= 1e-4 or tr[j - 1, 3] <= 1e-4 or tr[j, 2] <= 1e-4 or tr[j, 3] <= 1e-4:
                    tr[j, 4:8] = 0.0
            det_traj[vi] = tr
        else:
            det_cls[vi] = full_cls[vi]
            det_proj[vi] = full_proj[vi]
            det_traj[vi] = np.zeros((n_f, 8), dtype=np.float32)

        ev_meta.append({
            "event_id": ev["event_id"],
            "label": ev["label"],
            "lo": ev["lo"],
            "hi": ev["hi"],
            "n_person_actors": ev.get("n_person_actors", 1),
            "event_matched": has_any,
        })

    recall_agg = merge_recall_counts([recall_counts])
    meta = {
        "video_id": entry["video_id"],
        "split": entry["split"],
        "camera": entry["camera"],
        "location": entry["location"],
        "day": entry["day"],
        "frame_hw": [height, width],
        "pad_ratio": pad_ratio,
        "crop_mode": "per_frame_causal_square_13pct",
        "det_thresh": det_thresh,
        "iou_thresh": iou_thresh,
        "recall": recall_agg,
        "events": ev_meta,
    }
    _atomic_save_npz(
        out_dir / f"{entry['video_id']}.npz",
        full_cls=full_cls,
        full_proj=full_proj,
        gt_cls=gt_cls,
        gt_proj=gt_proj,
        det_cls=det_cls,
        det_proj=det_proj,
        gt_traj=gt_traj,
        det_traj=det_traj,
        event_matched=event_matched,
        det_matched_frames=det_matched_frames,
        meta_json=np.array(json.dumps(meta)),
    )
    n_unique = len(full_cls_by_frame)
    gc.collect()
    return {
        "vid": entry["video_id"],
        "split": entry["split"],
        "status": "ok",
        "events": n_valid,
        "unique_frames": n_unique,
        "events_matched": int(event_matched.sum()),
        "recall_counts": recall_agg["counts"],
    }


def _download_job(entry: dict[str, Any], tmp_dir: Path) -> tuple[dict[str, Any], Path | Exception]:
    dest = tmp_dir / f"{entry['video_id']}.avi"
    try:
        return entry, download_s3_video(f"{BUCKET}/{entry['s3_key']}", dest, int(entry.get("s3_size", 0)))
    except Exception as exc:  # noqa: BLE001
        dest.unlink(missing_ok=True)
        return entry, exc


def run(args: argparse.Namespace) -> dict[str, int]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_events_bundle(Path(args.events))
    wanted = set(args.splits) if args.splits else set(bundle["splits"])
    videos = interleave_videos_by_split([v for v in bundle["videos"] if v["split"] in wanted])
    videos = videos[args.shard::args.num_shards]
    if args.limit:
        videos = videos[:args.limit]
    todo = [v for v in videos if not (out_dir / f"{v['video_id']}.npz").exists()]

    enc = FrozenClipImageEncoder.from_pretrained(device=args.device, verify=not args.skip_sha_check)
    detector = FrozenDFinePersonDetector.from_pretrained(device=args.device, verify=not args.skip_sha_check)
    prov_tmp = out_dir / f"provenance.tmp{os.getpid()}.json"
    prov_tmp.write_text(
        json.dumps({"clip": enc.describe(), "detector": detector.describe(), "pad_ratio": DEFAULT_PAD_RATIO}, indent=1),
        encoding="utf-8",
    )
    os.replace(prov_tmp, out_dir / "provenance.json")

    counts = {"done": 0, "skipped_ir": 0, "error": 0, "events": 0}
    t0 = time.monotonic()
    if args.tmp_dir:
        Path(args.tmp_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.tmp_dir) as tmp, \
            ThreadPoolExecutor(max_workers=args.download_workers) as pool, \
            (out_dir / f"index_shard{args.shard}.jsonl").open("a", encoding="utf-8") as index_fh:
        tmp_path = Path(tmp)
        pending: deque[Future] = deque()
        q = iter(todo)
        for entry in q:
            pending.append(pool.submit(_download_job, entry, tmp_path))
            if len(pending) >= args.prefetch:
                break
        while pending:
            if args.max_minutes and (time.monotonic() - t0) / 60.0 > args.max_minutes:
                counts["stopped_for_time"] = 1
                print(f"[N0] shard {args.shard}: time budget reached, stopping (resumable)", flush=True)
                break
            entry, dl_res = pending.popleft().result()
            nxt = next(q, None)
            if nxt is not None:
                pending.append(pool.submit(_download_job, nxt, tmp_path))
            if isinstance(dl_res, Exception):
                counts["error"] += 1
                row = {"vid": entry["video_id"], "split": entry["split"], "status": "download_error",
                       "error": f"{type(dl_res).__name__}: {str(dl_res)[:200]}"}
                index_fh.write(json.dumps(row) + "\n")
                index_fh.flush()
                continue
            try:
                row = process_video_entry(
                    entry, dl_res, enc, detector, out_dir, args.device,
                    clip_batch=args.clip_batch, det_batch=args.det_batch,
                    det_thresh=args.det_thresh, iou_thresh=args.iou_thresh,
                    max_per_label=args.max_per_label,
                )
                if row["status"] == "ok":
                    counts["done"] += 1
                    counts["events"] += int(row["events"])
                else:
                    counts["skipped_ir"] += 1
            except Exception as exc:  # noqa: BLE001
                counts["error"] += 1
                row = {"vid": entry["video_id"], "split": entry["split"], "status": "error",
                       "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
            finally:
                dl_res.unlink(missing_ok=True)
            index_fh.write(json.dumps(row) + "\n")
            index_fh.flush()
            done_total = counts["done"] + counts["skipped_ir"] + counts["error"]
            if args.report_every and done_total % args.report_every == 0:
                mins = max(0.01, (time.monotonic() - t0) / 60.0)
                print(
                    f"[N0] shard {args.shard}: {done_total}/{len(todo)} videos "
                    f"(ok={counts['done']}, ir={counts['skipped_ir']}, err={counts['error']}, "
                    f"events={counts['events']}, {done_total / mins:.1f} vid/min)",
                    flush=True,
                )
        for fut in pending:
            _, res = fut.result()
            if isinstance(res, Path):
                res.unlink(missing_ok=True)
    counts["seconds"] = round(time.monotonic() - t0)
    print(f"[N0] shard {args.shard} finished: {counts}", flush=True)
    return counts


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--clip-batch", type=int, default=128)
    ap.add_argument("--det-batch", type=int, default=32)
    ap.add_argument("--det-thresh", type=float, default=0.25)
    ap.add_argument("--iou-thresh", type=float, default=0.3)
    ap.add_argument("--max-per-label", type=int, default=12)
    ap.add_argument("--download-workers", type=int, default=4)
    ap.add_argument("--prefetch", type=int, default=6)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--report-every", type=int, default=25)
    ap.add_argument("--tmp-dir", type=Path, default=None)
    ap.add_argument("--skip-sha-check", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    counts = run(build_arg_parser().parse_args(argv))
    return 2 if counts.get("stopped_for_time") or counts.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
