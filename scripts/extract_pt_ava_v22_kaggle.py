"""Package 2 (Kaggle 2x T4, 0 CU): Dual-Purpose `AVA v2.2` Extractor.

Extracts from official CVDF AWS S3 (`https://s3.amazonaws.com/ava-dataset/trainval/<file>`):
  1. Per-movie strictly causal 1-Hz features (`frame_cls`, GT-box `tight_cls`, `ctx_cls`, `pose_raw`,
     `box_norm`, `entity_id`, `labels_60`) for ALL `235` Train + `64` Val official AVA v2.2 movies.
  2. For ALL `64` official Val movies (`run_dfine_det=True`): end-to-end Apache-2.0 `D-FINE-M` detected
     person boxes (`score >= 0.25`) + their `tight_cls`, `ctx_cls`, `pose_raw` -> enables official
     zero-GT-box `AVA v2.2` 60-class `frame-mAP@0.5` evaluation!
  3. Stratified `N4-v5` indoor/everyday person tubes (`T=8`, 1 Hz causal) with `448x448` 2x2 green-box
     storyboards (`ava_v5_strips_shard{S}.zip`) + `tight/ctx/pose/traj/coco_nearby` for `Qwen3-VL-32B` labeling.

Uses 2x T4 worker processes (`CUDA_VISIBLE_DEVICES=0/1`), `ffmpeg` direct HTTP range seek (with automatic
download-decode-delete fallback), batched FP16 CLIP/ViTPose/D-FINE, and graceful 9h watchdog.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

INPUT = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
WORK = Path("/kaggle/tmp/pbl6_ava_v22") if Path("/kaggle/tmp").is_dir() else Path("/tmp/pbl6_ava_v22")
S3_TRAINVAL = "https://s3.amazonaws.com/ava-dataset/trainval"
MAX_MINUTES = 520  # graceful stop before 12h Kaggle cap


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def find_file(root: Path, name: str) -> Path | None:
    for dp, _dns, fns in os.walk(root, followlinks=True):
        if name in fns:
            return Path(dp) / name
    return None


def gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False).stdout
        return max(1, sum(1 for ln in out.splitlines() if ln.startswith("GPU ")))
    except FileNotFoundError:
        return 1


def ensure_deps() -> None:
    need = []
    try:
        from transformers import (  # noqa: F401
            DFineForObjectDetection,
            VitPoseForPoseEstimation,
        )
    except ImportError:
        need.extend(["transformers>=4.57.0", "accelerate"])
    try:
        import open_clip  # noqa: F401
    except ImportError:
        need.append("open_clip_torch")
    if need:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *need], check=True)


def decode_ava_1hz_frames(s3_file: str, dst_dir: Path) -> dict[int, Path]:
    """Decode strictly 1-Hz frames for `t in [899, 1800]` via S3 HTTP range seek with download fallback."""
    url = f"{S3_TRAINVAL}/{s3_file}"
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    out_pat = str(dst_dir / "%04d.jpg")

    def _run_ff(src: str, is_http: bool) -> dict[int, Path]:
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
        if is_http:
            cmd.extend(["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"])
        cmd.extend(
            [
                "-ss",
                "899",
                "-i",
                src,
                "-t",
                "902",
                "-vf",
                "fps=1,scale=-2:480",
                "-q:v",
                "3",
                "-start_number",
                "899",
                out_pat,
            ]
        )
        subprocess.run(cmd, capture_output=True, timeout=240, check=False)
        res: dict[int, Path] = {}
        for p in sorted(dst_dir.glob("*.jpg")):
            try:
                res[int(p.stem)] = p
            except ValueError:
                pass
        return res

    frames = _run_ff(url, is_http=True)
    if len(frames) >= 750:
        return frames

    # Fallback: download movie locally, decode, and immediately unlink raw movie
    shutil.rmtree(dst_dir, ignore_errors=True)
    dst_dir.mkdir(parents=True, exist_ok=True)
    tmp_vid = dst_dir.parent / f"raw_{s3_file}"
    try:
        urllib.request.urlretrieve(url, tmp_vid)
        frames = _run_ff(str(tmp_vid), is_http=False)
    except Exception as exc:  # noqa: BLE001
        log(f"[DL-ERR] {s3_file}: {exc}")
        frames = {}
    finally:
        if tmp_vid.exists():
            tmp_vid.unlink(missing_ok=True)
    return frames


def run_worker(plan_path: Path, code_root: Path, gpu_rank: int, num_gpus: int, out_prefix: Path) -> None:
    sys.path.insert(0, str(code_root))
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F

    from online_lvc_pt.infra.clip_encoder import (
        CLIP_MEAN,
        CLIP_STD,
        FrozenClipImageEncoder,
    )
    from online_lvc_pt.infra.clip_encoder import INPUT_SIZE as CLIP_SIZE
    from online_lvc_pt.infra.detector_dfine import FrozenDFinePersonDetector
    from online_lvc_pt.infra.pose_vitpose import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        FrozenViTPoseEstimator,
        preprocess_pose_crop_gpu,
    )
    from online_lvc_pt.infra.tracker_causal import zone_from_box
    from online_lvc_pt.meva_crops import (
        DEFAULT_PAD_RATIO,
        box_iou,
        square_padded_box,
        trajectory_features,
    )

    if plan_path.suffix == ".gz":
        with gzip.open(plan_path, "rt", encoding="utf-8") as fh:
            plan = json.load(fh)
    else:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))

    classes_60: list[int] = [int(c) for c in plan["classes_60"]]
    cid_to_pos = {c: i for i, c in enumerate(classes_60)}
    movies = plan["movies"][gpu_rank::num_gpus]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    ctx_pad = 1.5

    clip_enc = FrozenClipImageEncoder.from_pretrained(device=device, dtype=dtype, verify=True)
    pose_est = FrozenViTPoseEstimator.from_pretrained(device=device, dtype=dtype, verify=True)
    detector = FrozenDFinePersonDetector.from_pretrained(device=device, dtype=dtype, verify=True)

    c_mean = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    c_std = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    p_mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    p_std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    def _prep_clip_crop(fr_t: torch.Tensor, box: tuple[int, int, int, int]) -> torch.Tensor:
        x1, y1, x2, y2 = box
        crop = fr_t[:, :, y1:y2, x1:x2]
        h, w = crop.shape[-2:]
        sc = CLIP_SIZE / max(1, min(h, w))
        nh, nw = max(CLIP_SIZE, round(h * sc)), max(CLIP_SIZE, round(w * sc))
        res = F.interpolate(crop, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
        top, left = (nh - CLIP_SIZE) // 2, (nw - CLIP_SIZE) // 2
        return (res[:, :, top : top + CLIP_SIZE, left : left + CLIP_SIZE] - c_mean) / c_std

    def _prep_clip_full(fr_t: torch.Tensor) -> torch.Tensor:
        h, w = fr_t.shape[-2:]
        sc = CLIP_SIZE / max(1, min(h, w))
        nh, nw = max(CLIP_SIZE, round(h * sc)), max(CLIP_SIZE, round(w * sc))
        res = F.interpolate(fr_t, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
        top, left = (nh - CLIP_SIZE) // 2, (nw - CLIP_SIZE) // 2
        return (res[:, :, top : top + CLIP_SIZE, left : left + CLIP_SIZE] - c_mean) / c_std

    def _flush_clip(buf: list[torch.Tensor], out_chunks: list[np.ndarray]) -> None:
        if not buf:
            return
        with torch.no_grad():
            pix = torch.cat(buf, dim=0)
            out_chunks.append(clip_enc.encode(pix)["cls"].to(torch.float16).cpu().numpy())
        buf.clear()

    def _flush_pose(buf: list[torch.Tensor], out_chunks: list[np.ndarray]) -> None:
        if not buf:
            return
        with torch.no_grad():
            pix = torch.cat(buf, dim=0).to(dtype=dtype)
            out_chunks.append(pose_est.encode_crops(pix).to(torch.float16).cpu().numpy())
        buf.clear()

    def _concat_f16(chunks: list[np.ndarray], dim: int) -> np.ndarray:
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, dim), dtype=np.float16)

    def _render_strip(frames_rgb: list[np.ndarray], boxes: list[list[float]], tile: int = 224) -> bytes:
        tiles = []
        for k, pi in enumerate((0, 2, 5, 7)):
            rgb, box = frames_rgb[pi], boxes[pi]
            hh, ww = rgb.shape[:2]
            cx1, cy1, cx2, cy2 = square_padded_box(box, ww, hh, pad_ratio=ctx_pad)
            crop = rgb[cy1:cy2, cx1:cx2]
            ch, cw = max(1, crop.shape[0]), max(1, crop.shape[1])
            im = cv2.resize(crop, (tile, tile), interpolation=cv2.INTER_AREA)
            sx, sy = tile / float(cw), tile / float(ch)
            tx1 = max(0, min(tile - 1, round((box[0] - cx1) * sx)))
            ty1 = max(0, min(tile - 1, round((box[1] - cy1) * sy)))
            tx2 = max(1, min(tile - 1, round((box[2] - cx1) * sx)))
            ty2 = max(1, min(tile - 1, round((box[3] - cy1) * sy)))
            bgr = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
            cv2.rectangle(bgr, (tx1, ty1), (tx2, ty2), (40, 235, 70), 2)
            cv2.rectangle(bgr, (4, 4), (28, 26), (15, 15, 15), -1)
            cv2.putText(bgr, str(k + 1), (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(bgr)
        grid = np.concatenate([np.concatenate([tiles[0], tiles[1]], axis=1), np.concatenate([tiles[2], tiles[3]], axis=1)], axis=0)
        ok_j, buf_j = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        return buf_j.tobytes() if ok_j else b""

    tar_path = out_prefix.with_name(out_prefix.name + f"_feats_g{gpu_rank}.tar")
    strips_zip_path = out_prefix.with_name(out_prefix.name + f"_strips_g{gpu_rank}.zip")
    tube_npz_path = out_prefix.with_name(out_prefix.name + f"_tubes_g{gpu_rank}.npz")
    tube_man_path = out_prefix.with_name(out_prefix.name + f"_tubes_g{gpu_rank}.jsonl")
    stat_path = out_prefix.with_name(out_prefix.name + f"_stat_g{gpu_rank}.json")

    tube_t_l, tube_c_l, tube_p_l, tube_tr_l, tube_man = [], [], [], [], []
    done_vids, err_vids = [], []
    t0 = time.monotonic()

    tmp_root = WORK / f"frames_g{gpu_rank}"
    with tarfile.open(tar_path, "w") as tf, zipfile.ZipFile(strips_zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for mi, m in enumerate(movies, start=1):
            if (time.monotonic() - t0) / 60.0 >= MAX_MINUTES:
                log(f"[G{gpu_rank}] Watchdog stop at {mi-1}/{len(movies)} movies")
                break
            vid = m["video_id"]
            fdir = tmp_root / vid
            fmap = decode_ava_1hz_frames(m["s3_file"], fdir)
            if len(fmap) < 50:
                log(f"[G{gpu_rank} SKIP] {vid} decoded={len(fmap)}")
                err_vids.append(vid)
                shutil.rmtree(fdir, ignore_errors=True)
                continue

            try:
                # 1. Encode all available 1-Hz frame_cls with streaming GPU flush (peak VRAM < 2.2 GB!)
                all_ts = sorted(fmap.keys())
                rgb_cache: dict[int, np.ndarray] = {}
                full_t_buf: list[torch.Tensor] = []
                full_chunks: list[np.ndarray] = []
                frame_ts_ok: list[int] = []
                h0 = w0 = 0
                for ts in all_ts:
                    bgr = cv2.imread(str(fmap[ts]))
                    if bgr is None:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    h0, w0 = rgb.shape[:2]
                    rgb_cache[ts] = rgb
                    fr_t = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                    full_t_buf.append(_prep_clip_full(fr_t))
                    frame_ts_ok.append(ts)
                    if len(full_t_buf) >= 64:
                        _flush_clip(full_t_buf, full_chunks)
                _flush_clip(full_t_buf, full_chunks)
                frame_cls = _concat_f16(full_chunks, 1024)
                frame_ts_arr = np.asarray(frame_ts_ok, dtype=np.int16)

                # 2. Extract GT-box features for ALL annotated keyframes (streaming flush every 64 crops)
                gt_ts_l, gt_box_l, gt_lab_l, gt_pid_l = [], [], [], []
                gt_t_pix, gt_c_pix, gt_p_pix = [], [], []
                gt_t_ch, gt_c_ch, gt_p_ch = [], [], []
                kf_map: dict[str, list[dict[str, Any]]] = m["keyframes"]
                gt_key_to_idx: dict[tuple[int, str], int] = {}

                for ts_str, boxes in sorted(kf_map.items(), key=lambda z: int(z[0])):
                    ts = int(ts_str)
                    rgb = rgb_cache.get(ts)
                    if rgb is None:
                        continue
                    fr_t = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                    for bx in boxes:
                        x1n, y1n, x2n, y2n = bx["b"]
                        px = [x1n * w0, y1n * h0, x2n * w0, y2n * h0]
                        tb = square_padded_box(px, w0, h0, DEFAULT_PAD_RATIO)
                        cb = square_padded_box(px, w0, h0, ctx_pad)
                        gt_t_pix.append(_prep_clip_crop(fr_t, tb))
                        gt_c_pix.append(_prep_clip_crop(fr_t, cb))
                        gt_p_pix.append(preprocess_pose_crop_gpu(fr_t, px, p_mean, p_std))
                        if len(gt_t_pix) >= 64:
                            _flush_clip(gt_t_pix, gt_t_ch)
                            _flush_clip(gt_c_pix, gt_c_ch)
                            _flush_pose(gt_p_pix, gt_p_ch)
                        lab = np.zeros((60,), dtype=np.uint8)
                        for cid in bx["c"]:
                            pos = cid_to_pos.get(int(cid))
                            if pos is not None:
                                lab[pos] = 1
                        idx_now = len(gt_ts_l)
                        gt_ts_l.append(ts)
                        gt_box_l.append(bx["b"])
                        gt_lab_l.append(lab)
                        gt_pid_l.append(bx["p"])
                        if bx["p"]:
                            gt_key_to_idx[(ts, bx["p"])] = idx_now

                _flush_clip(gt_t_pix, gt_t_ch)
                _flush_clip(gt_c_pix, gt_c_ch)
                _flush_pose(gt_p_pix, gt_p_ch)
                gt_tight = _concat_f16(gt_t_ch, 1024)
                gt_ctx = _concat_f16(gt_c_ch, 1024)
                gt_pose = _concat_f16(gt_p_ch, 51)

                # 3. For ALL 64 Val movies: run Apache-2.0 D-FINE-M for end-to-end detected-box Val frame-mAP@0.5
                det_ts_l, det_box_l, det_sc_l = [], [], []
                det_t_pix, det_c_pix, det_p_pix = [], [], []
                det_t_ch, det_c_ch, det_p_ch = [], [], []
                det_obj_by_ts: dict[int, dict[str, Any]] = {}
                if m["run_dfine_det"]:
                    val_ts_list = sorted(int(k) for k in kf_map if int(k) in rgb_cache)
                    for s in range(0, len(val_ts_list), 8):
                        bts = val_ts_list[s : s + 8]
                        barr = np.stack([rgb_cache[t] for t in bts], axis=0)
                        dets = detector.detect_persons_and_objects(barr)
                        for t, d in zip(bts, dets, strict=True):
                            det_obj_by_ts[t] = d
                            rgb = rgb_cache[t]
                            fr_t = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                            for pb, psc in zip(d["person_boxes"], d["person_scores"], strict=True):
                                if float(psc) < 0.25:
                                    continue
                                px = [float(z) for z in pb]
                                tb = square_padded_box(px, w0, h0, DEFAULT_PAD_RATIO)
                                cb = square_padded_box(px, w0, h0, ctx_pad)
                                det_t_pix.append(_prep_clip_crop(fr_t, tb))
                                det_c_pix.append(_prep_clip_crop(fr_t, cb))
                                det_p_pix.append(preprocess_pose_crop_gpu(fr_t, px, p_mean, p_std))
                                if len(det_t_pix) >= 64:
                                    _flush_clip(det_t_pix, det_t_ch)
                                    _flush_clip(det_c_pix, det_c_ch)
                                    _flush_pose(det_p_pix, det_p_ch)
                                det_ts_l.append(t)
                                det_box_l.append([px[0] / w0, px[1] / h0, px[2] / w0, px[3] / h0])
                                det_sc_l.append(float(psc))

                _flush_clip(det_t_pix, det_t_ch)
                _flush_clip(det_c_pix, det_c_ch)
                _flush_pose(det_p_pix, det_p_ch)
                det_tight = _concat_f16(det_t_ch, 1024)
                det_ctx = _concat_f16(det_c_ch, 1024)
                det_pose = _concat_f16(det_p_ch, 51)

                # Save compact per-movie NPZ into streaming tar
                npz_buf = io.BytesIO()
                np.savez_compressed(
                    npz_buf,
                    frame_ts=frame_ts_arr,
                    frame_cls=frame_cls,
                    gt_ts=np.asarray(gt_ts_l, dtype=np.int16),
                    gt_boxes=np.asarray(gt_box_l, dtype=np.float32) if gt_box_l else np.zeros((0, 4), dtype=np.float32),
                    gt_labels=np.asarray(gt_lab_l, dtype=np.uint8) if gt_lab_l else np.zeros((0, 60), dtype=np.uint8),
                    gt_pids=np.asarray(gt_pid_l, dtype="<U24"),
                    gt_tight=gt_tight,
                    gt_ctx=gt_ctx,
                    gt_pose=gt_pose,
                    det_ts=np.asarray(det_ts_l, dtype=np.int16),
                    det_boxes=np.asarray(det_box_l, dtype=np.float32) if det_box_l else np.zeros((0, 4), dtype=np.float32),
                    det_scores=np.asarray(det_sc_l, dtype=np.float32),
                    det_tight=det_tight,
                    det_ctx=det_ctx,
                    det_pose=det_pose,
                    img_wh=np.asarray([w0, h0], dtype=np.int32),
                )
                raw_npz = npz_buf.getvalue()
                ti = tarfile.TarInfo(name=f"{m['split']}/{vid}.npz")
                ti.size = len(raw_npz)
                tf.addfile(ti, io.BytesIO(raw_npz))

                # 4. Extract stratified N4-v5 person tubes (reusing already-encoded gt_tight/gt_ctx/gt_pose!)
                tubes = m.get("tubes", [])
                if tubes:
                    # Run D-FINE on unique tube keyframes (if not already run for Val) for coco_nearby hints
                    need_det_ts = sorted({t for tb in tubes for t in tb["ts_list"] if t in rgb_cache and t not in det_obj_by_ts})
                    for s in range(0, len(need_det_ts), 16):
                        bts = need_det_ts[s : s + 16]
                        barr = np.stack([rgb_cache[t] for t in bts], axis=0)
                        for t, d in zip(bts, detector.detect_persons_and_objects(barr), strict=True):
                            det_obj_by_ts[t] = d

                    for tb in tubes:
                        ts_list = tb["ts_list"]
                        boxes_norm = tb["boxes_norm"]
                        pid = tb["person_id"]
                        valid_steps = [
                            (ts, bn, gt_key_to_idx[(ts, pid)])
                            for ts, bn in zip(ts_list, boxes_norm, strict=True)
                            if ts in rgb_cache and (ts, pid) in gt_key_to_idx
                        ]
                        if len(valid_steps) < 4:
                            continue
                        # Causal pad/subsample to exact T=8
                        if len(valid_steps) >= 8:
                            idxs_8 = np.linspace(0, len(valid_steps) - 1, 8).round().astype(int).tolist()
                            steps_8 = [valid_steps[k] for k in idxs_8]
                        else:
                            steps_8 = list(valid_steps) + [valid_steps[-1]] * (8 - len(valid_steps))

                        t_seq = np.stack([gt_tight[k] for _, _, k in steps_8], axis=0)
                        c_seq = np.stack([gt_ctx[k] for _, _, k in steps_8], axis=0)
                        p_seq = np.stack([gt_pose[k] for _, _, k in steps_8], axis=0)
                        boxes_px = [[bn[0] * w0, bn[1] * h0, bn[2] * w0, bn[3] * h0] for _, bn, _ in steps_8]
                        frames_8 = [rgb_cache[ts] for ts, _, _ in steps_8]
                        traj = trajectory_features(boxes_px, w0, h0)

                        coco_cnt: Counter[str] = Counter()
                        for (ts, _, _), px in zip(steps_8, boxes_px, strict=True):
                            d = det_obj_by_ts.get(ts)
                            if d is None:
                                continue
                            pcx, pcy = 0.5 * (px[0] + px[2]), 0.5 * (px[1] + px[3])
                            ph = max(20.0, px[3] - px[1], px[2] - px[0])
                            for ob, ol, osc in zip(d["object_boxes"], d["object_labels"], d["object_scores"]):
                                if float(osc) < 0.30:
                                    continue
                                ocx, ocy = 0.5 * (float(ob[0]) + float(ob[2])), 0.5 * (float(ob[1]) + float(ob[3]))
                                if float(np.hypot(ocx - pcx, ocy - pcy)) / ph <= 1.6 or box_iou(px, ob) > 0.02:
                                    coco_cnt[str(ol)] += 1

                        jpg = _render_strip(frames_8, boxes_px, tile=224)
                        if not jpg:
                            continue
                        tid = tb["tube_id"]
                        zf.writestr(f"{tid}.jpg", jpg)
                        mid_b = boxes_px[4]
                        tube_t_l.append(t_seq)
                        tube_c_l.append(c_seq)
                        tube_p_l.append(p_seq)
                        tube_tr_l.append(traj)
                        tube_man.append(
                            {
                                "tube_id": tid,
                                "domain": "ava_v22",
                                "split": tb["split"],
                                "video_id": vid,
                                "session_key": tb["session_key"],
                                "person_id": pid,
                                "bucket": tb["bucket"],
                                "ava_classes": tb["ava_classes"],
                                "zone": zone_from_box(mid_b, w0, h0),
                                "coco_nearby": [k for k, _ in coco_cnt.most_common(6)],
                                "min_box_side": round(min(mid_b[2] - mid_b[0], mid_b[3] - mid_b[1]), 1),
                                "motion_disp": round(float(np.linalg.norm(traj[-1, :2] - traj[0, :2])), 4),
                            }
                        )

                done_vids.append(vid)
                if mi <= 2 or mi % 10 == 0 or mi == len(movies):
                    el = (time.monotonic() - t0) / 60.0
                    eta = (el / mi) * (len(movies) - mi)
                    log(
                        f"[G{gpu_rank}] {mi}/{len(movies)} {vid} ({m['split']}) | "
                        f"gt={len(gt_ts_l)} det={len(det_ts_l)} tubes={len(tube_man)} | el={el:.1f}m eta={eta:.1f}m"
                    )
            except Exception as exc:  # noqa: BLE001
                log(f"[G{gpu_rank} ERR] {vid}: {exc}")
                err_vids.append(vid)
            finally:
                shutil.rmtree(fdir, ignore_errors=True)
                import gc as _gc

                _gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()

    np.savez_compressed(
        tube_npz_path,
        tight_cls=np.stack(tube_t_l, axis=0) if tube_t_l else np.zeros((0, 8, 1024), dtype=np.float16),
        ctx_cls=np.stack(tube_c_l, axis=0) if tube_c_l else np.zeros((0, 8, 1024), dtype=np.float16),
        pose_raw=np.stack(tube_p_l, axis=0) if tube_p_l else np.zeros((0, 8, 51), dtype=np.float16),
        traj=np.stack(tube_tr_l, axis=0) if tube_tr_l else np.zeros((0, 8, 8), dtype=np.float32),
    )
    tube_man_path.write_text("\n".join(json.dumps(r) for r in tube_man) + ("\n" if tube_man else ""), encoding="utf-8")
    stat_path.write_text(
        json.dumps(
            {
                "gpu_rank": gpu_rank,
                "done_movies": len(done_vids),
                "err_movies": len(err_vids),
                "err_list": err_vids,
                "tubes": len(tube_man),
                "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-id", type=int, default=int(os.environ.get("AVA_SHARD_ID", "0")))
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--gpu-rank", type=int, default=0)
    ap.add_argument("--num-gpus", type=int, default=1)
    ap.add_argument("--plan", type=Path, default=None)
    ap.add_argument("--code-root", type=Path, default=None)
    args = ap.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    if args.worker:
        assert args.plan is not None and args.code_root is not None
        run_worker(args.plan, args.code_root, args.gpu_rank, args.num_gpus, WORKING / f"ava_v22_s{args.shard_id}")
        return 0

    t0 = time.monotonic()
    ensure_deps()
    plan_name = f"ava_v22_shard{args.shard_id}.json.gz"
    plan_path = find_file(INPUT, plan_name) or find_file(INPUT, f"ava_v22_shard{args.shard_id}.json")
    probe = find_file(INPUT, "clip_encoder.py")
    if plan_path is None or probe is None:
        raise FileNotFoundError(f"Missing {plan_name} or clip_encoder.py under {INPUT}")
    code_root = probe.parents[2]
    n_gpus = min(2, gpu_count())
    log(f"[AVA-V22 SHARD {args.shard_id}] Starting on {n_gpus} GPUs | plan={plan_path} | code_root={code_root}")

    procs = []
    for r in range(n_gpus):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(r)}
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            "--shard-id",
            str(args.shard_id),
            "--gpu-rank",
            str(r),
            "--num-gpus",
            str(n_gpus),
            "--plan",
            str(plan_path),
            "--code-root",
            str(code_root),
        ]
        procs.append(subprocess.Popen(cmd, env=env))

    rcs = [p.wait() for p in procs]
    if any(rc != 0 for rc in rcs):
        raise RuntimeError(f"Worker failure: rcs={rcs}")

    # Merge tube npz + manifest + stats across the 2 GPU workers (keep per-GPU tars & zips intact to avoid 2x disk!)
    import numpy as np

    stats = []
    t_all, c_all, p_all, tr_all, man_all = [], [], [], [], []
    for r in range(n_gpus):
        sp = WORKING / f"ava_v22_s{args.shard_id}_stat_g{r}.json"
        if sp.exists():
            stats.append(json.loads(sp.read_text(encoding="utf-8")))
        mp = WORKING / f"ava_v22_s{args.shard_id}_tubes_g{r}.jsonl"
        zp = WORKING / f"ava_v22_s{args.shard_id}_tubes_g{r}.npz"
        if mp.exists() and zp.exists():
            rows = [json.loads(ln) for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if rows:
                with np.load(zp, allow_pickle=False) as d:
                    t_all.append(d["tight_cls"])
                    c_all.append(d["ctx_cls"])
                    p_all.append(d["pose_raw"])
                    tr_all.append(d["traj"])
                man_all.extend(rows)
            mp.unlink(missing_ok=True)
            zp.unlink(missing_ok=True)

    for i, row in enumerate(man_all):
        row["ava_tube_index"] = i
    np.savez_compressed(
        WORKING / f"ava_v5_tubes_s{args.shard_id}.npz",
        tight_cls=np.concatenate(t_all, axis=0) if t_all else np.zeros((0, 8, 1024), dtype=np.float16),
        ctx_cls=np.concatenate(c_all, axis=0) if c_all else np.zeros((0, 8, 1024), dtype=np.float16),
        pose_raw=np.concatenate(p_all, axis=0) if p_all else np.zeros((0, 8, 51), dtype=np.float16),
        traj=np.concatenate(tr_all, axis=0) if tr_all else np.zeros((0, 8, 8), dtype=np.float32),
    )
    (WORKING / f"ava_v5_tubes_s{args.shard_id}.jsonl").write_text(
        "\n".join(json.dumps(r) for r in man_all) + ("\n" if man_all else ""),
        encoding="utf-8",
    )

    summary = {
        "shard_id": args.shard_id,
        "total_done_movies": sum(s["done_movies"] for s in stats),
        "total_err_movies": sum(s["err_movies"] for s in stats),
        "total_tubes": len(man_all),
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "workers": stats,
    }
    (WORKING / f"AVA_SHARD{args.shard_id}_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"[AVA-V22 SHARD {args.shard_id} DONE] {json.dumps(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
