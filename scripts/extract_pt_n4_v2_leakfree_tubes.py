"""Chặng 3 N4 v2 Step 1: Extract 100% leak-free session-split per-person tubes + ViTPose on local RTX 4060 (`0` Kaggle hours).

Fixes ALL leakage and domain gaps found in N4 v1:
  1. STRICT ZERO-LEAKAGE SESSION SPLIT:
     - COMPLETELY EXCLUDES `data/media/cafe_camera_01..03.mp4` (so ALL 21 Trịnh Café crops and BOTH 90s
       Cam 03/04 segments are 100% unseen test sessions) AND `data/cafe_public_pilot/place_F.mp4`
       (100% unseen independent Café recording session).
     - Splits EVERY remaining source strictly by person/subject/recording session BEFORE cutting tubes:
       * `cafe_pilot`: `place_A..D` (train) vs `place_E` (val_holdout)
       * `breakfast`: person IDs `<= P44` (train) vs `>= P45` (val_holdout) across ALL 122 `.avi` videos
       * `mpii_cook`: subject IDs `<= s28` (train) vs `>= s29` (val_holdout) across ALL 15 `.avi` videos
       * `ikea_asm`: ALL 13 `.avi` videos (fixed N4 v1 `.mp4` glob bug!) split by video ID
       * `kitchen_cctv`: `epfl_smart_kitchen` `.mp4` sessions split by video ID
       * `meva_open`: ALL 53 surveillance clips split by clip ID
  2. UPGRADED MULTIMODAL FEATURES (shared with Chặng 2 MEVA R1 v2):
     - `tight_cls` `[N, 8, 1024]` fp16 (`pad=0.13`)
     - `ctx_cls`   `[N, 8, 1024]` fp16 (`pad=1.50` = 2.5x local indoor context)
     - `pose_raw`  `[N, 8, 51]`   fp16 (`ViTPose+ Small` Apache-2.0 COCO-17)
     - `traj`      `[N, 8, 8]`    fp32 + `coco_nearby` (D-FINE-M COCO objects)
     - Crisp `448x448` 2x2 chronological storyboard JPEGs packed into `output/pt_n4_v2/vlm_strips_v2.zip`
       for Step 3A (200-sample Kaggle 2x T4 teacher throughput & anti-hallucination benchmark) and 3B.

  python -m scripts.extract_pt_n4_v2_leakfree_tubes --target-tubes 4500
"""

from __future__ import annotations

import argparse
import json
import re
import time
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from online_lvc_pt.infra.clip_encoder import CLIP_MEAN, CLIP_STD, FrozenClipImageEncoder
from online_lvc_pt.infra.detector_dfine import FrozenDFinePersonDetector
from online_lvc_pt.infra.pose_vitpose import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    FrozenViTPoseEstimator,
    preprocess_pose_crop_gpu,
)
from online_lvc_pt.infra.tracker_causal import CausalByteTracker, zone_from_box
from online_lvc_pt.live_pipeline import _preprocess_crop_gpu
from online_lvc_pt.meva_crops import (
    DEFAULT_PAD_RATIO,
    square_padded_box,
    trajectory_features,
)
from online_lvc_pt.r3_attributes import extract_upper_clothing_color_from_crop
from scripts.extract_pt_n4_person_tubes import (
    CTX_PAD_RATIO,
    TUBE_TICKS,
    nearby_coco_objects,
    render_tube_storyboard_jpg,
)

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_STEM_TOKENS = ("cafe_camera_", "place_f")


def _parse_int_prefix(name: str, rx: str) -> int:
    m = re.search(rx, name, flags=re.IGNORECASE)
    return int(m.group(1)) if m else 0


def discover_n4_v2_leakfree_sources() -> list[dict[str, Any]]:
    """Build strictly session-disjoint local indoor/café/kitchen/CCTV video list (0 Trịnh Café / 0 place_F)."""
    sources: list[dict[str, Any]] = []

    # 1. Cafe public pilot: place_A..D train, place_E val_holdout; place_F STRICTLY EXCLUDED (unseen test)
    for p in sorted((ROOT / "data/cafe_public_pilot").rglob("*.mp4")):
        low = p.stem.lower()
        if "place_f" in low:
            continue
        sp = "val_holdout" if "place_e" in low else "train"
        sources.append({"path": p, "domain": "cafe_pilot", "split": sp, "max_tubes": 40, "session_key": low})

    # 2. Breakfast Actions (122 .avi): strictly split by person ID P03..P44 train vs P45..P54 val
    for p in sorted((ROOT / "data/breakfast_actions").rglob("*.avi")):
        pid = _parse_int_prefix(p.name, r"P(\d+)")
        sp = "val_holdout" if pid >= 45 else "train"
        sources.append({"path": p, "domain": "breakfast", "split": sp, "max_tubes": 14, "session_key": f"P{pid:02d}"})

    # 3. MPII Cooking 2 (15 long high-res .avi): strictly split by subject s07..s28 train vs s29+ val
    for p in sorted((ROOT / "data/mpii_cooking2").rglob("*.avi")):
        sid = _parse_int_prefix(p.name, r"s(\d+)")
        sp = "val_holdout" if sid >= 29 else "train"
        sources.append({"path": p, "domain": "mpii_cook", "split": sp, "max_tubes": 60, "session_key": f"s{sid:02d}"})

    # 4. IKEA ASM (13 .avi — fixing N4 v1 bug where .mp4 glob found 0!)
    ikea_vids = sorted(
        p for p in (ROOT / "data/ikea_asm_source").rglob("*") if p.is_file() and p.suffix.lower() in (".avi", ".mp4")
    )
    for idx, p in enumerate(ikea_vids):
        sp = "val_holdout" if (idx % 6 == 5) else "train"
        sources.append({"path": p, "domain": "ikea_asm", "split": sp, "max_tubes": 40, "session_key": p.stem})

    # 5. EPFL Smart Kitchen (3 multi-view .mp4)
    epfl_vids = sorted((ROOT / "data/epfl_smart_kitchen").rglob("*.mp4"))
    for idx, p in enumerate(epfl_vids):
        sp = "val_holdout" if idx == len(epfl_vids) - 1 else "train"
        sources.append({"path": p, "domain": "kitchen_cctv", "split": sp, "max_tubes": 60, "session_key": p.parent.name})

    # 6. MEVA open clips (53 videos)
    meva_vids = sorted(
        p for p in (ROOT / "data/meva_open").rglob("*") if p.is_file() and p.suffix.lower() in (".mp4", ".avi")
    )
    for idx, p in enumerate(meva_vids):
        sp = "val_holdout" if (idx % 6 == 5) else "train"
        sources.append({"path": p, "domain": "meva_open", "split": sp, "max_tubes": 18, "session_key": p.stem})

    # Hard zero-leakage assertion
    for s in sources:
        low_path = str(s["path"]).lower()
        for tok in FORBIDDEN_STEM_TOKENS:
            if tok in low_path:
                raise RuntimeError(f"Leakage guard tripped on forbidden test source: {s['path']}")
    return [s for s in sources if s["path"].is_file()]


@dataclass
class _TubeV2Buf:
    track_id: int
    timestamps: list[float] = field(default_factory=list)
    boxes: list[list[float]] = field(default_factory=list)
    tight_cls: list[np.ndarray] = field(default_factory=list)
    ctx_cls: list[np.ndarray] = field(default_factory=list)
    pose_raw: list[np.ndarray] = field(default_factory=list)
    frames_rgb: list[np.ndarray] = field(default_factory=list)
    coco_counts: Counter[str] = field(default_factory=Counter)
    clothing_votes: Counter[str] = field(default_factory=Counter)
    zones: list[str] = field(default_factory=list)
    last_emit_tick: int = -99


@torch.no_grad()
def extract_v2_tubes_from_video(
    src: dict[str, Any],
    detector: FrozenDFinePersonDetector,
    clip_enc: FrozenClipImageEncoder,
    pose_est: FrozenViTPoseEstimator,
    clip_mean: torch.Tensor,
    clip_std: torch.Tensor,
    pose_mean: torch.Tensor,
    pose_std: torch.Tensor,
    device: str,
    dtype: torch.dtype,
    sample_fps: float = 2.0,
    max_seconds: float = 360.0,
) -> list[dict[str, Any]]:
    vp: Path = src["path"]
    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        return []
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur_sec = min(max_seconds, total_f / fps if total_f > 0 else max_seconds)
    step = max(1, round(fps / sample_fps))

    tracker = CausalByteTracker(high_thresh=0.45, low_thresh=0.22, max_missed=4)
    bufs: dict[int, _TubeV2Buf] = {}
    emitted: list[dict[str, Any]] = []
    max_tubes = int(src["max_tubes"])
    frame_idx = 0
    tick_idx = 0
    img_h = img_w = 0

    try:
        while len(emitted) < max_tubes:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            ts = frame_idx / fps
            if ts > dur_sec:
                break
            if frame_idx % step == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                img_h, img_w = rgb.shape[:2]
                det_out = detector.detect_persons_and_objects(
                    rgb[None], person_threshold=0.25, object_threshold=0.30, batch_size=1
                )[0]
                active = tracker.update(det_out["person_boxes"], det_out["person_scores"], ts)
                good = [tr for tr in active if (tr["box_xyxy"][3] - tr["box_xyxy"][1]) >= 36.0][:8]
                if good:
                    frame_gpu = torch.from_numpy(rgb).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                    tight_pix, ctx_pix, pose_pix = [], [], []
                    for tr in good:
                        b = tr["box_xyxy"]
                        tight_pix.append(
                            _preprocess_crop_gpu(frame_gpu, square_padded_box(b, img_w, img_h, DEFAULT_PAD_RATIO), clip_mean, clip_std)
                        )
                        ctx_pix.append(
                            _preprocess_crop_gpu(frame_gpu, square_padded_box(b, img_w, img_h, CTX_PAD_RATIO), clip_mean, clip_std)
                        )
                        pose_pix.append(preprocess_pose_crop_gpu(frame_gpu, b, pose_mean, pose_std))
                    all_cls = clip_enc.encode(torch.cat(tight_pix + ctx_pix, dim=0).to(dtype=dtype))["cls"].float().cpu().numpy()
                    pose_np = pose_est.encode_crops(torch.cat(pose_pix, dim=0).to(dtype=dtype)).float().cpu().numpy()
                    k = len(good)
                    t_cls_b, c_cls_b = all_cls[:k], all_cls[k:]

                    for bi, tr in enumerate(good):
                        tid = tr["track_id"]
                        b_list = [float(x) for x in tr["box_xyxy"]]
                        tb = bufs.setdefault(tid, _TubeV2Buf(track_id=tid))
                        tb.timestamps.append(ts)
                        tb.boxes.append(b_list)
                        tb.tight_cls.append(t_cls_b[bi].astype(np.float16))
                        tb.ctx_cls.append(c_cls_b[bi].astype(np.float16))
                        tb.pose_raw.append(pose_np[bi].astype(np.float16))
                        tb.frames_rgb.append(rgb)
                        tb.zones.append(zone_from_box(b_list, img_w, img_h))
                        for ol in nearby_coco_objects(b_list, det_out):
                            tb.coco_counts[ol] += 1
                        x1, y1, x2, y2 = [max(0, round(v)) for v in b_list]
                        col, _ = extract_upper_clothing_color_from_crop(rgb[y1 : max(y1 + 1, y2), x1 : max(x1 + 1, x2)])
                        if col != "unknown":
                            tb.clothing_votes[col] += 1

                        if len(tb.timestamps) >= TUBE_TICKS and (tick_idx - tb.last_emit_tick) >= TUBE_TICKS:
                            s_ts, e_ts = tb.timestamps[-TUBE_TICKS], tb.timestamps[-1]
                            boxes_8 = tb.boxes[-TUBE_TICKS:]
                            frames_8 = tb.frames_rgb[-TUBE_TICKS:]
                            tr_arr = trajectory_features(boxes_8, img_w, img_h)
                            disp = float(np.hypot(tr_arr[-1, 0] - tr_arr[0, 0], tr_arr[-1, 1] - tr_arr[0, 1]))
                            mean_spd = float(np.sqrt(tr_arr[:, 4] ** 2 + tr_arr[:, 5] ** 2).mean())
                            # Crisp 448x448 storyboard (224x224 per tile, 2.1x fewer VLM vision tokens)
                            jpg = render_tube_storyboard_jpg(frames_8, boxes_8, tile_size=224)
                            vid_tag = f"{vp.parent.name}_{vp.stem}" if src["domain"] == "kitchen_cctv" else vp.stem
                            emitted.append(
                                {
                                    "tube_id": f"{src['domain']}__{vid_tag}__t{tid}__s{round(s_ts * 10)}",
                                    "domain": src["domain"],
                                    "split": src["split"],
                                    "session_key": src["session_key"],
                                    "video_id": vp.name,
                                    "track_id": tid,
                                    "start_sec": round(s_ts, 2),
                                    "end_sec": round(e_ts + 1.0 / sample_fps, 2),
                                    "frame_hw": [img_h, img_w],
                                    "clothing": tb.clothing_votes.most_common(1)[0][0] if tb.clothing_votes else "unknown",
                                    "zone": Counter(tb.zones[-TUBE_TICKS:]).most_common(1)[0][0],
                                    "coco_nearby": [k_o for k_o, _ in tb.coco_counts.most_common(6)],
                                    "displacement": round(disp, 4),
                                    "mean_speed": round(mean_spd, 4),
                                    "tight_cls": np.stack(tb.tight_cls[-TUBE_TICKS:], axis=0),
                                    "ctx_cls": np.stack(tb.ctx_cls[-TUBE_TICKS:], axis=0),
                                    "pose_raw": np.stack(tb.pose_raw[-TUBE_TICKS:], axis=0),
                                    "traj": tr_arr.astype(np.float32),
                                    "jpg_bytes": jpg,
                                }
                            )
                            tb.last_emit_tick = tick_idx
                            tb.frames_rgb = tb.frames_rgb[-TUBE_TICKS:]
                            if len(emitted) >= max_tubes:
                                break
                tick_idx += 1
            frame_idx += 1
    finally:
        cap.release()
    return emitted


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/pt_n4_v2")
    ap.add_argument("--feat-dir", type=Path, default=Path("D:/datasets/pt_n4_v2_person_tubes"))
    ap.add_argument("--target-tubes", type=int, default=4500)
    ap.add_argument("--sample-fps", type=float, default=2.0)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.feat_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    detector = FrozenDFinePersonDetector.from_pretrained(device=device, dtype=dtype, verify=True)
    clip_enc = FrozenClipImageEncoder.from_pretrained(device=device, dtype=dtype, verify=True)
    pose_est = FrozenViTPoseEstimator.from_pretrained(device=device, dtype=dtype, verify=True)

    clip_mean = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    clip_std = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    pose_mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    pose_std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    sources = discover_n4_v2_leakfree_sources()
    print(f"[N4-V2] Discovered {len(sources)} leak-free local videos (0 Trịnh Café, 0 place_F)", flush=True)

    all_tight, all_ctx, all_pose, all_traj = [], [], [], []
    manifest_rows: list[dict[str, Any]] = []
    by_dom: Counter[str] = Counter()
    by_sp: Counter[str] = Counter()
    zip_path = args.out_dir / "vlm_strips_v2.zip"

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for vi, src in enumerate(sources):
            if len(manifest_rows) >= args.target_tubes:
                break
            tubes = extract_v2_tubes_from_video(
                src, detector, clip_enc, pose_est,
                clip_mean, clip_std, pose_mean, pose_std,
                device, dtype, sample_fps=args.sample_fps,
            )
            for tb in tubes:
                if len(manifest_rows) >= args.target_tubes:
                    break
                idx = len(manifest_rows)
                all_tight.append(tb.pop("tight_cls"))
                all_ctx.append(tb.pop("ctx_cls"))
                all_pose.append(tb.pop("pose_raw"))
                all_traj.append(tb.pop("traj"))
                jpg = tb.pop("jpg_bytes")
                jpg_name = f"strips/{tb['tube_id']}.jpg"
                zf.writestr(jpg_name, jpg)
                tb["index"] = idx
                tb["jpg_name"] = jpg_name
                manifest_rows.append(tb)
                by_dom[tb["domain"]] += 1
                by_sp[tb["split"]] += 1
            if (vi + 1) % 20 == 0 or (vi + 1) == len(sources):
                print(
                    f"[N4-V2] videos {vi + 1}/{len(sources)} tubes={len(manifest_rows)} "
                    f"splits={dict(by_sp)} domains={dict(by_dom)} elapsed={(time.monotonic() - t0) / 60.0:.1f}m",
                    flush=True,
                )

    np.savez(
        args.feat_dir / "n4_v2_person_tubes.npz",
        tight_cls=np.stack(all_tight, axis=0),
        ctx_cls=np.stack(all_ctx, axis=0),
        pose_raw=np.stack(all_pose, axis=0),
        traj=np.stack(all_traj, axis=0),
    )
    (args.out_dir / "tubes_manifest_v2.jsonl").write_text(
        "\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8"
    )
    summary = {
        "total_tubes": len(manifest_rows),
        "by_split": dict(by_sp),
        "by_domain": dict(by_dom),
        "excluded_unseen_test_sources": ["data/media/cafe_camera_01..03.mp4", "data/cafe_public_pilot/place_F.mp4"],
        "provenance": {
            "clip": clip_enc.provenance.as_record(),
            "detector": detector.provenance.as_record(),
            "pose": pose_est.provenance.as_record(),
        },
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "strips_zip_mb": round(zip_path.stat().st_size / 1e6, 2),
    }
    (args.out_dir / "N4_V2_TUBES_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[N4-V2] DONE: {json.dumps(summary, indent=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
