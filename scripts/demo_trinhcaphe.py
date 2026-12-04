"""HD Real-Time Streaming Multi-Person Demo on Real Trinh Ca Phe CCTV Footage (PBL6 - DUT IT).

Runs strict online causal sliding-window streaming over the 3 real Hikvision café CCTV
cameras (`THU NGAN`, `CAM 03`, `CAM 04`) combining:
  - High-resolution Multi-Person Detection (`FasterRCNN-MobileNetV3-320-FPN` FP16 on 16:9 HD)
  - Continuous `OnlineHungarianTracker` (persistent Track IDs across windows)
  - `cluster_interacting_tracks` (Union Interaction Grouping + Active Motion Filtering)
  - Run `019` (`CLIP-ViT-B/16 + Multi-ROI + Causal Attn-LSTM` with cross-segment `OnlineTokenMemory`)
    for Full-Sentence Global + Per-Cluster Captions
  - Run `017` (`Swin3D-T + Dual-View Motion-ROI`) for Per-Cluster 6-Class Action Tags

Outputs crisp 1280x720 widescreen annotated MP4 videos, keyframe HUD PNG previews, a
timestamped streaming log (`DEMO_TRINHCAPHE_REPORT.md`), and pre-sliced 8-frame `.npz`
clips so the Web Dashboard (`demo_realtime_pbl6.py --mode web`) can also replay them live.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import cv2
import numpy as np
import torch

from online_lvc.multiperson import (
    MultiPersonPipeline,
    crop_cluster_clip,
)
from scripts.demo_realtime_pbl6 import RealtimeInferenceEngine, letterbox_rgb_frame


def _wrap_text(text: str, max_chars: int) -> list[str]:
    lines, cur = [], ""
    for w in str(text).split():
        cand = (cur + " " + w).strip()
        if len(cand) > max_chars and cur:
            lines.append(cur)
            cur = w
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def _extract_hd_frames_range(
    video_path: Path,
    start_sec: float,
    end_sec: float,
    target_fps: float = 4.0,
    hd_w: int = 960,
    hd_h: int = 540,
    sequential_from_start: bool = False,
) -> tuple[list[tuple[float, np.ndarray]], float]:
    """Read HD RGB frames cleanly in `[start_sec, end_sec]` at `target_fps` (handles partial Hikvision .mov)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
    step = max(1, int(round(src_fps / target_fps)))
    frames: list[tuple[float, np.ndarray]] = []

    if not sequential_from_start and start_sec > 1.0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start_sec * src_fps)))
        frame_idx = int(round(start_sec * src_fps))
    else:
        frame_idx = 0

    end_idx = int(round(end_sec * src_fps))
    start_idx = int(round(start_sec * src_fps))

    while frame_idx <= end_idx:
        ok, bgr = cap.read()
        if not ok:
            break
        if frame_idx >= start_idx and (frame_idx - start_idx) % step == 0:
            hd_bgr = cv2.resize(bgr, (hd_w, hd_h), interpolation=cv2.INTER_AREA)
            hd_rgb = cv2.cvtColor(hd_bgr, cv2.COLOR_BGR2RGB)
            frames.append((frame_idx / src_fps, hd_rgb))
        frame_idx += 1
    cap.release()
    return frames, src_fps


def render_hd_cafe_hud(
    hd_rgb: np.ndarray,
    cam_label: str,
    t_sec: float,
    global_sent: dict[str, Any],
    global_act: dict[str, Any],
    mp_info: dict[str, Any],
    clusters_out: list[dict[str, Any]],
    total_ms: float,
    vram_mb: float,
    out_w: int = 1280,
    out_h: int = 720,
) -> np.ndarray:
    """Render sleek 1280x720 widescreen HD surveillance HUD for multi-person café CCTV."""
    canvas = np.full((out_h, out_w, 3), (26, 20, 16), dtype=np.uint8)

    # Top Header Bar
    cv2.rectangle(canvas, (0, 0), (out_w, 50), (42, 30, 22), -1)
    cv2.rectangle(canvas, (0, 48), (out_w, 50), (140, 165, 20), -1)
    cv2.putText(
        canvas,
        f"PBL6 ONLINE LVC (RUN 019 CLIP + MULTI-PERSON)  |  TRINH CA PHE: {cam_label}",
        (18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (250, 246, 240),
        1,
        cv2.LINE_AA,
    )
    ts_str = f"LIVE STREAM  t={t_sec:05.1f}s"
    (tw_ts, _), _ = cv2.getTextSize(ts_str, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)
    cv2.putText(
        canvas,
        ts_str,
        (out_w - tw_ts - 18, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (110, 225, 255),
        1,
        cv2.LINE_AA,
    )

    # Main 16:9 HD Video Viewport (880 x 495)
    vx0, vy0 = 16, 66
    vw, vh = 880, 495
    bgr_full = cv2.cvtColor(hd_rgb, cv2.COLOR_RGB2BGR)
    disp = cv2.resize(bgr_full, (vw, vh), interpolation=cv2.INTER_LINEAR)

    # 1. Draw individual tracked person boxes
    for tr in mp_info["tracks"]:
        tb = tr["box"]
        tx0, ty0 = int(round(tb[0] * vw)), int(round(tb[1] * vh))
        tx1, ty1 = int(round(tb[2] * vw)), int(round(tb[3] * vh))
        cv2.rectangle(disp, (tx0, ty0), (tx1, ty1), (75, 195, 250), 1)
        cv2.putText(
            disp,
            f"#{tr['track_id']} ({tr['score']*100:.0f}%)",
            (max(3, tx0 + 2), max(15, ty0 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (95, 215, 255),
            1,
            cv2.LINE_AA,
        )

    # 2. Draw Union Interaction Clusters
    cl_colors = [(140, 235, 65), (245, 125, 230), (75, 185, 255)]
    for ci, cl in enumerate(clusters_out):
        cb = cl["raw_box"]
        ccol = cl_colors[ci % len(cl_colors)]
        cx0, cy0 = int(round(cb[0] * vw)), int(round(cb[1] * vh))
        cx1, cy1 = int(round(cb[2] * vw)), int(round(cb[3] * vh))
        cv2.rectangle(disp, (cx0, cy0), (cx1, cy1), ccol, 2)
        ids_tag = "+".join(f"#{i}" for i in cl["member_ids"][:3])
        if len(cl["member_ids"]) > 3:
            ids_tag += "+"
        tag = f"G{cl['cluster_id']}[{ids_tag}{' INT' if cl['is_interaction'] else ''}]: {cl['action'].upper()}"
        (tw_l, th_l), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        lx0 = max(2, min(cx0, vw - tw_l - 8))
        ly0 = max(18, cy0 + 16)
        cv2.rectangle(disp, (lx0, ly0 - th_l - 4), (min(vw - 2, lx0 + tw_l + 6), ly0 + 4), (18, 16, 14), -1)
        cv2.putText(disp, tag, (lx0 + 3, ly0), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ccol, 1, cv2.LINE_AA)

    canvas[vy0 : vy0 + vh, vx0 : vx0 + vw] = disp
    cv2.rectangle(canvas, (vx0, vy0), (vx0 + vw, vy0 + vh), (68, 56, 48), 1)

    # Bottom Global Caption Strip (under video, full width of left column)
    cap_y0 = vy0 + vh + 12
    cap_h = out_h - cap_y0 - 16
    is_sil = bool(global_sent["is_silence"]) and (mp_info["person_count"] == 0)
    accent = (120, 110, 100) if is_sil else (76, 175, 65)
    cv2.rectangle(canvas, (vx0, cap_y0), (vx0 + vw, cap_y0 + cap_h), (40, 31, 24), -1)
    cv2.rectangle(canvas, (vx0, cap_y0), (vx0 + 6, cap_y0 + cap_h), accent, -1)
    cv2.putText(
        canvas,
        "GLOBAL ONLINE CAPTION (RUN 019 CLIP-ViT-B/16 + CAUSAL MEMORY):" if not is_sil else "SILENCE GATE: STATIC BACKGROUND (NO FOREGROUND MOTION)",
        (vx0 + 16, cap_y0 + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (135, 225, 185) if not is_sil else (180, 170, 160),
        1,
        cv2.LINE_AA,
    )
    cap_main = "silence (no active foreground event)" if is_sil else str(global_sent["caption"])
    sub_lines = _wrap_text(cap_main, 78)[:2]
    for li, lt in enumerate(sub_lines):
        cv2.putText(
            canvas,
            lt,
            (vx0 + 16, cap_y0 + 58 + li * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            (250, 252, 255) if not is_sil else (185, 180, 175),
            2 if not is_sil else 1,
            cv2.LINE_AA,
        )
    # Secondary action tag line
    cv2.putText(
        canvas,
        f"Global Action (017): {global_act['top_caption'].upper()} ({global_act['active_prob']*100:.0f}%)  |  Tracked People: {mp_info['person_count']}  |  Active Clusters: {len(clusters_out)}",
        (vx0 + 16, cap_y0 + cap_h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (215, 200, 185),
        1,
        cv2.LINE_AA,
    )

    # Right Telemetry Panel
    px = vx0 + vw + 18
    pw = out_w - px - 16
    y_cur = vy0

    # Status Pill
    pill_col = (96, 84, 72) if is_sil else (65, 155, 50)
    cv2.rectangle(canvas, (px, y_cur), (px + pw, y_cur + 58), pill_col, -1)
    cv2.putText(
        canvas,
        "SILENCE: STATIC CAFE" if is_sil else f"ACTIVE: {mp_info['person_count']} PEOPLE TRACKED",
        (px + 12, y_cur + 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"ActP: {global_sent['active_prob']*100:.0f}%  |  Groups: {len(clusters_out)}  |  Det: {mp_info['detect_ms']:.0f}ms",
        (px + 12, y_cur + 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (240, 248, 240),
        1,
        cv2.LINE_AA,
    )
    y_cur += 72

    # Top-Cluster HD Zoom PiP + Speed KPIs
    cv2.putText(canvas, "Top-Cluster HD Zoom:", (px, y_cur + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (210, 198, 186), 1, cv2.LINE_AA)
    y_cur += 22
    pip_sz = 148
    if clusters_out:
        pb = clusters_out[0]["crop_box"]
        h0, w0 = bgr_full.shape[:2]
        x0, y0 = max(0, int(round(pb[0] * w0))), max(0, int(round(pb[1] * h0)))
        x1, y1 = min(w0, max(x0 + 16, int(round(pb[2] * w0)))), min(h0, max(y0 + 16, int(round(pb[3] * h0))))
        crop_pip = cv2.resize(bgr_full[y0:y1, x0:x1], (pip_sz, pip_sz), interpolation=cv2.INTER_CUBIC)
    else:
        crop_pip = cv2.resize(bgr_full, (pip_sz, pip_sz), interpolation=cv2.INTER_AREA)
    canvas[y_cur : y_cur + pip_sz, px : px + pip_sz] = crop_pip
    cv2.rectangle(canvas, (px, y_cur), (px + pip_sz, y_cur + pip_sz), accent, 2)

    lx = px + pip_sz + 14
    cv2.putText(canvas, f"{total_ms:.0f} ms", (lx, y_cur + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 220, 110), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Batched 019+017+Det", (lx, y_cur + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (205, 195, 185), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"VRAM: {vram_mb:.0f} MB", (lx, y_cur + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (175, 235, 170), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"People: {mp_info['person_count']}", (lx, y_cur + 116), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (110, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "RTX 4060 FP16", (lx, y_cur + 140), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 185, 180), 1, cv2.LINE_AA)
    y_cur += pip_sz + 18

    # Per-Cluster Multi-Person Cards
    cv2.putText(canvas, "Per-Person / Interaction Clusters:", (px, y_cur + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (115, 220, 255), 1, cv2.LINE_AA)
    y_cur += 24
    if not clusters_out:
        cv2.rectangle(canvas, (px, y_cur), (px + pw, y_cur + 72), (42, 33, 26), -1)
        cv2.putText(canvas, "No active person detected in view.", (px + 12, y_cur + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 175, 170), 1, cv2.LINE_AA)
    else:
        card_h = 112
        for ci, cl in enumerate(clusters_out[:3]):
            if y_cur + card_h > out_h - 10:
                break
            ccol = cl_colors[ci % len(cl_colors)]
            cv2.rectangle(canvas, (px, y_cur), (px + pw, y_cur + card_h), (42, 33, 26), -1)
            cv2.rectangle(canvas, (px, y_cur), (px + 5, y_cur + card_h), ccol, -1)
            ids_list = cl["member_ids"]
            if len(ids_list) <= 3:
                ids_tag = "+".join(f"#{i}" for i in ids_list)
            else:
                ids_tag = f"#{ids_list[0]}+#{ids_list[1]}+{len(ids_list)-2}ppl"
            kind_t = "INTERACT" if cl["is_interaction"] else "SOLO"
            hdr = f"G{cl['cluster_id']} [{ids_tag}] {kind_t} | {cl['action'].upper()}"
            cv2.putText(canvas, hdr[:35], (px + 12, y_cur + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, ccol, 1, cv2.LINE_AA)
            cl_lines = _wrap_text(cl["caption"], 36)[:3]
            for li, lt in enumerate(cl_lines):
                cv2.putText(canvas, lt, (px + 12, y_cur + 46 + li * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (242, 246, 250), 1, cv2.LINE_AA)
            y_cur += card_h + 10

    return canvas


def main() -> None:
    raw_dir = PROJECT / "output/demo_trinhcaphe/raw/data-trinhcaphe"
    out_dir = PROJECT / "output/demo_trinhcaphe"
    gallery_dir = out_dir / "gallery_bundle"
    (gallery_dir / "pixels").mkdir(parents=True, exist_ok=True)

    # Curated real café segments covering quiet silence + busy cashier + crowded multi-person dining
    jobs = [
        {
            "key": "THU_NGAN",
            "title": "QUAY THU NGAN",
            "path": raw_dir / "20261102194600741_AA6127371_hcDownloadP_THU NGAN_5_video.mov",
            "segments": [(0.0, 28.0)],
            "sequential": True,
        },
        {
            "key": "CAM_03",
            "title": "CAMERA 03 (Counter)",
            "path": raw_dir / "20261030092623888_AA6127371_hcDownloadP_03_3_video.mov",
            "segments": [(30.0, 42.0), (96.0, 126.0)],
            "sequential": False,
        },
        {
            "key": "CAM_04",
            "title": "CAMERA 04 (Dining & Order)",
            "path": raw_dir / "20261102195439609_AA6127371_hcDownloadP_04_4_video.mov",
            "segments": [(112.0, 146.0)],
            "sequential": False,
        },
    ]

    eng = RealtimeInferenceEngine(use_fp16=True)
    m019 = eng.get_model("clip_motion_attn_lstm")
    tok019 = eng.sent_tokenizers["clip_motion_attn_lstm"]
    m017 = eng.get_model("swin3d_t_motion_roi")
    mp_pipe = MultiPersonPipeline(device=eng.device, score_thresh=0.44, max_clusters=3, backend="frcnn_mbv3_320")
    # Warmup detector on 16:9 HD
    _ = mp_pipe.detector.detect_frames(np.zeros((3, 360, 640, 3), dtype=np.uint8))

    reel_path = out_dir / "demo_trinhcaphe_HIGHLIGHT_ALL3.mp4"
    reel_writer = cv2.VideoWriter(str(reel_path), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (1280, 720))

    report_lines = [
        "# DEMO THỰC TẾ TRÊN CAMERA QUÁN TRÌNH CÀ PHÊ (ĐÀ NẴNG) — PBL6 ONLINE LVC",
        "",
        "Chạy streaming nhân quả trực tuyến (8-frame sliding window, Zero Future Lookahead) bằng **Run 019 (`CLIP-ViT-B/16 + Multi-ROI + Causal Attn-LSTM + OnlineTokenMemory`)** kết hợp **Run 017 (`Swin3D-T Motion-ROI`)** và **Pipeline Multi-Person (`FasterRCNN-MBV3-320-FPN` + `OnlineHungarianTracker` + `Union Interaction Grouping`)** trên GPU **RTX 4060 FP16**.",
        "",
    ]
    gallery_records: list[dict[str, Any]] = []
    all_summary: dict[str, Any] = {}

    for job in jobs:
        cam_key = job["key"]
        cam_mp4 = out_dir / f"demo_trinhcaphe_{cam_key}.mp4"
        cam_writer = cv2.VideoWriter(str(cam_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (1280, 720))

        hd_stream: list[tuple[float, np.ndarray]] = []
        for s_t, e_t in job["segments"]:
            part, _ = _extract_hd_frames_range(
                job["path"], s_t, e_t, target_fps=4.0, hd_w=960, hd_h=540, sequential_from_start=job["sequential"]
            )
            hd_stream.extend(part)

        print(f"[{cam_key}] Extracted {len(hd_stream)} HD frames @ 4Hz.", flush=True)
        mp_pipe.tracker.reset()
        prev_mem, prev_w = None, None
        step_logs: list[dict[str, Any]] = []
        best_preview_hud = None
        best_preview_score = -1

        # Causal 8-frame sliding window (8 frames @ 4Hz = 2.0s window, stride = 6 frames = 1.5s)
        win_len = 8
        stride = 6
        saved_npz_for_cam = 0

        for start_i in range(0, max(1, len(hd_stream) - win_len + 1), stride):
            win = hd_stream[start_i : start_i + win_len]
            if len(win) < win_len:
                break
            t_cur = win[-1][0]
            hd_clip = np.stack([f for _, f in win], axis=0)  # (8, 540, 960, 3)

            # 1. Detect & Track on crisp 16:9 640x360 frames
            det_clip = np.stack([cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA) for f in hd_clip], axis=0)
            t0 = time.perf_counter()
            mp_info = mp_pipe.analyze_clip(det_clip, reset_tracker=False, sample_indices=(1, 4, 7))

            # 2. Build sharp 224x224 crops directly from 960x540 HD stream: [Global, Cluster_1..K]
            global_224 = np.stack([letterbox_rgb_frame(cv2.cvtColor(f, cv2.COLOR_RGB2BGR), 224) for f in hd_clip], axis=0)
            batch_clips = [global_224]
            for cl in mp_info["clusters"]:
                cl_hd_crop = crop_cluster_clip(hd_clip, cl["crop_box"], out_size=224)
                batch_clips.append(cl_hd_crop)

            x_batch = (
                torch.from_numpy(np.ascontiguousarray(np.stack(batch_clips, axis=0)))
                .to(eng.device, non_blocking=True)
                .permute(0, 1, 4, 2, 3)
                .float()
                / 127.5
                - 1.0
            )

            # 3. Single Batched GPU forward for Run 019 (Full Sentence + OnlineTokenMemory) + Run 017 (Action)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=eng.use_fp16):
                # Stream memory for global clip (batch index 0)
                outs_019 = m019.predict_sentences(x_batch, tok019, beam_size=3, max_words=24, act_threshold=0.45)
                # Keep streaming memory from global frame cleanly
                if hasattr(m019, "_last_memory"):
                    pm_all, pw_all = m019._last_memory
                    prev_mem, prev_w = pm_all[:1], pw_all[:1]
                pred_017 = m017.predict_segments(x_batch, eng.vocab)
            if eng.device == "cuda":
                torch.cuda.synchronize()
            total_ms = (time.perf_counter() - t0) * 1000.0
            vram_mb = float(torch.cuda.memory_allocated() / (1024**2)) if eng.device == "cuda" else 0.0

            g_sent = outs_019[0]
            g_act_raw = pred_017["results"][0]
            g_act = {
                "top_caption": str(g_act_raw["top_caption"]),
                "active_prob": max(0.0, min(1.0, 1.0 - float(g_act_raw["silence_prob"]))),
            }

            clusters_out = []
            for ci, cl in enumerate(mp_info["clusters"]):
                co19 = outs_019[ci + 1]
                co17 = pred_017["results"][ci + 1]
                clusters_out.append(
                    {
                        "cluster_id": cl["cluster_id"],
                        "member_ids": cl["member_ids"],
                        "raw_box": cl["raw_box"],
                        "crop_box": cl["crop_box"],
                        "is_interaction": cl["is_interaction"],
                        "caption": str(co19["caption"]),
                        "is_silence": bool(co19["is_silence"]),
                        "active_prob": round(float(co19["active_prob"]), 3),
                        "action": str(co17["top_caption"]),
                    }
                )

            step_rec = {
                "t_sec": round(t_cur, 1),
                "people": mp_info["person_count"],
                "clusters": len(clusters_out),
                "global_sentence": g_sent["caption"],
                "global_action": g_act["top_caption"],
                "total_ms": round(total_ms, 1),
                "detect_ms": mp_info["detect_ms"],
                "cluster_details": [
                    {"ids": c["member_ids"], "int": c["is_interaction"], "act": c["action"], "cap": c["caption"]}
                    for c in clusters_out
                ],
            }
            step_logs.append(step_rec)
            print(
                f"  [{cam_key} t={t_cur:05.1f}s] ppl={mp_info['person_count']} grp={len(clusters_out)} "
                f"| 019={g_sent['caption']!r} | 017={g_act['top_caption']} | {total_ms:.0f} ms",
                flush=True,
            )

            # Save up to 2 curated clips per camera into web gallery bundle
            if saved_npz_for_cam < 2 and (start_i == 0 or (mp_info["person_count"] >= 2 and saved_npz_for_cam == 1)):
                cid = f"TRINHCAPHE_{cam_key}_t{int(round(t_cur)):03d}s"
                npz_rel = f"pixels/{cid}.npz"
                np.savez_compressed(gallery_dir / npz_rel, pixels=global_224)
                gallery_records.append(
                    {
                        "id": cid,
                        "domain": "Trinh Ca Phe (Real CCTV)",
                        "label": "silence" if mp_info["person_count"] == 0 else f"{cam_key} ({mp_info['person_count']} people)",
                        "label_vi": f"Camera {cam_key} (t={t_cur:.0f}s)",
                        "is_silence": mp_info["person_count"] == 0,
                        "npz_rel": npz_rel,
                    }
                )
                saved_npz_for_cam += 1

            # Render smooth HUD frames for this window
            for fi in range(stride):
                f_idx = min(win_len - 1, fi + (win_len - stride))
                hud = render_hd_cafe_hud(
                    hd_clip[f_idx],
                    job["title"],
                    win[f_idx][0],
                    g_sent,
                    g_act,
                    mp_info,
                    clusters_out,
                    total_ms,
                    vram_mb,
                )
                for _hold in range(2):
                    cam_writer.write(hud)
                # Add best active steps into combined highlight reel
                if len(step_logs) <= 8:
                    reel_writer.write(hud)
                # Pick sharpest high-activity frame as PNG preview
                p_score = mp_info["person_count"] * 10 + len(clusters_out) * 5 + (0 if g_sent["is_silence"] else 8)
                if f_idx == win_len - 1 and p_score > best_preview_score:
                    best_preview_score = p_score
                    best_preview_hud = hud.copy()

        cam_writer.release()
        if best_preview_hud is not None:
            cv2.imwrite(str(out_dir / f"preview_{cam_key}.png"), best_preview_hud)

        all_summary[cam_key] = {
            "mp4": str(cam_mp4),
            "mp4_bytes": cam_mp4.stat().st_size,
            "steps": len(step_logs),
            "avg_ms": round(float(np.mean([s["total_ms"] for s in step_logs])), 1) if step_logs else 0.0,
            "max_people": max((s["people"] for s in step_logs), default=0),
            "logs": step_logs,
        }

        report_lines.extend(
            [
                f"## {cam_key} — {job['title']}",
                f"- **Video Demo HD 1280×720:** `demo_trinhcaphe_{cam_key}.mp4` ({cam_mp4.stat().st_size/1e6:.2f} MB) · Max people: **{all_summary[cam_key]['max_people']}** · Latency TB (Det+019+017 Batched): **{all_summary[cam_key]['avg_ms']} ms**",
                "",
                f"![Preview {cam_key}](preview_{cam_key}.png)",
                "",
                "| Thời điểm | Số người | Cụm | Câu mô tả Toàn cảnh (Run 019 CLIP) | Hành động (Run 017) | Chi tiết từng cụm người | Latency |",
                "| ---: | ---: | ---: | :--- | :--- | :--- | ---: |",
            ]
        )
        for s in step_logs:
            cd = "; ".join(f"`{'+'.join('#'+str(i) for i in c['ids'])}` ({c['act']}): _{c['cap']}_" for c in s["cluster_details"]) or "—"
            report_lines.append(
                f"| {s['t_sec']:.1f}s | {s['people']} | {s['clusters']} | {s['global_sentence']} | `{s['global_action']}` | {cd} | {s['total_ms']:.0f} ms |"
            )
        report_lines.append("")

    reel_writer.release()
    (gallery_dir / "manifest.json").write_text(
        json.dumps({"records": gallery_records}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(all_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "DEMO_TRINHCAPHE_REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"TRINHCAPHE_DEMO_ALL_OK reel={reel_path} ({reel_path.stat().st_size:,} bytes) gallery={len(gallery_records)}", flush=True)


if __name__ == "__main__":
    main()
