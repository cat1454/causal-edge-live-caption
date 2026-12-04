"""HD Dynamic Event Popup & Flexible (~15s) Chapter Summarizer Demo on Trinh Ca Phe CCTV (PBL6 - DUT IT).

Demonstrates real-time causal sliding-window captioning + multi-person tracking + flexible
variable-length event chaptering (`min=6s, target=15s, max=28s`) with crisp Vietnamese
Segoe-UI Popup Toast notifications (`[CẢNH MỚI]` and `[TÓM TẮT ĐOẠN #k]`) rendered onto
1280x720 HD surveillance video + a structured timeline report (`DEMO_CHAPTERS_REPORT.md`).
"""

from __future__ import annotations

import argparse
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
from PIL import Image, ImageDraw, ImageFont

from online_lvc.event_chapters import ChapterConfig, OnlineEventChapterizer, format_mmss
from online_lvc.multiperson import MultiPersonPipeline, crop_cluster_clip
from scripts.demo_realtime_pbl6 import RealtimeInferenceEngine, letterbox_rgb_frame
from scripts.demo_trinhcaphe import _extract_hd_frames_range


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for fp in candidates:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


FONT_HDR = _load_font(17, bold=True)
FONT_SUB = _load_font(14, bold=False)
FONT_POP_TITLE = _load_font(16, bold=True)
FONT_POP_MAIN = _load_font(19, bold=True)
FONT_POP_SMALL = _load_font(13, bold=False)
FONT_CARD_HDR = _load_font(13, bold=True)
FONT_CARD_BODY = _load_font(14, bold=True)
FONT_CARD_EN = _load_font(12, bold=False)
FONT_BAR = _load_font(15, bold=True)


def _wrap_px(draw: ImageDraw.ImageDraw, text: str, font: Any, max_px: int) -> list[str]:
    words = str(text).split()
    lines, cur = [], ""
    for w in words:
        cand = (cur + " " + w).strip()
        bbox = draw.textbbox((0, 0), cand, font=font)
        if (bbox[2] - bbox[0]) > max_px and cur:
            lines.append(cur)
            cur = w
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def render_chapter_hud_frame(
    hd_rgb: np.ndarray,
    cam_title: str,
    t_sec: float,
    mp_info: dict[str, Any],
    clusters_out: list[dict[str, Any]],
    global_sent: dict[str, Any],
    global_act: dict[str, Any],
    active_ch: dict[str, Any],
    completed_chapters: list[dict[str, Any]],
    toast_popup: dict[str, Any] | None,
    total_ms: float,
    vram_mb: float,
    out_w: int = 1280,
    out_h: int = 720,
) -> np.ndarray:
    """Render 1280x720 HD HUD with Vietnamese Segoe-UI Popup Toast & Flexible Chapter Timeline."""
    # Start in RGB so Pillow draws crisp accented Vietnamese directly!
    canvas_rgb = np.full((out_h, out_w, 3), (18, 22, 29), dtype=np.uint8)

    vx0, vy0 = 16, 62
    vw, vh = 832, 468
    disp = cv2.resize(hd_rgb, (vw, vh), interpolation=cv2.INTER_LINEAR)

    # Draw tracks & clusters on OpenCV RGB array
    for tr in mp_info["tracks"]:
        tb = tr["box"]
        tx0, ty0 = int(round(tb[0] * vw)), int(round(tb[1] * vh))
        tx1, ty1 = int(round(tb[2] * vw)), int(round(tb[3] * vh))
        cv2.rectangle(disp, (tx0, ty0), (tx1, ty1), (250, 195, 75), 1)

    cl_colors_rgb = [(65, 225, 140), (235, 125, 245), (90, 190, 255)]
    for ci, cl in enumerate(clusters_out):
        cb = cl["raw_box"]
        ccol = cl_colors_rgb[ci % len(cl_colors_rgb)]
        cx0, cy0 = int(round(cb[0] * vw)), int(round(cb[1] * vh))
        cx1, cy1 = int(round(cb[2] * vw)), int(round(cb[3] * vh))
        cv2.rectangle(disp, (cx0, cy0), (cx1, cy1), ccol, 2)
        ids_s = "+".join(f"#{i}" for i in cl["member_ids"][:2])
        if len(cl["member_ids"]) > 2:
            ids_s += f"+{len(cl['member_ids'])-2}"
        lbl = f"G{cl['cluster_id']}[{ids_s}]: {cl['action'].upper()}"
        (tw_l, th_l), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        lx0 = max(2, min(cx0, vw - tw_l - 8))
        ly0 = max(16, cy0 + 14)
        cv2.rectangle(disp, (lx0, ly0 - th_l - 4), (min(vw - 2, lx0 + tw_l + 6), ly0 + 3), (14, 18, 24), -1)
        cv2.putText(disp, lbl, (lx0 + 3, ly0), cv2.FONT_HERSHEY_SIMPLEX, 0.42, ccol, 1, cv2.LINE_AA)

    canvas_rgb[vy0 : vy0 + vh, vx0 : vx0 + vw] = disp

    img = Image.fromarray(canvas_rgb)
    draw = ImageDraw.Draw(img, "RGBA")

    # 1. Top Header Bar
    draw.rectangle([0, 0, out_w, 48], fill=(24, 33, 47, 255))
    draw.rectangle([0, 46, out_w, 48], fill=(20, 184, 166, 255))
    draw.text(
        (18, 12),
        f"PBL6 ONLINE LVC — POPUP CẢNH & TÓM TẮT LINH ĐỘNG (~{active_ch['target_sec']:.0f}s)  |  {cam_title}",
        font=FONT_HDR,
        fill=(245, 248, 252),
    )
    ts_txt = f"LIVE  {format_mmss(t_sec)} ({t_sec:05.1f}s)"
    tb_ts = draw.textbbox((0, 0), ts_txt, font=FONT_HDR)
    draw.text((out_w - (tb_ts[2] - tb_ts[0]) - 18, 12), ts_txt, font=FONT_HDR, fill=(103, 232, 249))

    # Border around main video
    draw.rectangle([vx0, vy0, vx0 + vw, vy0 + vh], outline=(51, 65, 85, 255), width=1)

    # 2. POPUP TOAST OVERLAY ON VIDEO (Scene Start OR Chapter Summary!)
    if toast_popup is not None:
        is_sum = toast_popup["kind"] == "chapter_summary"
        px0, py0 = vx0 + 20, vy0 + 16
        px1 = vx0 + vw - 20
        if is_sum:
            ch = toast_popup["data"]
            bg_col = (12, 28, 36, 232)
            bd_col = (45, 212, 191, 255) if not ch["is_quiet"] else (148, 163, 184, 255)
            tag_txt = (
                f"[TÓM TẮT ĐOẠN #{ch['chapter_id']}]  {ch['time_range']} ({ch['duration_sec']:.1f}s) — {ch['close_reason']}"
            )
            title_lines = _wrap_px(draw, ch["title_vi"], FONT_POP_MAIN, (px1 - px0) - 36)[:2]
            en_lines = _wrap_px(draw, f"EN (Run 019): {ch['summary_en']}", FONT_POP_SMALL, (px1 - px0) - 36)[:1]
            box_h = 46 + len(title_lines) * 26 + len(en_lines) * 20
            draw.rounded_rectangle([px0, py0, px1, py0 + box_h], radius=12, fill=bg_col, outline=bd_col, width=2)
            draw.rectangle([px0 + 2, py0 + 10, px0 + 8, py0 + box_h - 10], fill=bd_col)
            draw.text((px0 + 18, py0 + 10), tag_txt, font=FONT_POP_TITLE, fill=(94, 234, 212))
            yy = py0 + 34
            for lt in title_lines:
                draw.text((px0 + 18, yy), lt, font=FONT_POP_MAIN, fill=(255, 255, 255))
                yy += 26
            for lt in en_lines:
                draw.text((px0 + 18, yy + 2), lt, font=FONT_POP_SMALL, fill=(203, 213, 225))
        else:
            sp = toast_popup["data"]
            bg_col = (18, 34, 58, 224)
            bd_col = (56, 189, 248, 255)
            box_h = 68
            draw.rounded_rectangle([px0, py0, px0 + 540, py0 + box_h], radius=12, fill=bg_col, outline=bd_col, width=2)
            draw.rectangle([px0 + 2, py0 + 10, px0 + 8, py0 + box_h - 10], fill=bd_col)
            draw.text((px0 + 18, py0 + 10), f"● POPUP {sp['headline_vi']}", font=FONT_POP_TITLE, fill=(125, 211, 252))
            draw.text(
                (px0 + 18, py0 + 36),
                f"Đang gom ngữ cảnh linh động (~{active_ch['target_sec']:.0f}s, tự cắt sớm hoặc kéo dài tùy hành động)...",
                font=FONT_POP_SMALL,
                fill=(226, 232, 240),
            )

    # 3. Bottom Live Scene Buffer & Progress Strip (under main video)
    by0 = vy0 + vh + 12
    bh = out_h - by0 - 16
    draw.rounded_rectangle([vx0, by0, vx0 + vw, by0 + bh], radius=10, fill=(26, 33, 44, 255), outline=(51, 65, 85, 255))
    elapsed = float(active_ch["elapsed_sec"])
    target = float(active_ch["target_sec"])
    max_s = float(active_ch["max_sec"])
    is_q = bool(active_ch["is_quiet"])
    bar_accent = (148, 163, 184) if is_q else ((245, 158, 11) if elapsed > target else (34, 197, 94))
    draw.rectangle([vx0 + 2, by0 + 8, vx0 + 8, by0 + bh - 8], fill=bar_accent)

    phase_txt = (
        "Đang kéo dài linh động (>15s — cùng sự kiện)"
        if elapsed > target
        else f"Đang theo dõi Cảnh #{active_ch['chapter_id']} (mục tiêu ~{target:.0f}s · linh động 6–{max_s:.0f}s)"
    )
    draw.text(
        (vx0 + 20, by0 + 12),
        f"● CẢNH HIỆN TẠI #{active_ch['chapter_id']}  |  {elapsed:.1f}s  |  {phase_txt}",
        font=FONT_BAR,
        fill=bar_accent,
    )
    # Flexible progress bar with target-15s tick mark
    pb_x0, pb_y0, pb_w, pb_h = vx0 + 20, by0 + 40, vw - 40, 12
    draw.rounded_rectangle([pb_x0, pb_y0, pb_x0 + pb_w, pb_y0 + pb_h], radius=6, fill=(45, 55, 72))
    fill_w = int(round(min(1.0, elapsed / max(1.0, max_s)) * pb_w))
    if fill_w > 4:
        draw.rounded_rectangle([pb_x0, pb_y0, pb_x0 + fill_w, pb_y0 + pb_h], radius=6, fill=bar_accent)
    tick_x = pb_x0 + int(round((target / max(1.0, max_s)) * pb_w))
    draw.line([(tick_x, pb_y0 - 3), (tick_x, pb_y0 + pb_h + 3)], fill=(250, 204, 21), width=2)
    draw.text((tick_x - 14, pb_y0 + 14), f"~{target:.0f}s", font=FONT_CARD_EN, fill=(250, 204, 21))

    # Live micro-caption under progress bar (fitted cleanly within vw - 40)
    live_full = f"Micro-Caption trực tiếp (Run 019): {str(global_sent['caption'])}"
    live_line = _wrap_px(draw, live_full, FONT_SUB, vw - 40)[0]
    draw.text(
        (vx0 + 20, by0 + 74),
        live_line,
        font=FONT_SUB,
        fill=(248, 250, 252),
    )
    draw.text(
        (vx0 + 20, by0 + 104),
        f"Action (Run 017): {global_act['top_caption'].upper()} ({global_act['active_prob']*100:.0f}%)  |  Người: {mp_info['person_count']}  |  Cụm: {len(clusters_out)}  |  Latency: {total_ms:.0f} ms  |  VRAM: {vram_mb:.0f} MB",
        font=FONT_POP_SMALL,
        fill=(148, 163, 184),
    )

    # 4. Right Chapter Timeline Sidebar
    rx0 = vx0 + vw + 16
    rw = out_w - rx0 - 16
    draw.rounded_rectangle([rx0, vy0, rx0 + rw, out_h - 16], radius=12, fill=(24, 31, 42, 255), outline=(51, 65, 85, 255))
    draw.text((rx0 + 14, vy0 + 12), "DÒNG THỜI GIAN TÓM TẮT CẢNH", font=FONT_POP_TITLE, fill=(94, 234, 212))
    draw.text(
        (rx0 + 14, vy0 + 34),
        f"Đã chốt: {len(completed_chapters)} đoạn  ·  Ngưỡng: 6s – ~{target:.0f}s – {max_s:.0f}s",
        font=FONT_CARD_EN,
        fill=(148, 163, 184),
    )
    draw.line([(rx0 + 12, vy0 + 56), (rx0 + rw - 12, vy0 + 56)], fill=(51, 65, 85), width=1)

    cy = vy0 + 66
    if not completed_chapters:
        draw.text(
            (rx0 + 16, cy + 20),
            "Đang thu thập ngữ cảnh cho cảnh đầu tiên...\nPopup tiêu đề sẽ tự bật khi kết thúc cảnh\nhoặc đạt khung ~15s linh động.",
            font=FONT_SUB,
            fill=(148, 163, 184),
        )
    else:
        for ch in reversed(completed_chapters[-4:]):
            card_h = 132
            if cy + card_h > out_h - 24:
                break
            c_acc = (148, 163, 184) if ch["is_quiet"] else ((245, 158, 11) if ch["duration_sec"] > target + 1.0 else (34, 197, 94))
            draw.rounded_rectangle([rx0 + 12, cy, rx0 + rw - 12, cy + card_h], radius=8, fill=(15, 23, 34, 255), outline=(51, 65, 85, 255))
            draw.rectangle([rx0 + 12, cy + 6, rx0 + 17, cy + card_h - 6], fill=c_acc)

            dur_tag = "<15s" if ch["duration_sec"] < target - 1.5 else (">15s" if ch["duration_sec"] > target + 1.5 else "~15s")
            draw.text(
                (rx0 + 24, cy + 8),
                f"#{ch['chapter_id']}  [{ch['time_range']}]  {ch['duration_sec']:.1f}s ({dur_tag})",
                font=FONT_CARD_HDR,
                fill=c_acc,
            )
            t_lines = _wrap_px(draw, ch["title_vi"], FONT_CARD_BODY, rw - 42)[:2]
            yy = cy + 28
            for lt in t_lines:
                draw.text((rx0 + 24, yy), lt, font=FONT_CARD_BODY, fill=(248, 250, 252))
                yy += 20
            e_lines = _wrap_px(draw, ch["summary_en"], FONT_CARD_EN, rw - 42)[:2]
            for lt in e_lines:
                draw.text((rx0 + 24, yy + 3), lt, font=FONT_CARD_EN, fill=(148, 163, 184))
                yy += 16
            draw.text((rx0 + 24, cy + card_h - 20), f"Ngắt đoạn: {ch['close_reason']}", font=FONT_CARD_EN, fill=(125, 211, 252))
            cy += card_h + 10

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def run_chapter_demo(min_sec: float = 6.0, target_sec: float = 15.0, max_sec: float = 28.0) -> dict[str, Any]:
    raw_dir = PROJECT / "output/demo_trinhcaphe/raw/data-trinhcaphe"
    out_dir = PROJECT / "output/demo_trinhcaphe"
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = [
        {
            "key": "THU_NGAN",
            "title": "QUẦY THU NGÂN (Trình Cà Phê)",
            "path": raw_dir / "20261102194600741_AA6127371_hcDownloadP_THU NGAN_5_video.mov",
            "segments": [(0.0, 28.0)],
            "sequential": True,
        },
        {
            "key": "CAM_03",
            "title": "CAMERA 03 (Vắng → Khách vào bàn)",
            "path": raw_dir / "20261030092623888_AA6127371_hcDownloadP_03_3_video.mov",
            "segments": [(28.0, 42.0), (92.0, 152.0)],
            "sequential": False,
        },
        {
            "key": "CAM_04",
            "title": "CAMERA 04 (Khách đi lại & Gọi món)",
            "path": raw_dir / "20261102195439609_AA6127371_hcDownloadP_04_4_video.mov",
            "segments": [(110.0, 185.0)],
            "sequential": False,
        },
    ]

    eng = RealtimeInferenceEngine(use_fp16=True)
    m019 = eng.get_model("clip_motion_attn_lstm")
    tok019 = eng.sent_tokenizers["clip_motion_attn_lstm"]
    m017 = eng.get_model("swin3d_t_motion_roi")
    mp_pipe = MultiPersonPipeline(device=eng.device, score_thresh=0.44, max_clusters=3, backend="frcnn_mbv3_320")
    _ = mp_pipe.detector.detect_frames(np.zeros((3, 360, 640, 3), dtype=np.uint8))

    out_mp4 = out_dir / "demo_trinhcaphe_CHAPTERS_POPUP.mp4"
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (1280, 720))

    saved_start_preview = False
    saved_summary_preview = False
    all_chapters: dict[str, list[dict[str, Any]]] = {}

    report_lines = [
        "# DEMO POPUP CẢNH & TÓM TẮT TIÊU ĐỀ LINH ĐỘNG (~15s) — TRÌNH CÀ PHÊ (PBL6)",
        "",
        f"Cấu hình cắt cảnh nhân quả trực tuyến: **`min = {min_sec:.0f}s` · `target = {target_sec:.0f}s` · `max = {max_sec:.0f}s`** (tự động chốt sớm `<15s` khi hết chuyển động hoặc đổi cảnh đột ngột; tự kéo dài `>15s` khi cùng một hoạt động vẫn tiếp diễn mượt mà).",
        "",
        "![Popup Tóm tắt Đoạn](preview_POPUP_CHAPTER_SUMMARY.png)",
        "",
    ]

    for job in jobs:
        cam_key = job["key"]
        hd_stream: list[tuple[float, np.ndarray]] = []
        for s_t, e_t in job["segments"]:
            part, _ = _extract_hd_frames_range(
                job["path"], s_t, e_t, target_fps=4.0, hd_w=960, hd_h=540, sequential_from_start=job["sequential"]
            )
            hd_stream.extend(part)

        print(f"[{cam_key}] Streaming {len(hd_stream)} HD frames with Flexible ~{target_sec:.0f}s Chapterizer...", flush=True)
        mp_pipe.tracker.reset()
        ch_cfg = ChapterConfig(min_sec=min_sec, target_sec=target_sec, max_sec=max_sec, step_sec=1.5)
        chapterizer = OnlineEventChapterizer(ch_cfg)

        win_len, stride = 8, 6
        toast_state: dict[str, Any] | None = None
        toast_ttl_steps = 0
        last_hud_args = None

        for start_i in range(0, max(1, len(hd_stream) - win_len + 1), stride):
            win = hd_stream[start_i : start_i + win_len]
            if len(win) < win_len:
                break
            t_cur = win[-1][0]
            hd_clip = np.stack([f for _, f in win], axis=0)
            det_clip = np.stack([cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA) for f in hd_clip], axis=0)

            t0 = time.perf_counter()
            mp_info = mp_pipe.analyze_clip(det_clip, reset_tracker=False, sample_indices=(1, 4, 7))
            global_224 = np.stack([letterbox_rgb_frame(cv2.cvtColor(f, cv2.COLOR_RGB2BGR), 224) for f in hd_clip], axis=0)
            batch_clips = [global_224] + [crop_cluster_clip(hd_clip, cl["crop_box"], out_size=224) for cl in mp_info["clusters"]]
            x_batch = (
                torch.from_numpy(np.ascontiguousarray(np.stack(batch_clips, axis=0)))
                .to(eng.device, non_blocking=True)
                .permute(0, 1, 4, 2, 3)
                .float()
                / 127.5
                - 1.0
            )

            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=eng.use_fp16):
                outs_019 = m019.predict_sentences(x_batch, tok019, beam_size=3, max_words=24, act_threshold=0.45)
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
                        "action": str(co17["top_caption"]),
                    }
                )

            obs = {
                "t_sec": t_cur,
                "people": mp_info["person_count"],
                "global_sentence": g_sent["caption"],
                "global_action": g_act["top_caption"],
                "cluster_details": [
                    {"ids": c["member_ids"], "int": c["is_interaction"], "act": c["action"], "cap": c["caption"]}
                    for c in clusters_out
                ],
            }
            ch_ev = chapterizer.push(obs)
            if ch_ev["closed_chapter"] is not None:
                toast_state = {"kind": "chapter_summary", "data": ch_ev["closed_chapter"]}
                toast_ttl_steps = 3
                cc = ch_ev["closed_chapter"]
                print(
                    f"  [POPUP SUMMARY #{cc['chapter_id']}] {cc['time_range']} ({cc['duration_sec']:.1f}s) -> "
                    f"{cc['title_vi']} | EN: {cc['summary_en']!r} ({cc['close_reason']})",
                    flush=True,
                )
            elif ch_ev["scene_popup"] is not None:
                toast_state = {"kind": "scene_start", "data": ch_ev["scene_popup"]}
                toast_ttl_steps = 2
                print(f"  [POPUP START] {ch_ev['scene_popup']['headline_vi']} @ {t_cur:.1f}s", flush=True)
            else:
                if toast_ttl_steps > 0:
                    toast_ttl_steps -= 1
                if toast_ttl_steps == 0:
                    toast_state = None

            for fi in range(stride):
                f_idx = min(win_len - 1, fi + (win_len - stride))
                hud = render_chapter_hud_frame(
                    hd_clip[f_idx],
                    job["title"],
                    win[f_idx][0],
                    mp_info,
                    clusters_out,
                    g_sent,
                    g_act,
                    ch_ev["active_chapter"],
                    chapterizer.completed,
                    toast_state,
                    total_ms,
                    vram_mb,
                )
                writer.write(hud)
                last_hud_args = (hd_clip[f_idx], job["title"], win[f_idx][0], mp_info, clusters_out, g_sent, g_act, ch_ev["active_chapter"], total_ms, vram_mb)

                if not saved_start_preview and toast_state and toast_state["kind"] == "scene_start" and mp_info["person_count"] >= 4:
                    cv2.imwrite(str(out_dir / "preview_POPUP_SCENE_START.png"), hud)
                    saved_start_preview = True
                if not saved_summary_preview and toast_state and toast_state["kind"] == "chapter_summary" and not toast_state["data"]["is_quiet"]:
                    cv2.imwrite(str(out_dir / "preview_POPUP_CHAPTER_SUMMARY.png"), hud)
                    saved_summary_preview = True

        # Flush final chapter at end of camera segment & hold summary toast cleanly for 2s
        tail = chapterizer.flush()
        if tail is not None:
            print(
                f"  [POPUP SUMMARY #{tail['chapter_id']}] {tail['time_range']} ({tail['duration_sec']:.1f}s) -> "
                f"{tail['title_vi']} | EN: {tail['summary_en']!r} ({tail['close_reason']})",
                flush=True,
            )
            if last_hud_args is not None:
                f_last, jt, tl, mp_l, cl_l, gs_l, ga_l, ac_l, ms_l, vr_l = last_hud_args
                hud_end = render_chapter_hud_frame(
                    f_last, jt, tl, mp_l, cl_l, gs_l, ga_l, ac_l, chapterizer.completed,
                    {"kind": "chapter_summary", "data": tail}, ms_l, vr_l,
                )
                for _ in range(14):
                    writer.write(hud_end)
                if not saved_summary_preview:
                    cv2.imwrite(str(out_dir / "preview_POPUP_CHAPTER_SUMMARY.png"), hud_end)
                    saved_summary_preview = True

        all_chapters[cam_key] = chapterizer.completed
        report_lines.extend(
            [
                f"## {cam_key} — {job['title']}",
                "",
                "| Đoạn | Khung giờ | Độ dài | Tiêu đề Tóm tắt (Tiếng Việt) | Câu Đồng thuận (Run 019 EN) | Số người | Lý do cắt cảnh linh động |",
                "| :---: | :---: | ---: | :--- | :--- | :---: | :--- |",
            ]
        )
        for c in chapterizer.completed:
            report_lines.append(
                f"| **#{c['chapter_id']}** | `{c['time_range']}` | **{c['duration_sec']:.1f}s** | **{c['title_vi']}** | _{c['summary_en']}_ | {c['people_min']}–{c['people_max']} | {c['close_reason']} |"
            )
        report_lines.append("")

    writer.release()
    payload = {"config": {"min_sec": min_sec, "target_sec": target_sec, "max_sec": max_sec}, "cameras": all_chapters}
    (out_dir / "chapters_data.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "DEMO_CHAPTERS_REPORT.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"CHAPTERS_POPUP_DEMO_OK mp4={out_mp4} ({out_mp4.stat().st_size:,} bytes)", flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Dynamic ~15s Flexible Event Popup & Chapter Summarizer Demo")
    p.add_argument("--min-sec", type=float, default=6.0)
    p.add_argument("--target-sec", type=float, default=15.0)
    p.add_argument("--max-sec", type=float, default=28.0)
    args = p.parse_args()
    run_chapter_demo(min_sec=args.min_sec, target_sec=args.target_sec, max_sec=args.max_sec)


if __name__ == "__main__":
    main()
