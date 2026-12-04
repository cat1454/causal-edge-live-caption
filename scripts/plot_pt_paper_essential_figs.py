"""Generate the 3 remaining must-have CV paper figures (300 DPI) from 100% real data:

  - Fig 10 (`fig10_qualitative_and_failure_cases.png`): Real holdout multi-frame strips from
    `output/pt_n4/vlm_strips.zip` showing 4 Success Cases (fixing Scratch BPE grammar bugs like
    'liquid shirt', 'holding a small') + 2 Honest Failure Cases (prior hallucination & repetition).
  - Fig 11 (`fig11_risk_coverage_and_calibration.png`): Real Risk–Coverage Curve (Top-1, Macro-F1,
    AURC) + 10-bin Reliability Diagram (ECE) on MEVA `test_new_camera` (`N = 5,011` unseen cameras).
  - Fig 12 (`fig12_causal_streaming_timeline.png`): Real Causal Streaming DVC Timeline on Official
    UCA Test (`Arson027_x264` causal cosine signal + GT vs Causal Predicted chapters) + real live
    4-frame filmstrip from `cafe_camera_03.mp4` with D-FINE-M person bounding boxes.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import textwrap
import zipfile
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from PIL import Image

from online_lvc_pt.r1_model import apply_temperature
from scripts.eval_pt_r1_test import load_test_new_camera, predict_r1_ckpt_logits
from scripts.plot_pt_confusion_matrices import _confusion_matrix, _macro_f1_from_cm
from scripts.plot_pt_r1_10class_test import (
    MACRO_9_CLASSES,
    map_22_to_macro_index,
    sum_probs_22_to_macro,
)
from scripts.run_pt_r1_diagonal_fixes_dev import balanced_accuracy
from scripts.train_pt_r1_part_a import load_causal_r1_sequences

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "pt_figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#334155",
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
})


def _save(fig: plt.Figure, name: str, artifact_dir: Path | None) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dst = OUT_DIR / name
    fig.savefig(dst, dpi=300, bbox_inches="tight")
    plt.close(fig)
    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dst, artifact_dir / name)
    return dst


def plot_fig10_qualitative_and_failure_cases(artifact_dir: Path | None) -> Path:
    """Fig 10: Real holdout strips (4 Success Cases + 2 Honest Failure Cases)."""
    p2 = json.loads((ROOT / "output/pt_n4/c1_person_gpt2/C1_PERSON_GPT2_REPORT.json").read_text(encoding="utf-8"))
    sf = [
        json.loads(ln)
        for ln in (ROOT / "output/pt_n4/silver_filtered.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    by_cap = {(r["domain"], r["caption"]): r["tube_id"] for r in sf}

    # Select 4 crisp success cases + 2 honest failure cases from the exact holdout report
    picks = [
        (0, "THÀNH CÔNG #1 — Sửa lỗi 'liquid shirt' (Breakfast)", "#ECFDF5", "#059669"),
        (1, "THÀNH CÔNG #2 — Bám cảnh quán cà phê (Cafe CCTV)", "#ECFDF5", "#059669"),
        (4, "THÀNH CÔNG #3 — Sửa câu cụt 'holding a small.' (MEVA)", "#ECFDF5", "#059669"),
        (5, "THÀNH CÔNG #4 — Sửa lỗi lặp cú pháp 'bends... bends' (MPII)", "#ECFDF5", "#059669"),
        (2, "CA LỖI #1 — Ảo giác từ ngữ cảnh bàn/cốc (Cafe Pilot)", "#FFF1F2", "#E11D48"),
        (7, "CA LỖI #2 — Lặp mệnh đề trên hành động hiếm (Cafe CCTV)", "#FFF1F2", "#E11D48"),
    ]

    fig = plt.figure(figsize=(15.2, 11.4))
    gs = fig.add_gridspec(6, 2, width_ratios=[0.32, 1.68], hspace=0.28, wspace=0.05)
    fig.suptitle(
        "Kết quả định tính trên khung hình thật (Holdout 242 Tubes): 4 Ca thành công & 2 Ca thất bại trung thực",
        fontsize=13.2,
        fontweight="bold",
        y=0.995,
    )

    with zipfile.ZipFile(ROOT / "output/pt_n4/vlm_strips.zip") as zf:
        for row_i, (s_idx, badge, bg_fc, ec_col) in enumerate(picks):
            s = p2["samples"][s_idx]
            tid = by_cap[(s["domain"], s["teacher_8b"])]
            jpg_bytes = zf.read(f"strips/{tid}.jpg")
            img = Image.open(io.BytesIO(jpg_bytes)).convert("RGB")
            arr = np.asarray(img)

            # Left: Real multi-keyframe person strip
            ax_img = fig.add_subplot(gs[row_i, 0])
            ax_img.imshow(arr)
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            for sp in ax_img.spines.values():
                sp.set_edgecolor(ec_col)
                sp.set_linewidth(2.0)
            ax_img.set_title(
                f"[{s['domain']}] {s['video']}  |  COCO nearby: {', '.join(s['coco'][:5])}",
                fontsize=8.6,
                fontweight="bold",
                color="#0F172A",
                loc="left",
                pad=3,
            )

            # Right: Side-by-side caption card
            ax_txt = fig.add_subplot(gs[row_i, 1])
            ax_txt.set_xlim(0, 1)
            ax_txt.set_ylim(0, 1)
            ax_txt.axis("off")
            ax_txt.add_patch(
                FancyBboxPatch(
                    (0.01, 0.04),
                    0.975,
                    0.92,
                    boxstyle="round,pad=0.01,rounding_size=0.03",
                    facecolor=bg_fc,
                    edgecolor=ec_col,
                    linewidth=1.4,
                )
            )
            ax_txt.text(0.025, 0.87, badge, fontsize=8.8, fontweight="bold", color=ec_col, va="center")

            t_wrap = textwrap.fill(f"Teacher 8B (Offline Ref):  {s['teacher_8b']}", width=88)
            o_wrap = textwrap.fill(f"Old Scratch BPE (Cũ):     {s['c1_person_scratch_bpe']}", width=88)
            g_wrap = textwrap.fill(f"C1-Person-GPT2 (Ours):   {s['c1_person_gpt2']}", width=88)

            ax_txt.text(0.025, 0.65, t_wrap, fontsize=8.3, color="#334155", va="center")
            ax_txt.text(0.025, 0.40, o_wrap, fontsize=8.3, color="#9F1239", va="center", family="DejaVu Sans")
            ax_txt.text(
                0.025,
                0.15,
                g_wrap,
                fontsize=8.6,
                fontweight="bold",
                color="#065F46" if row_i < 4 else "#9F1239",
                va="center",
            )

    fig.text(
        0.5,
        0.002,
        "Ghi chú: Toàn bộ ảnh đều trích trực tiếp từ tập holdout chưa từng thấy khi huấn luyện. Ca lỗi #1 minh họa prior ảo giác từ hộp COCO 'cup' lân cận; "
        "Ca lỗi #2 minh họa lặp mệnh đề (đã xử lý trên live demo bằng repetition_penalty = 1.15).",
        ha="center",
        fontsize=8.2,
        style="italic",
        color="#475569",
    )
    return _save(fig, "fig10_qualitative_and_failure_cases.png", artifact_dir)


def _compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_acc = np.zeros(n_bins)
    bin_conf = np.zeros(n_bins)
    bin_cnt = np.zeros(n_bins)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        m = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(m.sum())
        bin_cnt[b] = cnt
        if cnt > 0:
            bin_acc[b] = float(acc[m].mean())
            bin_conf[b] = float(conf[m].mean())
            ece += (cnt / n) * abs(bin_acc[b] - bin_conf[b])
    return 100.0 * ece, bin_acc, bin_conf, bin_cnt


def _risk_coverage_curve(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    order = np.argsort(-conf)
    y_s = y_true[order]
    p_s = pred[order]
    n = len(y_true)
    covs = np.linspace(0.20, 1.00, 33)
    accs, mf1s = [], []
    for c in covs:
        k = max(1, round(c * n))
        yt, yp = y_s[:k], p_s[:k]
        accs.append(100.0 * float((yt == yp).mean()))
        cm = _confusion_matrix(yt, yp, n_classes)
        mf1s.append(100.0 * _macro_f1_from_cm(cm))
    # Exact AURC across 100 coverage grid (risk = 1 - selective_acc)
    full_cov = np.arange(1, n + 1) / float(n)
    cum_correct = np.cumsum((y_s == p_s).astype(np.float64))
    risks = 1.0 - (cum_correct / np.arange(1, n + 1))
    aurc = float(np.trapezoid(risks, full_cov)) * 100.0
    return covs * 100.0, np.asarray(accs), np.asarray(mf1s), aurc


def plot_fig11_risk_coverage_and_calibration(artifact_dir: Path | None) -> Path:
    """Fig 11: Real Risk–Coverage Selective Prediction Curve + Reliability Diagram on MEVA test_new_camera."""
    part_a = json.loads((ROOT / "output/pt_n1_part_a/N1_PART_A_REPORT.json").read_text(encoding="utf-8"))
    b = part_a["variants"]["r1a_dual_oof_blend_det"]
    t_app, t_tr, w, temp = float(b["app_temp_oof"]), float(b["traj_temp_oof"]), float(b["blend_weight_oof"]), float(b["temperature_oof"])

    dev = load_causal_r1_sequences(Path("D:/datasets/meva_n0_clip_dfine"), splits=("validation",))
    map9 = map_22_to_macro_index(dev["classes"], MACRO_9_CLASSES)

    test = load_test_new_camera(Path("D:/datasets/meva_test_new_camera_clip_dfine"))
    app_te, _ = predict_r1_ckpt_logits(ROOT / "output/pt_n1_part_a/r1a_app_temporal_causal.pt", test, device="cpu")
    tr_te, _ = predict_r1_ckpt_logits(ROOT / "output/pt_n1_part_a/r1a_traj_only_ema.pt", test, device="cpu")
    te_l = (app_te / t_app) + w * test["det_valid"].mean(axis=1)[:, None] * (tr_te / t_tr)

    probs_22 = apply_temperature(te_l, temp)
    y_22 = test["y"]
    probs_9 = sum_probs_22_to_macro(probs_22, map9, 9)
    y_9 = map9[y_22]

    cov9, acc9, f19, aurc9 = _risk_coverage_curve(y_9, probs_9, 9)
    cov22, acc22, f122, aurc22 = _risk_coverage_curve(y_22, probs_22, 22)

    # Operating point tau = 0.510 on 9-class (selected strictly on OOF)
    mask_op = probs_9.max(axis=1) >= 0.510
    op_cov = 100.0 * float(mask_op.mean())
    op_acc = 100.0 * float((y_9[mask_op] == probs_9[mask_op].argmax(axis=1)).mean())
    op_f1 = 100.0 * _macro_f1_from_cm(_confusion_matrix(y_9[mask_op], probs_9[mask_op].argmax(axis=1), 9))
    op_diag = 100.0 * balanced_accuracy(y_9[mask_op], probs_9[mask_op].argmax(axis=1), 9)

    ece9, bacc9, bconf9, bcnt9 = _compute_ece(y_9, probs_9, n_bins=10)
    ece22, _, _, _ = _compute_ece(y_22, probs_22, n_bins=10)

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    fig.suptitle(
        f"Dự đoán có chọn lọc (Risk–Coverage) & Độ hiệu chuẩn xác suất (Calibration) — MEVA Unseen Cameras (N = {len(y_9):,})",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: Selective Top-1 Accuracy vs Coverage
    ax = axes[0]
    ax.plot(cov9, acc9, "-o", color="#1D4ED8", lw=2.3, ms=3.5, label=f"R1 9-Class (AURC = {aurc9:.2f} ↓)")
    ax.plot(cov22, acc22, "-s", color="#0D9488", lw=2.1, ms=3.5, label=f"R1 22-Class (AURC = {aurc22:.2f} ↓)")
    ax.axhline(acc9[-1], color="#1D4ED8", ls=":", lw=1.2, alpha=0.65, label=f"Random abstain 9-cl ({acc9[-1]:.1f}%)")
    ax.axhline(acc22[-1], color="#0D9488", ls=":", lw=1.2, alpha=0.65, label=f"Random abstain 22-cl ({acc22[-1]:.1f}%)")
    ax.scatter([op_cov], [op_acc], s=110, color="#E11D48", zorder=6, edgecolor="white", linewidth=1.2)
    ax.annotate(
        f"OOF τ=0.510\nCov={op_cov:.1f}%\nTop-1={op_acc:.2f}%",
        xy=(op_cov, op_acc),
        xytext=(op_cov - 34, op_acc - 16),
        arrowprops={"arrowstyle": "->", "color": "#E11D48", "lw": 1.3},
        fontsize=8.0,
        fontweight="bold",
        color="#9F1239",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF1F2", "edgecolor": "#E11D48", "lw": 0.8},
    )
    ax.set_xlabel("Độ phủ phát nhãn — Coverage (%)")
    ax.set_ylabel("Selective Top-1 Accuracy (%) ↑")
    ax.set_xlim(18, 102)
    ax.set_ylim(54, 100)
    ax.set_title("(a) Đường cong Selective Top-1 theo Coverage")
    ax.grid(True, alpha=0.55)
    ax.legend(loc="lower left", fontsize=7.8)

    # Panel B: Emitted Macro-F1 vs Coverage
    ax = axes[1]
    ax.plot(cov9, f19, "-o", color="#7C3AED", lw=2.3, ms=3.5, label="R1 9-Class Emitted Macro-F1")
    ax.plot(cov22, f122, "-s", color="#D97706", lw=2.1, ms=3.5, label="R1 22-Class Emitted Macro-F1")
    ax.scatter([op_cov], [op_f1], s=110, color="#E11D48", zorder=6, edgecolor="white", linewidth=1.2)
    ax.annotate(
        f"τ=0.510: F1={op_f1:.2f}%\nMean Diag={op_diag:.2f}%",
        xy=(op_cov, op_f1),
        xytext=(op_cov - 38, op_f1 - 15),
        arrowprops={"arrowstyle": "->", "color": "#E11D48", "lw": 1.3},
        fontsize=8.0,
        fontweight="bold",
        color="#6D28D9",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F5F3FF", "edgecolor": "#7C3AED", "lw": 0.8},
    )
    ax.set_xlabel("Độ phủ phát nhãn — Coverage (%)")
    ax.set_ylabel("Emitted Macro-F1 (%) ↑")
    ax.set_xlim(18, 102)
    ax.set_ylim(34, 98)
    ax.set_title("(b) Cải thiện Macro-F1 (không thiên vị lớp đông)")
    ax.grid(True, alpha=0.55)
    ax.legend(loc="lower left", fontsize=8.0)

    # Panel C: 10-Bin Reliability Diagram + ECE
    ax = axes[2]
    edges = np.linspace(0.0, 1.0, 11)
    centers = 0.5 * (edges[:-1] + edges[1:])
    valid = bcnt9 > 0
    ax.plot([0, 1], [0, 1], "--", color="#475569", lw=1.4, label="Hiệu chuẩn lý tưởng (y = x)")
    ax.bar(centers[valid], bacc9[valid], width=0.085, color="#3B82F6", alpha=0.78, edgecolor="#1E3A8A", lw=0.8, label="Độ chính xác thực tế (9-cl)")
    # Gap bars (miscalibration)
    for c, a, cf, cnt in zip(centers, bacc9, bconf9, bcnt9, strict=True):
        if cnt > 20:
            ax.plot([c, c], [a, cf], color="#E11D48", lw=2.0)
    ax.set_xlabel("Xác suất tự tin dự đoán (Confidence)")
    ax.set_ylabel("Độ chính xác thực nghiệm (Empirical Accuracy)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"(c) Biểu đồ hiệu chuẩn (ECE 9-cl = {ece9:.2f}%)")
    ax.grid(True, alpha=0.55)
    ax.legend(loc="upper left", fontsize=8.0)
    ax.text(
        0.97,
        0.08,
        f"Temperature-Scaled OOF:\n• R1 9-Class ECE = {ece9:.2f}%\n• R1 22-Class ECE = {ece22:.2f}%\n• Tương quan tự tin–đúng chặt",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#EFF6FF", "edgecolor": "#2563EB", "lw": 0.9},
    )

    fig.tight_layout()
    return _save(fig, "fig11_risk_coverage_and_calibration.png", artifact_dir)


def plot_fig12_causal_streaming_timeline(artifact_dir: Path | None) -> Path:
    """Fig 12: Real Causal Streaming Timeline (Official UCA Test `Arson027_x264` + Live `cafe_camera_03.mp4`)."""
    u = json.loads((ROOT / "output/pt_uca/official_test/uca_test_predictions_207v.json").read_text(encoding="utf-8"))
    vid = "Arson027_x264"
    preds = u["task2_pred_by_vid"][vid]
    gts = u["task2_gt_by_vid"][vid]

    d = np.load(ROOT / "output/pt_uca/official_test/clip_cache_207v" / f"{vid}.npz")
    cls_a = d["cls"].astype(np.float32)
    ts_a = d["ts"].astype(np.float32)
    norms = cls_a / np.maximum(np.linalg.norm(cls_a, axis=1, keepdims=True), 1e-8)

    # Recompute exact causal cosine similarity curve (window prev 3 frames vs frame i)
    sim_ts = [float(ts_a[0])]
    sim_vals = [1.0]
    seg_start_idx = 0
    for i in range(1, len(ts_a)):
        win_prev = norms[max(seg_start_idx, i - 3) : i].mean(axis=0)
        win_prev /= max(float(np.linalg.norm(win_prev)), 1e-8)
        sim = float(np.dot(win_prev, norms[i]))
        sim_ts.append(float(ts_a[i]))
        sim_vals.append(sim)
        dur = float(ts_a[i] - ts_a[seg_start_idx])
        if (dur >= 6.0 and sim < 0.90) or dur >= 28.0:
            seg_start_idx = i

    fig = plt.figure(figsize=(16.2, 8.8))
    gs = fig.add_gridspec(3, 4, height_ratios=[0.95, 1.35, 1.25], hspace=0.42, wspace=0.08)
    fig.suptitle(
        "Minh họa dòng thời gian nhân quả trực tuyến (Causal Streaming Timeline — không nhìn khung hình tương lai)",
        fontsize=13.0,
        fontweight="bold",
        y=0.99,
    )

    # ── Top (Row 0, span 4): Causal Cosine Similarity Signal ──
    ax_sig = fig.add_subplot(gs[0, :])
    ax_sig.plot(sim_ts, sim_vals, "-o", color="#2563EB", lw=1.9, ms=3.5, label="Độ tương đồng cosine nhân quả sim(h_{≤t-1}, x_t)")
    ax_sig.axhline(0.90, color="#E11D48", ls="--", lw=1.4, label="Ngưỡng cắt biên Val (τ_cos = 0.90)")
    for k, p in enumerate(preds):
        ax_sig.axvline(p["end"], color="#059669", ls=":", lw=1.5, alpha=0.85)
        ax_sig.text(p["end"], 0.985, f"Emit #{k+1}\n({p['end']:.0f}s)", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#065F46",
                    bbox={"boxstyle": "round,pad=0.14", "facecolor": "#ECFDF5", "edgecolor": "#059669", "lw": 0.6})
    t_max = max(float(ts_a[-1]) + 2.0, max(g["end"] for g in gts) + 2.0)
    ax_sig.set_xlim(0, t_max + 4.0)
    ax_sig.set_ylim(min(min(sim_vals) - 0.04, 0.72), 1.03)
    ax_sig.set_ylabel("Cosine Sim")
    ax_sig.set_title(f"(a) Official UCA Test {vid} — Tín hiệu phát hiện biên nhân quả & Thời điểm phát câu ngay tại t", loc="left")
    ax_sig.grid(True, alpha=0.55)
    ax_sig.legend(loc="lower left", fontsize=8.2)

    # ── Middle (Row 1, span 4): Dual Gantt Timeline (GT Human vs Causal Streaming Predicted) ──
    ax_g = fig.add_subplot(gs[1, :])
    ax_g.set_xlim(0, t_max + 4.0)
    ax_g.set_ylim(-0.65, 2.35)

    # Plot GT events (top lanes alternating cleanly)
    gt_lanes = [1.22, 1.68, 2.10]
    for idx, g in enumerate(gts[:5]):
        st, en = float(g["start"]), float(g["end"])
        y0 = gt_lanes[idx % 3]
        ax_g.barh(y0, max(2.5, en - st), left=st, height=0.34, color="#DBEAFE", edgecolor="#1D4ED8", lw=1.2)
        short = textwrap.shorten(g["caption"], width=42, placeholder="...")
        ha = "right" if st > t_max * 0.72 else "left"
        tx = en - 0.6 if ha == "right" else st + 0.6
        ax_g.text(tx, y0, f"GT{idx+1}: {short}", va="center", ha=ha, fontsize=7.3, color="#1E3A8A", fontweight="bold")

    # Plot Causal Predicted Chapters (bottom 3 staggered lanes so zero labels collide)
    pred_lanes = [0.42, 0.02, -0.38]
    for idx, p in enumerate(preds):
        st, en = float(p["start"]), float(p["end"])
        y0 = pred_lanes[idx % 3]
        ax_g.barh(y0, max(2.5, en - st), left=st, height=0.32, color="#D1FAE5", edgecolor="#059669", lw=1.3)
        short = textwrap.shorten(p["caption"], width=36, placeholder="...")
        ha = "right" if st > t_max * 0.68 else "left"
        tx = en - 0.8 if ha == "right" else st + 0.6
        ax_g.text(tx, y0, f"P{idx+1}: {short}", va="center", ha=ha, fontsize=7.3, color="#065F46", fontweight="bold")
        ax_g.scatter([en], [y0], s=36, color="#059669", zorder=5)

    ax_g.axhline(0.82, color="#94A3B8", ls="-", lw=0.9)
    ax_g.set_yticks([0.02, 1.65])
    ax_g.set_yticklabels(["C1-UCA-GPT2\n(Causal Streaming)", "Ground-Truth\n(Người thật viết)"], fontsize=8.8, fontweight="bold")
    ax_g.set_xlabel("Thời gian video (giây)")
    ax_g.grid(True, axis="x", alpha=0.55)

    # ── Bottom (Row 2, 4 cols): Real 4-frame Live Filmstrip from `cafe_camera_03.mp4` ──
    cap = cv2.VideoCapture(str(ROOT / "data/media/cafe_camera_03.mp4"))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    sample_secs = [2.0, 8.0, 14.0, 20.0]

    # Load real D-FINE-M detector once to draw authentic bounding boxes on the 4 café frames
    import torch

    from online_lvc_pt.infra.detector_dfine import FrozenDFinePersonDetector

    det = FrozenDFinePersonDetector.from_pretrained(device="cuda" if torch.cuda.is_available() else "cpu", verify=False)

    for col_i, sec in enumerate(sample_secs):
        ax_f = fig.add_subplot(gs[2, col_i])
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
        ok, bgr = cap.read()
        if ok and bgr is not None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            boxes, scores = det.detect_persons(rgb[None], score_threshold=0.45)[0]
            n_pers = len(boxes)
            for j, (bx, sc) in enumerate(zip(boxes, scores, strict=True)):
                x1, y1, x2, y2 = [int(v) for v in bx]
                cv2.rectangle(rgb, (x1, y1), (x2, y2), (16, 185, 129), 3)
                cv2.putText(
                    rgb,
                    f"P{j+1} {sc:.2f}",
                    (x1, max(22, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (16, 185, 129),
                    2,
                    cv2.LINE_AA,
                )
            ax_f.imshow(rgb)
            ax_f.set_title(
                f"cafe_camera_03 | t = {sec:.0f}s ({n_pers} người)",
                fontsize=8.6,
                fontweight="bold",
                color="#0F172A",
            )
        ax_f.set_xticks([])
        ax_f.set_yticks([])
        for sp in ax_f.spines.values():
            sp.set_edgecolor("#0D9488")
            sp.set_linewidth(1.5)
    cap.release()

    fig.text(
        0.5,
        0.005,
        "(b) Minh họa chạy trực tiếp trên `cafe_camera_03.mp4` (RTX 4060, 1.28 GB VRAM, 8 người đồng thời = 240.6 ms): "
        "D-FINE-M phát hiện người + CausalByteTracker theo dõi + C1-Person-GPT2 sinh mô tả mượt (0 VLM live).",
        ha="center",
        fontsize=8.4,
        fontweight="bold",
        color="#1E293B",
    )
    return _save(fig, "fig12_causal_streaming_timeline.png", artifact_dir)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", type=Path, default=None)
    args = ap.parse_args()
    outs = [
        plot_fig10_qualitative_and_failure_cases(args.artifact_dir),
        plot_fig11_risk_coverage_and_calibration(args.artifact_dir),
        plot_fig12_causal_streaming_timeline(args.artifact_dir),
    ]
    for p in outs:
        print(f"[OK] {p} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
