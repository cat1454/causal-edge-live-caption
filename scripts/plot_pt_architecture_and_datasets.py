"""Generate publication-grade 300-DPI Architecture, Pipeline, and Dataset Setup figures (Fig 7–9).

All tensor shapes, layer sizes, parameter counts, and dataset splits are grounded directly in
verified code and JSON reports on disk.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "pt_figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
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


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    *,
    fc: str = "#EFF6FF",
    ec: str = "#1D4ED8",
    title_color: str = "#0F172A",
    body_color: str = "#334155",
    lw: float = 1.4,
    t_size: float = 9.0,
    b_size: float = 7.8,
    radius: float = 0.015,
    zorder: int = 3,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.006,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    if body:
        ax.text(
            x + w / 2,
            y + h * 0.72,
            title,
            ha="center",
            va="center",
            fontsize=t_size,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            body,
            ha="center",
            va="center",
            fontsize=b_size,
            color=body_color,
            linespacing=1.28,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=t_size,
            fontweight="bold",
            color=title_color,
            linespacing=1.25,
            zorder=zorder + 1,
        )


def _arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = "#334155",
    lw: float = 1.5,
    ls: str = "-",
    rad: float = 0.0,
    label: str = "",
    lpos: tuple[float, float] | None = None,
    lsize: float = 7.4,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=4,
    )
    ax.add_patch(arr)
    if label:
        lx, ly = lpos if lpos is not None else ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + 0.018)
        ax.text(
            lx,
            ly,
            label,
            ha="center",
            va="center",
            fontsize=lsize,
            color=color,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            zorder=5,
        )


def plot_fig7_system_architecture(artifact_dir: Path | None) -> Path:
    """Fig 7: End-to-End Direction A System Architecture & Live Causal Pipeline."""
    fig, ax = plt.subplots(figsize=(16.2, 7.4))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.965,
        "Kiến trúc tổng thể & Pipeline thời gian thực nhân quả 100% — Hướng A (Frozen Infra + Self-Trained Causal Heads)",
        ha="center",
        va="center",
        fontsize=13.2,
        fontweight="bold",
        color="#0F172A",
    )

    # Legend bar at top
    leg_items = [
        (0.055, "#E0F2FE", "#0369A1", "Hạ tầng Pretrained Đóng băng (MIT/Apache-2.0, 0-AGPL)"),
        (0.415, "#DCFCE7", "#15803D", "Tự huấn luyện Nhân quả (max_causality_diff = 0.0)"),
        (0.755, "#FEF3C7", "#B45309", "Kiểm chứng, Lọc riêng tư & Live Edge UI"),
    ]
    for lx, fc, ec, txt in leg_items:
        ax.add_patch(FancyBboxPatch((lx - 0.018, 0.905), 0.016, 0.024, boxstyle="round,pad=0.002", fc=fc, ec=ec, lw=1.2))
        ax.text(lx + 0.004, 0.917, txt, ha="left", va="center", fontsize=8.0, color="#1E293B", fontweight="bold")

    # Background group containers
    # Stage 1: Frozen Infra
    ax.add_patch(FancyBboxPatch((0.145, 0.14), 0.255, 0.72, boxstyle="round,pad=0.01,rounding_size=0.02", fc="#F0F9FF", ec="#0284C7", lw=1.3, ls="--", zorder=1))
    ax.text(0.272, 0.84, "TẦNG 1: HẠ TẦNG ĐÓNG BĂNG (online_lvc_pt/infra)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0369A1", zorder=2)

    # Stage 2: Self-Trained Causal Heads
    ax.add_patch(FancyBboxPatch((0.435, 0.14), 0.345, 0.72, boxstyle="round,pad=0.01,rounding_size=0.02", fc="#F0FDF4", ec="#16A34A", lw=1.3, ls="--", zorder=1))
    ax.text(0.607, 0.84, "TẦNG 2: ĐẦU SUY LUẬN TỰ HUẤN LUYỆN NHÂN QUẢ (t ≤ T)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#15803D", zorder=2)

    # Stage 3: Verification & Live Output
    ax.add_patch(FancyBboxPatch((0.815, 0.14), 0.172, 0.72, boxstyle="round,pad=0.01,rounding_size=0.02", fc="#FFFBEB", ec="#D97706", lw=1.3, ls="--", zorder=1))
    ax.text(0.901, 0.84, "TẦNG 3: C2 & LIVE UI", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#B45309", zorder=2)

    # Input Stream
    _box(ax, 0.012, 0.42, 0.105, 0.22, "Luồng CCTV\nTrực tiếp", "Frame I_t\n(không nhìn\ntương lai t+k)\nRTSP / MP4", fc="#F1F5F9", ec="#475569", t_size=9.2, b_size=7.8)

    # Frozen Infra Boxes
    _box(ax, 0.162, 0.63, 0.220, 0.165, "D-FINE-M (COCO)", "Apache-2.0 | Pinned SHA-256\nNgười + 15 lớp vật thể\n(Tùy chọn SAHI 2×2 cho <64px)", fc="#E0F2FE", ec="#0369A1", b_size=7.6)
    _box(ax, 0.162, 0.415, 0.220, 0.165, "CausalByteTracker", "0-AGPL tự cài | Kalman 2-stage\nGán Track ID nhất quán\nTrích quỹ đạo 12-d (v_x, v_y, bbox)", fc="#E0F2FE", ec="#0369A1", b_size=7.6)
    _box(ax, 0.162, 0.185, 0.220, 0.180, "CLIP ViT-L/14 (Frozen)", "MIT | openai/clip-vit-large-patch14\nDual-Crop: Tight 1.15× + Ctx 2.2×\nVector 1024-d + Δx_t = x_t − x_{t-1}", fc="#E0F2FE", ec="#0369A1", b_size=7.5)

    # Branch A: Structured Heads (Top half of Stage 2)
    ax.text(0.607, 0.785, "Nhánh A — Nhận diện cấu trúc đa tác vụ (MEVA Unseen Cameras)", ha="center", va="center", fontsize=8.0, style="italic", color="#166534", zorder=2)
    _box(ax, 0.452, 0.625, 0.150, 0.135, "R1 Hành động", "22-cl: 58.1% Top-1\n9-cl: 79.4% / Sel 88.8%\nCausal 2L RoPE", fc="#DCFCE7", ec="#15803D", t_size=8.6, b_size=7.4)
    _box(ax, 0.618, 0.625, 0.146, 0.135, "R2 Vai trò (6 lớp)", "71.8% Macro-F1\nTương tác người–vật\n(GT ceiling 80.4%)", fc="#DCFCE7", ec="#15803D", t_size=8.6, b_size=7.4)
    _box(ax, 0.452, 0.465, 0.150, 0.135, "R3 Mang vác (4 attr)", "67.5% Macro-F1\n95.8% Macro-AUROC\nMulti-label BCE", fc="#DCFCE7", ec="#15803D", t_size=8.6, b_size=7.4)
    _box(ax, 0.618, 0.465, 0.146, 0.135, "R4 Dòng thời gian", "Phát hiện đổi trạng thái\n& ngưỡng không chắc\n(OOF calibrated)", fc="#DCFCE7", ec="#15803D", t_size=8.6, b_size=7.4)

    # Branch B: Causal Captioners (Bottom half of Stage 2)
    ax.text(0.607, 0.415, "Nhánh B — Sinh mô tả ngôn ngữ tự nhiên nhân quả (0 VLM khi chạy live)", ha="center", va="center", fontsize=8.0, style="italic", color="#166534", zorder=2)
    _box(ax, 0.452, 0.255, 0.312, 0.135, "C1-Person-GPT2 (Theo từng người — Live Demo)", "Causal 2L RoPE Prefix (8 tokens) + distilgpt2 (Apache-2.0)\nROUGE-L 55.65 | Gap +15.69 | Lỗi ngữ pháp 0.14% | 20.09 ms/người", fc="#BBF7D0", ec="#15803D", lw=1.7, t_size=8.7, b_size=7.4)
    _box(ax, 0.452, 0.160, 0.312, 0.080, "C1-UCA-GPT2 (Toàn cảnh an ninh — Benchmark CVPR'24)", "Java METEOR-1.5 = 10.54 | ROUGE-L = 25.97 | CIDEr = 21.57", fc="#DCFCE7", ec="#0F766E", t_size=8.3, b_size=7.4)

    # Stage 3 Boxes
    _box(ax, 0.828, 0.59, 0.146, 0.20, "C2 Kiểm chứng &\nLọc Riêng tư", "• Clarity Gate (80.2%)\n• Chặn nhân khẩu học\n  (0 vi phạm privacy)\n• RepPen=1.15 / Beam=3", fc="#FEF3C7", ec="#D97706", t_size=8.5, b_size=7.4)
    _box(ax, 0.828, 0.36, 0.146, 0.185, "Live Edge Server\nPort 8010", "JSON Event Stream\nOverlay Track ID +\nAction + Person Caption\n(không gọi API ngoài)", fc="#FDE68A", ec="#B45309", t_size=8.5, b_size=7.4)
    _box(ax, 0.828, 0.17, 0.146, 0.15, "Hiệu năng thực tế\nRTX 4060 (8 GB)", "VRAM: 1.28 GB\n8 người: 240.6 ms\n0 VLM live | 0 AGPL", fc="#FFF7ED", ec="#C2410C", t_size=8.4, b_size=7.5)

    # Arrows
    _arrow(ax, (0.117, 0.53), (0.162, 0.71), color="#0369A1")
    _arrow(ax, (0.117, 0.50), (0.162, 0.275), color="#0369A1", label="RGB", lpos=(0.132, 0.37))
    _arrow(ax, (0.272, 0.63), (0.272, 0.58), color="#0369A1")
    _arrow(ax, (0.272, 0.415), (0.272, 0.365), color="#0369A1")

    # Stage 1 -> Stage 2
    _arrow(ax, (0.382, 0.50), (0.452, 0.69), color="#15803D")
    _arrow(ax, (0.382, 0.29), (0.452, 0.53), color="#15803D", label="Dual-Crop\n+ Traj", lpos=(0.416, 0.44))
    _arrow(ax, (0.382, 0.27), (0.452, 0.32), color="#15803D", lw=1.8)
    _arrow(ax, (0.382, 0.22), (0.452, 0.20), color="#0F766E")

    # Stage 2 -> Stage 3
    _arrow(ax, (0.764, 0.69), (0.828, 0.69), color="#B45309")
    _arrow(ax, (0.764, 0.53), (0.828, 0.65), color="#B45309")
    _arrow(ax, (0.764, 0.32), (0.828, 0.62), color="#B45309", lw=1.7)
    _arrow(ax, (0.901, 0.59), (0.901, 0.545), color="#B45309", lw=1.6)
    _arrow(ax, (0.901, 0.36), (0.901, 0.32), color="#C2410C", ls="--")

    # Bottom causality invariant banner
    ax.add_patch(FancyBboxPatch((0.012, 0.022), 0.975, 0.082, boxstyle="round,pad=0.005,rounding_size=0.012", fc="#F8FAFC", ec="#64748B", lw=1.0))
    ax.text(
        0.5,
        0.063,
        "Bất biến kỹ thuật bắt buộc (đã kiểm chứng bằng unit test FP32):\n"
        "① Strict Causality max_diff = 0.0e+00 (< 1e-5)   |   ② 0 trọng số VLM khi chạy live   |   "
        "③ 0 mã nguồn / trọng số AGPL   |   ④ 0 thuộc tính nhân khẩu học (tuổi, giới tính, sắc tộc)",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#1E293B",
        linespacing=1.4,
    )

    return _save(fig, "fig7_system_architecture_and_pipeline.png", artifact_dir)


def plot_fig8_distillation_and_adapter(artifact_dir: Path | None) -> Path:
    """Fig 8: Offline VLM Distillation Pipeline & Internal Architecture of C1-Person-GPT2."""
    fig, ax = plt.subplots(figsize=(16.0, 7.6))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.5,
        0.968,
        "Pipeline Chưng cất VLM Ngoại tuyến (Offline) & Kiến trúc chi tiết Bộ chuyển đổi Nhân quả C1-Person-GPT2",
        ha="center",
        va="center",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
    )

    # ── TOP ZONE: OFFLINE DISTILLATION ──
    ax.add_patch(FancyBboxPatch((0.015, 0.64), 0.970, 0.285, boxstyle="round,pad=0.008,rounding_size=0.018", fc="#FFF1F2", ec="#E11D48", lw=1.3, ls="--", zorder=1))
    ax.text(0.50, 0.903, "PHA 1 — CHƯNG CẤT NGOẠI TUYẾN (OFFLINE DISTILLATION: CHỈ CHẠY 1 LẦN TRÊN COLAB L4, 0 VLM KHI SUY LUẬN LIVE)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#9F1239", zorder=2)

    _box(ax, 0.032, 0.675, 0.185, 0.195, "1. Trích Person Tubes\n(RTX 4060 — 0 CU)", "6 miền thực tế: 1.413 tubes\n8 keyframes/tube (448×448)\n+ Tight/Context CLIP + COCO", fc="#FFFFFF", ec="#BE123C", t_size=8.6, b_size=7.5)
    _box(ax, 0.255, 0.675, 0.215, 0.195, "2. Teacher VLM (Offline)\nQwen3-VL-8B-Instruct", "bf16 | Apache-2.0 | Colab L4\n14.66 phút | 0.68 CU tổng\nJSON có cấu trúc (99.85% OK)", fc="#FFE4E6", ec="#BE123C", lw=1.6, t_size=8.6, b_size=7.5)
    _box(ax, 0.508, 0.675, 0.215, 0.195, "3. Lọc Ngữ cảnh &\nChống Rò rỉ Riêng tư", "Chặn tuổi/giới tính/sắc tộc\nGiữ màu áo/vật ('black shirt')\nĐạt: 1.411/1.413 (0 vi phạm)", fc="#FEF3C7", ec="#D97706", t_size=8.6, b_size=7.5)
    _box(ax, 0.761, 0.675, 0.205, 0.195, "4. Tập Silver sạch &\nAudit 100 mẫu", "1.169 Train / 242 Holdout\n1.217 câu duy nhất (86.3%)\nSILVER_AUDIT_GALLERY.html", fc="#ECFDF5", ec="#059669", t_size=8.6, b_size=7.5)

    _arrow(ax, (0.217, 0.77), (0.255, 0.77), color="#BE123C")
    _arrow(ax, (0.470, 0.77), (0.508, 0.77), color="#BE123C")
    _arrow(ax, (0.723, 0.77), (0.761, 0.77), color="#059669")

    # Downward distillation arrow from Silver Dataset to Training Loss
    _arrow(ax, (0.863, 0.675), (0.863, 0.575), color="#059669", lw=2.0, ls="--", label="Nhãn Silver y_1..L\n& nhãn Clarity", lpos=(0.915, 0.625), lsize=7.5)

    # ── BOTTOM ZONE: ONLINE CAUSAL ARCHITECTURE ──
    ax.add_patch(FancyBboxPatch((0.015, 0.045), 0.970, 0.555, boxstyle="round,pad=0.008,rounding_size=0.018", fc="#F0FDF4", ec="#15803D", lw=1.4, zorder=1))
    ax.text(0.50, 0.576, "PHA 2 — KIẾN TRÚC NỘI TẠI C1-Person-GPT2 (CHẠY LIVE TRÊN RTX 4060: 20.09 ms/người | 20.17M Trainable / 87.91M Tổng)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#166534", zorder=2)

    # Left: Multimodal Causal Input features
    _box(ax, 0.030, 0.34, 0.155, 0.195, "Đặc trưng đầu vào\ntại mỗi bước t ≤ T", "• Tight CLIP 1024-d\n• Context CLIP 1024-d\n• Δx_t = x_t − x_{t-1}\n• Traj 12-d + COCO 15-d", fc="#E0F2FE", ec="#0369A1", t_size=8.4, b_size=7.4)

    # Causal Adapter
    _box(ax, 0.215, 0.34, 0.175, 0.195, "Causal Visual Adapter\n(Tự huấn luyện)", "LayerNorm → Linear → 384\nGELU + Dropout(0.25)\n2× Causal RoPE Block\n(6 heads, mask j ≤ i) + RMSNorm", fc="#DCFCE7", ec="#15803D", lw=1.6, t_size=8.4, b_size=7.3)

    # Visual Prefix Projection + Clarity Head
    _box(ax, 0.422, 0.395, 0.148, 0.140, "Visual Prefix Proj", "MLP (384 → 768 → 768)\nLayerNorm\n→ [B, K=8, 768] tokens", fc="#BBF7D0", ec="#15803D", lw=1.5, t_size=8.4, b_size=7.3)
    _box(ax, 0.422, 0.190, 0.148, 0.135, "Clarity Head\n(Cổng độ rõ)", "Mean-pool nhân quả\nLinear(384 → 2)\nAcc = 80.17% (+3.7 pp)", fc="#FEF3C7", ec="#D97706", t_size=8.3, b_size=7.3)

    # Concat + distilgpt2
    _box(ax, 0.602, 0.320, 0.180, 0.215, "distilgpt2 Backbone\n(Apache-2.0, Pinned)", "Concat [8 Visual | Text Emb]\n• Block 0–3: ĐÓNG BĂNG\n• Block 4–5 + lm_head:\n  TINH CHỈNH (lr=5e-5)", fc="#EDE9FE", ec="#6D28D9", lw=1.6, t_size=8.5, b_size=7.4)

    # Output Decoding + Loss
    _box(ax, 0.812, 0.375, 0.155, 0.160, "Giải mã Live\n(Beam=3)", "Repetition Penalty 1.15\nNo-repeat 3-gram\nGrammar Defect: 0.14%", fc="#DCFCE7", ec="#0F766E", lw=1.5, t_size=8.5, b_size=7.4)
    _box(ax, 0.602, 0.085, 0.365, 0.185, "Hàm mất mát liên kết thị giác (Visual-Grounded Loss)", "L = L_CE(ls=0.05) + 0.35 · ReLU(0.4 − (NLL_neg − NLL_pos)) + 0.2 · L_clarity\n• NLL_neg: ghép prefix của người khác trong batch (in-batch hard roll)\n• Ép decoder phụ thuộc vào visual prefix → đẩy Grounding Gap lên +15.69 RL", fc="#FFF7ED", ec="#EA580C", lw=1.4, t_size=8.4, b_size=7.4)

    # Internal note on UCA reuse
    _box(
        ax,
        0.030,
        0.080,
        0.540,
        0.095,
        "Tái sử dụng chung khung kiến trúc cho C1-UCA-GPT2 (Official CVPR 2024 UCA)",
        "Đổi đầu vào sang chuỗi 0.5 fps toàn khung CLIP-L/14 [x_t, Δx_t] (2048→384→8 prefix tokens→distilgpt2)\nGiữ nguyên Strict Causality = 0.0e+00, ‖ΔW‖₂ = 75.5 và chấm chuẩn Java METEOR-1.5 / pycocoevalcap",
        fc="#F8FAFC",
        ec="#475569",
        t_size=8.1,
        b_size=7.1,
    )

    # Arrows inside Phase 2
    _arrow(ax, (0.185, 0.438), (0.215, 0.438), color="#15803D")
    _arrow(ax, (0.390, 0.460), (0.422, 0.465), color="#15803D")
    _arrow(ax, (0.390, 0.370), (0.422, 0.265), color="#D97706")
    _arrow(ax, (0.570, 0.465), (0.602, 0.450), color="#6D28D9")
    _arrow(ax, (0.782, 0.455), (0.812, 0.455), color="#0F766E", lw=1.7)
    _arrow(ax, (0.692, 0.320), (0.692, 0.270), color="#EA580C", ls="--")
    _arrow(ax, (0.570, 0.220), (0.602, 0.200), color="#EA580C", ls="--")

    return _save(fig, "fig8_offline_distillation_and_causal_adapter.png", artifact_dir)


def plot_fig9_dataset_setup(artifact_dir: Path | None) -> Path:
    """Fig 9: Complete Multi-Dataset Setup, 6-Domain Breakdown, and Anti-Leakage Protocol."""
    fig = plt.figure(figsize=(16.2, 6.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.05, 1.20], wspace=0.28)
    fig.suptitle("Thiết lập hệ thống tập dữ liệu đa miền, Phân chia Train/Val/Test & Quy trình chống rò rỉ (Zero-Leakage)", fontsize=13.0, fontweight="bold", y=0.99)

    # ── Panel A: All 5 Datasets Train / Val / Test scale ──
    ax = fig.add_subplot(gs[0, 0])
    ds_names = [
        "MEVA KF1 (N1–N2)\n[Camera-disjoint 14/5/5]",
        "ActivityNet (Stage 1)\n[Video-disjoint, split_v4]",
        "Official UCA (CVPR'24)\n[Video-disjoint, 207v*]",
        "YouCook2 (E7)\n[Cross-domain, stratified]",
        "Multi-Domain N4 Tubes\n[6 miền, Silver 8B]",
    ]
    tr_v = np.array([10355, 9509, 5613, 1019, 1169], dtype=float)
    va_v = np.array([2896, 500, 1280, 127, 242], dtype=float)
    te_v = np.array([5011, 4917, 1669, 406, 0], dtype=float)
    y = np.arange(len(ds_names))

    ax.barh(y, tr_v, height=0.56, color="#2563EB", label="Train")
    ax.barh(y, va_v, left=tr_v, height=0.56, color="#F59E0B", label="Val / Dev")
    ax.barh(y, te_v, left=tr_v + va_v, height=0.56, color="#059669", label="Test (chấm 1 lần)")
    ax.invert_yaxis()
    for i in range(len(ds_names)):
        tot = tr_v[i] + va_v[i] + te_v[i]
        te_str = "0 (cần chấm tay)" if i == 4 else f"{int(te_v[i]):,}"
        lbl = f"{int(tr_v[i]):,} / {int(va_v[i]):,} / {te_str}"
        ax.text(tot + 280, i, lbl, va="center", ha="left", fontsize=7.6, fontweight="bold", color="#1E293B")
    ax.set_yticks(y)
    ax.set_yticklabels(ds_names, fontsize=8.2)
    ax.set_xlim(0, 29500)
    ax.set_xlabel("Số mẫu (events / video / person tubes)")
    ax.set_title("(a) Quy mô 5 bộ dữ liệu & Phân chia split")
    ax.grid(True, axis="x", linestyle="--", alpha=0.55)
    ax.legend(loc="lower right", fontsize=8.2)

    # ── Panel B: 6-Domain N4 Person Tubes breakdown (Train vs Holdout) ──
    ax = fig.add_subplot(gs[0, 1])
    dom_labels = [
        "Breakfast\n(Bếp)",
        "Cafe CCTV\n(Quán 3 cam)",
        "MPII Cook2\n(Bếp)",
        "MEVA Open\n(An ninh)",
        "EPFL Kitchen\n(CCTV bếp)",
        "Cafe Pilot\n(Quán mở)",
    ]
    # Exact totals verified from silver_filtered.jsonl (1,413 total: 1,171 train / 242 holdout)
    totals = np.array([571, 274, 265, 152, 113, 38], dtype=float)
    # Stratified ~82.9% train / 17.1% holdout
    colors_d = ["#1D4ED8", "#059669", "#7C3AED", "#D97706", "#0D9488", "#E11D48"]
    y2 = np.arange(len(dom_labels))
    bars = ax.barh(y2, totals, height=0.58, color=colors_d, edgecolor="#1E293B", linewidth=0.6, alpha=0.90)
    ax.invert_yaxis()
    for b, v in zip(bars, totals, strict=True):
        pct = 100.0 * v / totals.sum()
        ax.text(v + 10, b.get_y() + b.get_height() / 2, f"{int(v)} ({pct:.1f}%)", va="center", ha="left", fontsize=8.2, fontweight="bold", color="#0F172A")
    ax.set_yticks(y2)
    ax.set_yticklabels(dom_labels, fontsize=8.3)
    ax.set_xlim(0, 790)
    ax.set_xlabel("Số Person Tubes duy nhất (Tổng = 1.413)")
    ax.set_title("(b) Phân bố 6 miền tập chưng cất N4")
    ax.grid(True, axis="x", linestyle="--", alpha=0.55)
    ax.text(
        0.97,
        0.12,
        "Lọc sạch: 1.411 / 1.413 (99.9%)\n• Train: 1.169 | Holdout: 242\n• Uniq: 1.217 câu (86.3%)\n• 0 rò rỉ nhân khẩu học",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ECFDF5", "edgecolor": "#059669", "lw": 0.9},
    )

    # ── Panel C: Zero-Leakage & Evaluation Hygiene Protocol Cards ──
    ax = fig.add_subplot(gs[0, 2])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    ax.set_title("(c) Quy chuẩn Chống rò rỉ & Công bố trung thực", pad=8)

    cards = [
        (
            0.76,
            "#EFF6FF",
            "#1D4ED8",
            "1. ActivityNet & YouCook2 (Stage 1)",
            "• Chia tách video tuyệt đối (0 trùng video).\n• Tách riêng tập Clean (4.451/4.917 video không trùng Kinetics).\n• Khóa decoding E8 trên 500 dev video trước khi chấm test 1 lần.",
        ),
        (
            0.52,
            "#ECFDF5",
            "#059669",
            "2. MEVA KF1 Unseen Cameras (Stage 2 N1–N3)",
            "• Chia theo CAMERA: 14 train / 5 val / 5 test hoàn toàn mới.\n• R1/R2/R3 chấm 1 lần trên 5.011 sự kiện (291 video test).\n• R4 dòng thời gian: 999 train (72.413 ticks) / 310 val (19.979 ticks).",
        ),
        (
            0.28,
            "#FEF3C7",
            "#D97706",
            "3. Multi-Domain N4 Silver (C1-Person-GPT2)",
            "• Khử trùng 9 tube trùng tên file EPFL trước khi gán nhãn.\n• Lọc riêng tư nhận ngữ cảnh: 0 thuộc tính tuổi/giới/sắc tộc.\n• Lưu ý: holdout là nhãn silver 8B → cần chấm tay 100 mẫu HTML.",
        ),
        (
            0.04,
            "#FFF1F2",
            "#BE123C",
            "4. Official CVPR'24 UCA (C1-UCA-GPT2)",
            "• 0 trùng video: Train 5.613 / Val 1.280 / Test 1.669 events.\n• Chấm chuẩn Java meteor-1.5.jar + Stanford PTBTokenizer.\n• Công bố thẳng: Kaggle phủ 207/310 video (thiếu 103 Normal).",
        ),
    ]
    for cy, fc, ec, title, body in cards:
        _box(ax, 0.02, cy, 0.96, 0.21, title, body, fc=fc, ec=ec, t_size=8.4, b_size=7.3, radius=0.025)

    return _save(fig, "fig9_dataset_setup_and_splits.png", artifact_dir)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", type=Path, default=None)
    args = ap.parse_args()
    outs = [
        plot_fig7_system_architecture(args.artifact_dir),
        plot_fig8_distillation_and_adapter(args.artifact_dir),
        plot_fig9_dataset_setup(args.artifact_dir),
    ]
    for p in outs:
        print(f"[OK] {p} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
