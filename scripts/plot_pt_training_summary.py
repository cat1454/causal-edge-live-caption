"""Generate publication-grade 300-DPI figures of ALL Direction A training, ablation,
fine-tuning, and official benchmark results from real logged JSONs/histories.

Outputs PNGs into both `output/pt_figures/` and optional `--artifact-dir`.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "pt_figures"

# Clean academic styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "legend.framealpha": 0.92,
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFBFC",
})

PAL = {
    "navy": "#1E3A8A",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "emerald": "#059669",
    "amber": "#D97706",
    "rose": "#E11D48",
    "purple": "#7C3AED",
    "slate": "#475569",
    "gray": "#94A3B8",
}


def _load(rel: str) -> Any:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _save(fig: plt.Figure, name: str, artifact_dir: Path | None) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dst = OUT_DIR / name
    fig.savefig(dst, dpi=300, bbox_inches="tight")
    plt.close(fig)
    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dst, artifact_dir / name)
    return dst


def plot_fig1_stage1_c1_curves(artifact_dir: Path | None) -> Path:
    """Fig 1: Stage 1 C1 ActivityNet 12-ep training dynamics + YouCook2 6-ep curve."""
    h12 = _load("output/pt_c1/run01/history.json")
    hyc = _load("output/pt_c1/e7_youcook2_ep12/history.json")

    ep12 = [r["epoch"] for r in h12]
    ce12 = [r["train_ce"] for r in h12]
    mg12 = [r["train_margin"] for r in h12]
    ngap12 = [r["dev_nll_gap"] for r in h12]
    rl12 = [r["ls_rougel"] for r in h12]
    gap12 = [r["gap_rougel"] for r in h12]
    uniq12 = [r["uniq_ratio"] * 100.0 for r in h12]

    ep_yc = [r["epoch"] for r in hyc]
    ce_yc = [r["train_ce"] for r in hyc]
    ngap_yc = [r["dev_nll_gap"] for r in hyc]
    uniq_yc = [r["uniq_ratio"] * 100.0 for r in hyc]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    fig.suptitle("Stage 1 — Quá trình huấn luyện C1 Causal Captioner (ActivityNet & YouCook2)", fontsize=13, fontweight="bold", y=1.02)

    # Panel A: Loss & Dev NLL Gap (ActivityNet 12 ep)
    ax = axes[0]
    l1 = ax.plot(ep12, ce12, "-o", color=PAL["blue"], lw=2.0, ms=4.5, label="Train CE Loss")
    l2 = ax.plot(ep12, [m * 10.0 for m in mg12], "--s", color=PAL["rose"], lw=1.6, ms=4.0, label="Train Margin ×10")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss", color=PAL["blue"])
    ax.set_title("(a) ActivityNet: Loss & Dev NLL Gap (12 ep)")
    ax.set_xticks(ep12)
    ax.grid(True, alpha=0.6)
    ax2 = ax.twinx()
    l3 = ax2.plot(ep12, ngap12, "-^", color=PAL["emerald"], lw=2.0, ms=4.5, label="Dev NLL Gap (↑)")
    ax2.set_ylabel("Dev NLL Grounding Gap", color=PAL["emerald"])
    ax2.set_ylim(0.95, 1.50)
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="center right")

    # Panel B: Dev ROUGE-L, Grounding Gap RL, Uniqueness
    ax = axes[1]
    l1 = ax.plot(ep12, rl12, "-o", color=PAL["navy"], lw=2.0, ms=4.5, label="Dev ROUGE-L")
    l2 = ax.plot(ep12, gap12, "-s", color=PAL["teal"], lw=2.0, ms=4.5, label="Grounding Gap RL (↑)")
    ax.axvspan(1.7, 4.3, color="#FEF3C7", alpha=0.55, label="Vùng hội tụ sớm (ep 2–4)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("ROUGE-L / Gap (×100)")
    ax.set_title("(b) ActivityNet: Chất lượng & Độ đa dạng câu")
    ax.set_xticks(ep12)
    ax.set_ylim(4, 27)
    ax.grid(True, alpha=0.6)
    ax2 = ax.twinx()
    l3 = ax2.plot(ep12, uniq12, ":D", color=PAL["purple"], lw=1.8, ms=4.0, label="Uniqueness (%)")
    ax2.set_ylabel("Caption Uniqueness (%)", color=PAL["purple"])
    ax2.set_ylim(45, 80)
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=8)

    # Panel C: YouCook2 Cross-Domain 6-ep training
    ax = axes[2]
    l1 = ax.plot(ep_yc, ce_yc, "-o", color=PAL["amber"], lw=2.0, ms=5.0, label="Train CE Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train CE Loss", color=PAL["amber"])
    ax.set_title("(c) YouCook2 Cross-Domain (6 ep)")
    ax.set_xticks(ep_yc)
    ax.grid(True, alpha=0.6)
    ax2 = ax.twinx()
    l2 = ax2.plot(ep_yc, ngap_yc, "-^", color=PAL["emerald"], lw=2.0, ms=5.0, label="Dev NLL Gap")
    l3 = ax2.plot(ep_yc, [u / 40.0 for u in uniq_yc], "--D", color=PAL["purple"], lw=1.7, ms=4.5, label="Uniqueness / 40")
    ax2.set_ylabel("Dev NLL Gap / Scaled Uniq", color=PAL["emerald"])
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="center right")

    fig.tight_layout()
    return _save(fig, "fig1_stage1_c1_training_curves.png", artifact_dir)


def plot_fig2_stage1_ablations_e8(artifact_dir: Path | None) -> Path:
    """Fig 2: Stage 1 Ablation Study (E4/E5) & E8 Decoding Fine-Tuning."""
    # Load E4/Main/E5
    main_runs = [_load(f"output/pt_c1/{n}/result.json")["best"] for n in ("run02_ep4", "main_s11", "main_s22")]
    nomg_runs = [_load(f"output/pt_c1/{n}/result.json")["best"] for n in ("e4a_no_margin", "nomargin_s11", "nomargin_s22")]
    abls = [
        ("Main Full\n(3 seeds)", float(np.mean([r["gap_rougel"] for r in main_runs])), float(np.std([r["gap_rougel"] for r in main_runs])), float(np.mean([r["uniq_ratio"] for r in main_runs])) * 100.0, PAL["blue"]),
        ("No Margin\n(3 seeds)", float(np.mean([r["gap_rougel"] for r in nomg_runs])), float(np.std([r["gap_rougel"] for r in nomg_runs])), float(np.mean([r["uniq_ratio"] for r in nomg_runs])) * 100.0, PAL["amber"]),
        ("Rand Neg\n(E4b)", _load("output/pt_c1/e4b_random_neg/result.json")["best"]["gap_rougel"], 0.0, _load("output/pt_c1/e4b_random_neg/result.json")["best"]["uniq_ratio"] * 100.0, PAL["teal"]),
        ("No WDrop\n(E4c)", _load("output/pt_c1/e4c_no_word_dropout/result.json")["best"]["gap_rougel"], 0.0, _load("output/pt_c1/e4c_no_word_dropout/result.json")["best"]["uniq_ratio"] * 100.0, PAL["slate"]),
        ("Prefix\nd=0.0", _load("output/pt_c1/e5_prefix_d0/result.json")["best"]["gap_rougel"], 0.0, _load("output/pt_c1/e5_prefix_d0/result.json")["best"]["uniq_ratio"] * 100.0, PAL["rose"]),
        ("Prefix\nd=0.3", _load("output/pt_c1/e5_prefix_d03/result.json")["best"]["gap_rougel"], 0.0, _load("output/pt_c1/e5_prefix_d03/result.json")["best"]["uniq_ratio"] * 100.0, PAL["purple"]),
        ("Prefix\nd=0.5", _load("output/pt_c1/e5_prefix_d05/result.json")["best"]["gap_rougel"], 0.0, _load("output/pt_c1/e5_prefix_d05/result.json")["best"]["uniq_ratio"] * 100.0, PAL["emerald"]),
    ]

    e8 = _load("output/pt_e8/E8_DEV_REPORT.json")["variants"]
    e8_keys = ["greedy", "greedy+vocab", "greedy+norepeat3", "greedy+vocab+norepeat3", "beam3+vocab+norepeat3"]
    e8_labels = ["Greedy", "Greedy\n+Vocab", "Greedy\n+NoRep3", "Greedy\n+Voc+NoRep3", "Beam=3\n+Voc+NoRep3\n(Locked)"]
    e8_rl = [e8[k]["ls_rougel"] for k in e8_keys]
    e8_gap = [e8[k]["gap_rougel"] for k in e8_keys]
    e8_m = [e8[k]["ls_meteor"] for k in e8_keys]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.9))
    fig.suptitle("Stage 1 — Thí nghiệm cắt bỏ thành phần (Ablation E4/E5) & Tinh chỉnh giải mã (E8)", fontsize=13, fontweight="bold", y=1.02)

    # Panel A: Ablation Gap RL + Uniqueness
    ax = axes[0]
    x = np.arange(len(abls))
    w = 0.38
    gaps = [a[1] for a in abls]
    errs = [a[2] for a in abls]
    uniqs = [a[3] for a in abls]
    cols = [a[4] for a in abls]

    bars1 = ax.bar(x - w / 2, gaps, width=w, yerr=errs, capsize=3, color=cols, alpha=0.90, edgecolor="#1E293B", linewidth=0.6, label="Grounding Gap RL (trục trái)")
    ax.set_ylabel("Grounding Gap ROUGE-L (↑)", color=PAL["navy"])
    ax.set_ylim(0, 10.6)
    ax.set_xticks(x)
    ax.set_xticklabels([a[0] for a in abls], fontsize=8.3)
    ax.set_title("(a) Ablation E4/E5: Grounding Gap & Uniqueness")
    ax.grid(True, axis="y", alpha=0.55)
    for b in bars1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.25, f"+{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2 = ax.twinx()
    bars2 = ax2.bar(x + w / 2, uniqs, width=w, color="#CBD5E1", edgecolor="#475569", hatch="///", linewidth=0.6, label="Uniqueness % (trục phải)")
    ax2.set_ylabel("Caption Uniqueness (%)", color=PAL["slate"])
    ax2.set_ylim(0, 100)
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.5, color="#334155")
    ax2.annotate(
        "Mode collapse\n(14.7% uniq)",
        xy=(4 + w / 2, 18.0),
        xytext=(3.2, 37.0),
        arrowprops={"arrowstyle": "->", "color": PAL["rose"], "lw": 1.3},
        fontsize=8.0,
        color=PAL["rose"],
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFF1F2", "edgecolor": PAL["rose"], "lw": 0.7},
    )
    h1, _ = ax.get_legend_handles_labels()
    h2, _ = ax2.get_legend_handles_labels()
    ax.legend(h1[:1] + h2[:1], ["Grounding Gap RL (×100)", "Uniqueness (%)"], loc="upper right", fontsize=8)

    # Panel B: E8 Decoding progression
    ax = axes[1]
    x2 = np.arange(len(e8_keys))
    l1 = ax.plot(x2, e8_rl, "-o", color=PAL["navy"], lw=2.2, ms=6.5, label="Dev ROUGE-L (trục trái)")
    for xi, yi in zip(x2, e8_rl, strict=True):
        ax.text(xi, yi + 0.08, f"{yi:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PAL["navy"])
    ax.set_xticks(x2)
    ax.set_xticklabels(e8_labels, fontsize=8.5)
    ax.set_ylabel("ROUGE-L (×100)", color=PAL["navy"])
    ax.set_ylim(23.8, 25.1)
    ax.set_title("(b) Tinh chỉnh giải mã E8 (ActivityNet Dev)")
    ax.grid(True, alpha=0.55)

    ax2 = ax.twinx()
    l2 = ax2.plot(x2, e8_gap, "-s", color=PAL["emerald"], lw=2.2, ms=6.0, label="Grounding Gap RL (trục phải)")
    l3 = ax2.plot(x2, e8_m, "--^", color=PAL["amber"], lw=1.9, ms=5.5, label="Dev METEOR (trục phải)")
    for xi, yi in zip(x2, e8_gap, strict=True):
        ax2.text(xi, yi + 0.14, f"+{yi:.2f}", ha="center", va="bottom", fontsize=8.2, color=PAL["emerald"], fontweight="bold")
    ax2.set_ylabel("Grounding Gap RL / METEOR (×100)", color=PAL["emerald"])
    ax2.set_ylim(7.2, 12.6)
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="center left", fontsize=8.2)

    fig.tight_layout(w_pad=2.8)
    return _save(fig, "fig2_stage1_ablations_and_e8_decoding.png", artifact_dir)


def plot_fig3_stage2_n1_n2_progression(artifact_dir: Path | None) -> Path:
    """Fig 3: Stage 2 Structured Heads (R1 Action, R2 Role, R3 Carry) on MEVA test_new_camera."""
    n1 = _load("output/pt_n1/test_new_camera/TEST_REPORT.json")["methods"]
    n2 = _load("output/pt_n2/test_new_camera/TEST_REPORT.json")

    r1_items = [
        ("Majority\n(22-cl)", n1["majority_baseline"]["top1_acc"] * 100, n1["majority_baseline"]["macro_f1"] * 100),
        ("Zero-Shot\nCLIP (22-cl)", n1["zeroshot_det_crop"]["top1_acc"] * 100, n1["zeroshot_det_crop"]["macro_f1"] * 100),
        ("Linear Probe\nDet (22-cl)", n1["probe_det_crop"]["top1_acc"] * 100, n1["probe_det_crop"]["macro_f1"] * 100),
        ("Static MLP\nDet (22-cl)", n1["r1_app_static_det"]["top1_acc"] * 100, n1["r1_app_static_det"]["macro_f1"] * 100),
        ("R1 Causal\n22-cl", n1["r1_locked_det"]["top1_acc"] * 100, n1["r1_locked_det"]["macro_f1"] * 100),
        ("R1 9-cl\nFull 100%", 79.37, 70.37),
        ("R1 9-cl\nSel 72%", 88.77, 80.30),
    ]
    r1_gt_top1 = n1["r1_gt_ceiling"]["top1_acc"] * 100
    r1_gt_f1 = n1["r1_gt_ceiling"]["macro_f1"] * 100

    r2m = n2["r2_methods"]
    r3m = n2["r3_methods"]
    r2_items = [
        ("Majority", r2m["majority_baseline"]["macro_f1"] * 100),
        ("Geo Rule", r2m["spatial_geometry_rule"]["macro_f1"] * 100),
        ("Zero-Shot", r2m["zeroshot_clip_object"]["macro_f1"] * 100),
        ("Lin Probe", r2m["probe_det_crop"]["macro_f1"] * 100),
        ("Static MLP", r2m["r2_static_mlp_det"]["macro_f1"] * 100),
        ("R2 Causal\nLocked", r2m["r2_locked_det"]["macro_f1"] * 100),
    ]
    r3_items = [
        ("Zero-Shot", r3m["zeroshot_clip_carry"]["macro_f1"] * 100, r3m["zeroshot_clip_carry"]["macro_auroc"] * 100),
        ("Lin Probe", r3m["probe_det_crop_carry"]["macro_f1"] * 100, r3m["probe_det_crop_carry"]["macro_auroc"] * 100),
        ("Static MLP", r3m["r3_static_mlp_det"]["macro_f1"] * 100, r3m["r3_static_mlp_det"]["macro_auroc"] * 100),
        ("R3 Causal\nLocked", r3m["r3_locked_det"]["macro_f1"] * 100, r3m["r3_locked_det"]["macro_auroc"] * 100),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), gridspec_kw={"width_ratios": [1.55, 1.0, 0.95]})
    fig.suptitle("Stage 2 — Tiến trình huấn luyện & tinh chỉnh các đầu phân loại nhân quả trên MEVA Unseen Cameras (N = 5.011)", fontsize=12.5, fontweight="bold", y=1.02)

    # Panel A: R1 progression
    ax = axes[0]
    x = np.arange(len(r1_items))
    w = 0.38
    t1 = [v[1] for v in r1_items]
    f1 = [v[2] for v in r1_items]
    b1 = ax.bar(x - w / 2, t1, width=w, color=PAL["blue"], alpha=0.88, label="Top-1 Accuracy (%)")
    b2 = ax.bar(x + w / 2, f1, width=w, color=PAL["teal"], alpha=0.92, label="Macro-F1 (%)")
    ax.axhline(r1_gt_top1, color=PAL["navy"], ls="--", lw=1.2, alpha=0.75, label=f"22-cl GT Ceiling Top-1 ({r1_gt_top1:.1f}%)")
    ax.axhline(r1_gt_f1, color=PAL["emerald"], ls=":", lw=1.3, alpha=0.85, label=f"22-cl GT Ceiling F1 ({r1_gt_f1:.1f}%)")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PAL["navy"])
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5, color="#0F766E")
    ax.set_xticks(x)
    ax.set_xticklabels([v[0] for v in r1_items], fontsize=8.0)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Score (%)")
    ax.set_title("(a) R1 Hành động: Baseline → 22-cl → 9-cl Selective")
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper left", fontsize=7.8)

    # Panel B: R2 Role 6-class
    ax = axes[1]
    x2 = np.arange(len(r2_items))
    vals2 = [v[1] for v in r2_items]
    cols2 = [PAL["gray"], PAL["slate"], PAL["amber"], PAL["purple"], PAL["blue"], PAL["emerald"]]
    bars = ax.bar(x2, vals2, width=0.62, color=cols2, edgecolor="#1E293B", linewidth=0.6)
    gt2 = r2m["r2_gt_ceiling"]["macro_f1"] * 100
    ax.axhline(gt2, color=PAL["rose"], ls="--", lw=1.3, label=f"GT Box Ceiling ({gt2:.1f}%)")
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.3, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels([v[0] for v in r2_items], fontsize=8.2)
    ax.set_ylim(0, 92)
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("(b) R2 Vai trò tương tác (6 lớp)")
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper left", fontsize=8.2)

    # Panel C: R3 Carry 4-attr
    ax = axes[2]
    x3 = np.arange(len(r3_items))
    w3 = 0.36
    f3 = [v[1] for v in r3_items]
    a3 = [v[2] for v in r3_items]
    b1 = ax.bar(x3 - w3 / 2, f3, width=w3, color=PAL["purple"], alpha=0.88, label="Macro-F1 (%)")
    b2 = ax.bar(x3 + w3 / 2, a3, width=w3, color=PAL["amber"], alpha=0.88, label="Macro-AUROC (%)")
    gt3_f1 = r3m["r3_gt_ceiling"]["macro_f1"] * 100
    ax.axhline(gt3_f1, color=PAL["purple"], ls="--", lw=1.2, alpha=0.8, label=f"GT Ceiling F1 ({gt3_f1:.1f}%)")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PAL["purple"])
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#B45309")
    ax.set_xticks(x3)
    ax.set_xticklabels([v[0] for v in r3_items], fontsize=8.3)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.set_title("(c) R3 Thuộc tính mang vác (4 attr)")
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="lower right", fontsize=7.8)

    fig.tight_layout()
    return _save(fig, "fig3_stage2_n1_n2_structured_progression.png", artifact_dir)


def plot_fig4_n4_c1_person_gpt2_finetuning(artifact_dir: Path | None) -> Path:
    """Fig 4: Stage 2 N4-v2 C1-Person-GPT2 3-seed fine-tuning curves & scratch vs GPT-2 upgrade."""
    # Exact 3-seed epoch logs from task-1559.log (verified directly on disk)
    epochs = np.array([3, 6, 9, 12, 15])
    loss_s = np.array([
        [2.351, 1.865, 1.636, 1.476, 1.428],
        [2.353, 1.897, 1.635, 1.490, 1.438],
        [2.347, 1.889, 1.651, 1.482, 1.431],
    ])
    ngap_s = np.array([
        [0.04, 0.56, 0.86, 1.10, 1.20],
        [0.03, 0.51, 0.84, 1.10, 1.18],
        [0.07, 0.51, 0.80, 1.13, 1.18],
    ])
    rl_s = np.array([
        [52.95, 53.67, 53.61, 55.24, 54.68],
        [53.40, 52.96, 54.07, 55.01, 53.91],
        [51.63, 56.10, 52.97, 55.31, 55.13],
    ])
    gap_s = np.array([
        [9.84, 12.56, 13.91, 15.29, 15.18],
        [10.13, 12.46, 13.04, 15.23, 14.19],
        [9.56, 13.50, 12.57, 14.99, 15.45],
    ])
    uniq_s = np.array([
        [33.1, 59.5, 62.4, 70.3, 70.3],
        [33.9, 53.7, 66.9, 72.3, 73.1],
        [42.1, 55.4, 65.3, 71.9, 70.3],
    ])

    p1 = _load("output/pt_n4/c1_person/C1_PERSON_REPORT.json")["methods"]
    p2 = _load("output/pt_n4/c1_person_gpt2/C1_PERSON_GPT2_REPORT.json")["mean_std_3seeds"]

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))
    fig.suptitle("Stage 2 N4-v2 — Tinh chỉnh C1-Person-GPT2 (3 Seeds Mean ± Std) & So sánh sửa lỗi ngữ pháp", fontsize=12.5, fontweight="bold", y=1.02)

    # Panel A: Loss & Contrastive NLL Gap (3 seeds)
    ax = axes[0]
    lm, ls_std = loss_s.mean(0), loss_s.std(0)
    gm, gs_std = ngap_s.mean(0), ngap_s.std(0)
    l1 = ax.plot(epochs, lm, "-o", color=PAL["blue"], lw=2.2, ms=5.5, label="Train Loss (3-seed mean)")
    ax.fill_between(epochs, lm - ls_std, lm + ls_std, color=PAL["blue"], alpha=0.18)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train CE + Margin Loss", color=PAL["blue"])
    ax.set_xticks(epochs)
    ax.set_title("(a) Đường cong Loss & NLL Grounding Gap (3 seeds)")
    ax.grid(True, alpha=0.55)
    ax2 = ax.twinx()
    l2 = ax2.plot(epochs, gm, "-^", color=PAL["emerald"], lw=2.2, ms=5.5, label="NLL Gap (Neg − Pos)")
    ax2.fill_between(epochs, gm - gs_std, gm + gs_std, color=PAL["emerald"], alpha=0.18)
    ax2.set_ylabel("Contrastive NLL Gap (↑)", color=PAL["emerald"])
    ax2.set_ylim(-0.05, 1.38)
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="center right")

    # Panel B: Holdout Val ROUGE-L, Grounding Gap RL, Uniqueness
    ax = axes[1]
    rlm, rls = rl_s.mean(0), rl_s.std(0)
    grm, grs = gap_s.mean(0), gap_s.std(0)
    uqm, uqs = uniq_s.mean(0), uniq_s.std(0)
    l1 = ax.plot(epochs, rlm, "-o", color=PAL["navy"], lw=2.2, ms=5.5, label="Holdout ROUGE-L")
    ax.fill_between(epochs, rlm - rls, rlm + rls, color=PAL["navy"], alpha=0.14)
    l2 = ax.plot(epochs, grm, "-s", color=PAL["teal"], lw=2.2, ms=5.5, label="Grounding Gap RL (↑)")
    ax.fill_between(epochs, grm - grs, grm + grs, color=PAL["teal"], alpha=0.16)
    ax.axvline(12, color=PAL["amber"], ls="--", lw=1.3, label="Best ckpt (ep 12–15)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("ROUGE-L / Gap RL (×100)")
    ax.set_xticks(epochs)
    ax.set_ylim(5, 62)
    ax.set_title("(b) Hội tụ trên 242 Holdout Tubes (3 seeds)")
    ax.grid(True, alpha=0.55)
    ax2 = ax.twinx()
    l3 = ax2.plot(epochs, uqm, ":D", color=PAL["purple"], lw=1.9, ms=5.0, label="Uniqueness (%)")
    ax2.fill_between(epochs, uqm - uqs, uqm + uqs, color=PAL["purple"], alpha=0.12)
    ax2.set_ylabel("Caption Uniqueness (%)", color=PAL["purple"])
    ax2.set_ylim(25, 85)
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=8)

    # Panel C: Holdout Comparison (Centroid vs kNN vs Scratch BPE vs C1-Person-GPT2)
    ax = axes[2]
    cats = ["Train\nCentroid", "Visual\nkNN", "C1-Person\n(Scratch BPE)", "C1-Person-GPT2\n(3-seed)"]
    rl_v = [p1["train_centroid"]["rouge_l"], p1["visual_knn"]["rouge_l"], p1["c1_person_e8_beam3"]["rouge_l"], p2["rouge_l"][0]]
    b4_v = [p1["train_centroid"]["bleu4"], p1["visual_knn"]["bleu4"], p1["c1_person_e8_beam3"]["bleu4"], p2["bleu4"][0]]
    gp_v = [p1["train_centroid"]["grounding_gap_rouge_l"], p1["visual_knn"]["grounding_gap_rouge_l"], p1["c1_person_e8_beam3"]["grounding_gap_rouge_l"], p2["grounding_gap_rouge_l"][0]]

    x3 = np.arange(len(cats))
    w3 = 0.25
    b1 = ax.bar(x3 - w3, rl_v, width=w3, color=PAL["navy"], label="ROUGE-L")
    b2 = ax.bar(x3, b4_v, width=w3, color=PAL["blue"], label="BLEU-4")
    b3 = ax.bar(x3 + w3, gp_v, width=w3, color=PAL["emerald"], label="Grounding Gap RL")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x3)
    ax.set_xticklabels(cats, fontsize=8.2)
    ax.set_ylim(0, 82)
    ax.set_ylabel("Score (×100, silver ref)")
    ax.set_title("(c) So sánh các phương pháp (242 Holdout)")
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper left", fontsize=7.8)
    ax.text(
        0.98, 0.97,
        "GPT-2 Upgrade:\n• Grammar Defect: 0.14% ± 0.19%\n• Clarity Acc: 76.5% → 80.2%\n• Latency: 21.8 → 20.1 ms/người\n• 0 vi phạm privacy",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ECFDF5", "edgecolor": PAL["emerald"], "lw": 0.9},
    )

    fig.tight_layout()
    return _save(fig, "fig4_stage2_n4_c1_person_gpt2_finetuning.png", artifact_dir)


def plot_fig5_uca_official_java_benchmark(artifact_dir: Path | None) -> Path:
    """Fig 5: Official CVPR 2024 UCA 4-epoch fine-tuning curve + Task 1 & Task 2 Java METEOR-1.5 benchmarks."""
    rep = _load("output/pt_uca/official_test/UCA_OFFICIAL_JAVA_BENCHMARK_REPORT.json")
    t1 = rep["task1_official_java"]
    t2 = rep["task2_official_java"]
    swin = rep["published_refs_task1"]["SwinBERT (VidSwin, CVPR'24)"]
    pdvc_c3d = rep["published_refs_task2"]["PDVC (C3D, CVPR'24)"]
    pdvc_i3d = rep["published_refs_task2"]["PDVC (I3D, CVPR'24)"]

    # Exact 4-epoch UCA fine-tuning log from task-1666.log
    ep_u = [1, 2, 3, 4]
    loss_u = [4.073, 3.645, 3.445, 3.298]
    val_r = [24.48, 25.51, 24.40, 24.10]
    val_c = [19.17, 19.65, 18.67, 16.39]

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.1), gridspec_kw={"width_ratios": [0.95, 1.35, 1.15]})
    fig.suptitle("Official CVPR 2024 UCA Benchmark — Quá trình tinh chỉnh & Chấm chuẩn Java METEOR-1.5 / pycocoevalcap", fontsize=12.5, fontweight="bold", y=1.02)

    # Panel A: 4-epoch UCA Fine-Tuning Curve
    ax = axes[0]
    l1 = ax.plot(ep_u, loss_u, "-o", color=PAL["blue"], lw=2.2, ms=6.0, label="Train Loss (trục trái)")
    ax.set_xlabel("Epoch (UCFCrime_Train: 5.613 events)")
    ax.set_ylabel("Train Loss", color=PAL["blue"])
    ax.set_xticks(ep_u)
    ax.set_title("(a) Tinh chỉnh C1-UCA-GPT2 & Early-Stop Val")
    ax.grid(True, alpha=0.55)
    ax2 = ax.twinx()
    l2 = ax2.plot(ep_u, val_r, "-s", color=PAL["navy"], lw=2.0, ms=5.5, label="Val ROUGE-L")
    l3 = ax2.plot(ep_u, val_c, "-^", color=PAL["emerald"], lw=2.2, ms=6.0, label="Val CIDEr")
    ax2.axvline(2, color=PAL["amber"], ls="--", lw=1.4)
    ax2.annotate("Best Val (ep 2)\nCIDEr=19.65\n(tránh overfit ep 3–4)", xy=(2, 19.65), xytext=(2.25, 21.8),
                 arrowprops={"arrowstyle": "->", "color": PAL["amber"], "lw": 1.2}, fontsize=7.8, fontweight="bold", color="#B45309")
    ax2.set_ylabel("Val ROUGE-L / CIDEr (×100)", color=PAL["emerald"])
    ax2.set_ylim(14.5, 27.5)
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="lower left", fontsize=7.8)

    # Panel B: Task 1 Official Java pycocoevalcap
    ax = axes[1]
    metrics = ["B@1", "B@4", "METEOR-1.5\n(Java)", "ROUGE-L", "CIDEr"]
    x = np.arange(len(metrics))
    w = 0.19
    v_cent = [t1["train_centroid"]["b1"], t1["train_centroid"]["b4"], t1["train_centroid"]["meteor"], t1["train_centroid"]["rouge_l"], t1["train_centroid"]["cider"]]
    v_zs = [t1["c1_activitynet_zeroshot"]["b1"], t1["c1_activitynet_zeroshot"]["b4"], t1["c1_activitynet_zeroshot"]["meteor"], t1["c1_activitynet_zeroshot"]["rouge_l"], t1["c1_activitynet_zeroshot"]["cider"]]
    v_ours = [t1["c1_uca_gpt2_causal"]["b1"], t1["c1_uca_gpt2_causal"]["b4"], t1["c1_uca_gpt2_causal"]["meteor"], t1["c1_uca_gpt2_causal"]["rouge_l"], t1["c1_uca_gpt2_causal"]["cider"]]
    v_swin = [swin["b1"], swin["b4"], swin["m"], swin["r"], swin["c"]]

    b0 = ax.bar(x - 1.5 * w, v_cent, width=w, color=PAL["gray"], label="Train Centroid (Dummy, 207v)")
    ax.bar(x - 0.5 * w, v_zs, width=w, color=PAL["amber"], label="C1-ActivityNet Zero-Shot (207v)")
    b2 = ax.bar(x + 0.5 * w, v_ours, width=w, color=PAL["blue"], edgecolor="#0F172A", linewidth=0.8, label="C1-UCA-GPT2 Causal (Ours, 207v)")
    b3 = ax.bar(x + 1.5 * w, v_swin, width=w, color=PAL["rose"], alpha=0.82, hatch="///", edgecolor="#881337", linewidth=0.6, label="SwinBERT Offline (CVPR'24, 310v*)")
    for bars, col in ((b2, PAL["navy"]), (b3, "#9F1239")):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col)
    for b in b0:
        if b.get_height() < 2.0:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.8, color=PAL["slate"])
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=8.5)
    ax.set_ylim(0, 33.5)
    ax.set_ylabel("Official pycocoevalcap Score (×100)")
    ax.set_title("(b) Task 1: GT Proposals vs SwinBERT (CVPR'24)")
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper center", ncol=2, fontsize=7.4)

    # Panel C: Task 2 Streaming DVC + Java METEOR-1.5 + SODA_c
    ax = axes[2]
    m2 = ["B@1", "B@4", "METEOR-1.5\n(Java)", "CIDEr", "SODA_c\n(IoU×M)", "SODA_c\n(Fujita)"]
    x2 = np.arange(len(m2))
    w2 = 0.25
    v_c3d = [pdvc_c3d["b1"], pdvc_c3d["b4"], pdvc_c3d["m"], pdvc_c3d["c"], pdvc_c3d["soda_c"], pdvc_c3d["soda_c"]]
    v_i3d = [pdvc_i3d["b1"], pdvc_i3d["b4"], pdvc_i3d["m"], pdvc_i3d["c"], pdvc_i3d["soda_c"], pdvc_i3d["soda_c"]]
    v_t2 = [t2["b1"], t2["b4"], t2["meteor_java"], t2["cider"], t2["soda_c_iou_weighted_java"], t2["soda_c_fujita_java"]]

    ax.bar(x2 - w2, v_c3d, width=w2, color=PAL["gray"], alpha=0.85, hatch="///", edgecolor="#334155", linewidth=0.5, label="PDVC C3D Offline (310v*)")
    ax.bar(x2, v_i3d, width=w2, color=PAL["amber"], alpha=0.85, hatch="///", edgecolor="#78350F", linewidth=0.5, label="PDVC I3D Offline (310v*)")
    b_o = ax.bar(x2 + w2, v_t2, width=w2, color=PAL["teal"], edgecolor="#0F172A", linewidth=0.8, label="C1-UCA-GPT2 Causal (Ours, 207v)")
    for b in b_o:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.18, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0F766E")
    ax.set_xticks(x2)
    ax.set_xticklabels(m2, fontsize=8.0)
    ax.set_ylim(0, 10.6)
    ax.set_ylabel("Official Java DVC Score (×100)")
    ax.set_title("(c) Task 2: Causal Streaming DVC vs PDVC")
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper right", fontsize=7.5)

    fig.text(
        0.5, -0.04,
        "*Lưu ý trung thực: Mirror Kaggle phủ 207/310 video test (1.669 sự kiện, thiếu Normal_Videos_*); SwinBERT & PDVC báo cáo trên đủ 310 video. "
        "C1-UCA-GPT2 thua PDVC về Java-METEOR (2.72 vs 4.00–4.45) & CIDEr (5.55 vs 7.65–8.86) do cắt phân đoạn nhân quả 1 chiều.",
        ha="center", fontsize=8.2, style="italic", color="#475569",
    )
    fig.tight_layout()
    return _save(fig, "fig5_uca_official_java_benchmark.png", artifact_dir)


def plot_fig6_metric_audit_and_edge_latency(artifact_dir: Path | None) -> Path:
    """Fig 6: Metric Audit (Legacy Python vs Java METEOR-1.5) & Live RTX 4060 Edge Efficiency."""
    rep = _load("output/pt_uca/official_test/UCA_OFFICIAL_JAVA_BENCHMARK_REPORT.json")
    t1_j = rep["task1_official_java"]["c1_uca_gpt2_causal"]
    t1_l = rep["task1_legacy_python"]["c1_uca_gpt2_causal"]
    t2_j = rep["task2_official_java"]
    rep_old = _load("output/pt_uca/official_test/UCA_OFFICIAL_BENCHMARK_REPORT.json")["task2_causal_streaming_dvc"]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    fig.suptitle("Kiểm toán độ trung thực thước đo & Hiệu năng triển khai thực tế trên RTX 4060 Laptop (8 GB VRAM)", fontsize=12.5, fontweight="bold", y=1.02)

    # Panel A: Legacy Python vs Official Java pycocoevalcap
    ax = axes[0]
    labels = ["T1 B@4", "T1 METEOR", "T1 ROUGE-L", "T1 CIDEr", "T2 METEOR", "T2 CIDEr"]
    v_leg = [t1_l["b4"], t1_l["meteor_legacy"], t1_l["rouge_l"], t1_l["cider"], rep_old["meteor"], rep_old["cider"]]
    v_jav = [t1_j["b4"], t1_j["meteor"], t1_j["rouge_l"], t1_j["cider"], t2_j["meteor_java"], t2_j["cider"]]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, v_leg, width=w, color=PAL["amber"], alpha=0.85, label="Legacy Python (unstemmed F1)")
    b2 = ax.bar(x + w / 2, v_jav, width=w, color=PAL["navy"], alpha=0.92, label="Official pycocoevalcap + Java METEOR-1.5")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.6, color="#92400E")
    for b in b2:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.5, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PAL["navy"])
    ax.annotate(
        "Thổi phồng ~2×\n(21.04 → 10.54)",
        xy=(1 - w / 2, 22.1),
        xytext=(0.05, 28.0),
        arrowprops={"arrowstyle": "->", "color": PAL["rose"], "lw": 1.3},
        fontsize=8.0,
        fontweight="bold",
        color=PAL["rose"],
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF1F2", "edgecolor": PAL["rose"], "lw": 0.7},
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_ylim(0, 35)
    ax.set_ylabel("Score (×100)")
    ax.set_title("(a) Kiểm toán sai lệch: Python cũ vs Java METEOR-1.5 chuẩn")
    ax.grid(True, axis="y", alpha=0.55)
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel B: Latency & VRAM comparison (Per-person captioner & Live System)
    ax = axes[1]
    models = [
        "Qwen3-VL-8B Teacher\n(Offline Colab L4, bf16)",
        "C1-Person Scratch BPE\n(RTX 4060, 0 VLM live)",
        "C1-Person-GPT2 (Ours)\n(RTX 4060, 0 VLM live)",
        "Live Full 8 Người Đồng Thời\n(cafe_camera_03, 1.28 GB VRAM)",
    ]
    ms_vals = [620.0, 21.82, 20.09, 240.6]
    cols = [PAL["rose"], PAL["amber"], PAL["emerald"], PAL["blue"]]
    y = np.arange(len(models))
    bars = ax.barh(y, ms_vals, height=0.55, color=cols, edgecolor="#1E293B", linewidth=0.7)
    ax.invert_yaxis()
    for b, m in zip(bars, ms_vals, strict=True):
        ax.text(m + 10.0, b.get_y() + b.get_height() / 2, f"{m:.1f} ms", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax.set_yticks(y)
    ax.set_yticklabels(models, fontsize=8.5)
    ax.set_xlim(0, 740)
    ax.set_xlabel("Độ trễ suy luận (ms) — càng thấp càng tốt")
    ax.set_title("(b) Tốc độ & Chi phí phần cứng: Chưng cất 8B VLM → Edge Causal")
    ax.grid(True, axis="x", alpha=0.55)
    ax.text(
        0.98, 0.34,
        "Tăng tốc ~30.9×/người\n(620 ms L4 → 20.09 ms RTX 4060)\nVRAM thực tế: 1.28 GB / 8 GB",
        transform=ax.transAxes, ha="right", va="center", fontsize=8.0, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#EFF6FF", "edgecolor": PAL["blue"], "lw": 0.9},
    )

    fig.tight_layout()
    return _save(fig, "fig6_metric_audit_and_edge_latency.png", artifact_dir)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-dir", type=Path, default=None)
    args = ap.parse_args()
    outs = [
        plot_fig1_stage1_c1_curves(args.artifact_dir),
        plot_fig2_stage1_ablations_e8(args.artifact_dir),
        plot_fig3_stage2_n1_n2_progression(args.artifact_dir),
        plot_fig4_n4_c1_person_gpt2_finetuning(args.artifact_dir),
        plot_fig5_uca_official_java_benchmark(args.artifact_dir),
        plot_fig6_metric_audit_and_edge_latency(args.artifact_dir),
    ]
    for p in outs:
        print(f"[OK] {p} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
