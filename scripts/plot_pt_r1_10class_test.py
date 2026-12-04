"""Render R1 Fine-to-Coarse 9 or 10 Non-Overlapping Macro-Action Confusion Matrices on MEVA `test_new_camera`.

Zero retraining, zero test tuning:
  - Uses the ALREADY-LOCKED 22-class `r1a_dual_oof_blend_det` checkpoint (`max_causality_diff = 0.0`).
  - Applies the dev-winning Fine-to-Coarse probability sum (`posthoc_grouped_baseline`).
  - 9-class taxonomy merges rare `reads_document + interacts_with_laptop` (n=2 on outdoor test cams)
    with `talks/texts_on_phone` into `use_device_or_read` so every row has `n >= 22` with zero empty columns.
  - Selects the selective abstention threshold `tau` STRICTLY on internal OOF inside the 14 train cameras.

  python -m scripts.plot_pt_r1_10class_test --n-classes 9
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from online_lvc_pt.r1_model import apply_temperature, select_abstention_threshold_oof
from scripts.eval_pt_r1_test import load_test_new_camera, predict_r1_ckpt_logits
from scripts.plot_pt_confusion_matrices import _confusion_matrix, _macro_f1_from_cm
from scripts.run_pt_r1_diagonal_fixes_dev import (
    MEVA_22_TO_MACRO_11,
    balanced_accuracy,
    plot_cm_generic,
    predict_saved_ckpt_oof_and_val,
)
from scripts.train_pt_r1_part_a import load_causal_r1_sequences

MACRO_10_CLASSES: tuple[str, ...] = (
    "building_entry_exit",
    "vehicle_interaction",
    "talk_to_person",
    "use_phone",
    "sit_down",
    "stand_up",
    "pick_put_object",
    "carry_transfer_object",
    "desk_work",
    "ride_bicycle",
)

MACRO_9_CLASSES: tuple[str, ...] = (
    "building_entry_exit",
    "vehicle_interaction",
    "talk_to_person",
    "use_device_or_read",
    "sit_down",
    "stand_up",
    "pick_put_object",
    "carry_transfer_object",
    "ride_bicycle",
)


def map_22_to_macro_index(classes_22: list[str], macro_classes: tuple[str, ...]) -> np.ndarray:
    m_idx = {c: i for i, c in enumerate(macro_classes)}
    use_9 = "use_device_or_read" in m_idx
    out = []
    for c in classes_22:
        g11 = MEVA_22_TO_MACRO_11[c]
        if g11 in ("vehicle_door_entry_exit", "vehicle_load_unload"):
            g = "vehicle_interaction"
        elif use_9 and g11 in ("use_phone", "desk_work"):
            g = "use_device_or_read"
        else:
            g = g11
        out.append(m_idx[g])
    return np.array(out, dtype=np.int64)


def sum_probs_22_to_macro(probs_22: np.ndarray, map_idx: np.ndarray, n_macro: int) -> np.ndarray:
    pm = np.zeros((probs_22.shape[0], n_macro), dtype=np.float32)
    for c22 in range(probs_22.shape[1]):
        pm[:, int(map_idx[c22])] += probs_22[:, c22]
    return pm


def plot_macro_selective(
    y_true: np.ndarray,
    probs_m: np.ndarray,
    macro_classes: tuple[str, ...],
    tau: float,
    out_path: Path,
) -> dict[str, Any]:
    n_cls = len(macro_classes)
    conf = probs_m.max(axis=1)
    raw_pred = probs_m.argmax(axis=1)
    emitted = conf >= tau
    pred_ext = np.where(emitted, raw_pred, n_cls)

    cm_ext = np.zeros((n_cls, n_cls + 1), dtype=np.int64)
    for t, p in zip(y_true.tolist(), pred_ext.tolist(), strict=True):
        cm_ext[int(t), int(p)] += 1
    cm_emit = cm_ext[:, :n_cls]
    emit_row = cm_emit.sum(axis=1, keepdims=True)
    tot_row = cm_ext.sum(axis=1, keepdims=True)

    pct = np.zeros((n_cls, n_cls + 1), dtype=np.float64)
    pct[:, :n_cls] = np.divide(cm_emit.astype(np.float64) * 100.0, np.maximum(emit_row, 1))
    pct[:, n_cls] = np.divide(cm_ext[:, n_cls].astype(np.float64) * 100.0, np.maximum(tot_row[:, 0], 1))

    n_emit = int(emitted.sum())
    cov = 100.0 * n_emit / max(1, len(y_true))
    sel_acc = 100.0 * float((y_true[emitted] == raw_pred[emitted]).mean()) if n_emit > 0 else 0.0
    sel_mf1 = 100.0 * _macro_f1_from_cm(cm_emit)
    sel_diag = 100.0 * balanced_accuracy(y_true[emitted], raw_pred[emitted], n_cls) if n_emit > 0 else 0.0

    fig, ax = plt.subplots(figsize=(11.2, 8.6), dpi=300)
    main_img = np.ma.masked_all((n_cls, n_cls + 1))
    main_img[:, :n_cls] = pct[:, :n_cls]
    unk_img = np.ma.masked_all((n_cls, n_cls + 1))
    unk_img[:, n_cls] = pct[:, n_cls]

    im = ax.imshow(main_img, interpolation="nearest", cmap="YlGnBu", vmin=0.0, vmax=100.0)
    ax.imshow(unk_img, interpolation="nearest", cmap="Oranges", vmin=0.0, vmax=100.0, alpha=0.85)

    y_labels = [
        f"{c.replace('_', ' ')} (emit {int(cm_emit[i].sum())}/{int(cm_ext[i].sum())})"
        for i, c in enumerate(macro_classes)
    ]
    x_labels = [*(c.replace("_", " ") for c in macro_classes), "[ABSTAIN: unknown]"]
    ax.set_xticks(np.arange(n_cls + 1))
    ax.set_yticks(np.arange(n_cls))
    ax.set_xticklabels(x_labels, rotation=36, ha="right", fontsize=9.4)
    ax.set_yticklabels(y_labels, fontsize=9.2)

    for i in range(n_cls):
        for j in range(n_cls + 1):
            cnt = int(cm_ext[i, j])
            if cnt == 0:
                continue
            val = pct[i, j]
            if j == n_cls:
                txt = f"{val:.0f}%\n({cnt})"
                col = "white" if val >= 55.0 else "#7c2d12"
                wt = "bold"
            else:
                txt = f"{val:.0f}%\n({cnt})" if (i == j or val >= 4.0) else f"{cnt}"
                col = "white" if val >= 52.0 else "#111827"
                wt = "bold" if i == j else "normal"
            ax.text(j, i, txt, ha="center", va="center", color=col, fontsize=8.6, fontweight=wt)

    ax.axvline(n_cls - 0.5, color="#ea580c", linewidth=2.2, linestyle="--")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Emitted-Only Row Recall (%)", fontsize=10)
    ax.set_xlabel("Predicted Action Class (Orange Column = Abstained 'unknown' % of Row)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Ground-Truth Class (Emitted / Total)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_title(
        f"R1 Fine-to-Coarse {n_cls} Actions + OOF Abstention (τ={tau:.3f}) — MEVA test_new_camera (N={len(y_true):,})\n"
        f"Coverage = {cov:.1f}% ({n_emit:,}/{len(y_true):,}) | Selective Top-1 = {sel_acc:.2f}% | Emitted Macro-F1 = {sel_mf1:.2f}% | Mean Diag = {sel_diag:.2f}%",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(np.arange(-0.5, n_cls + 1, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_cls, 1), minor=True)
    ax.grid(which="minor", color="#e5e7eb", linestyle="-", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {
        "tau_oof": round(tau, 3),
        "coverage_pct": round(cov, 2),
        "n_emitted": n_emit,
        "selective_top1_acc": round(sel_acc, 2),
        "emitted_macro_f1": round(sel_mf1, 2),
        "emitted_mean_diag": round(sel_diag, 2),
        "path": str(out_path),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-classes", type=int, default=9, choices=(9, 10))
    args = ap.parse_args(argv)
    macro_classes = MACRO_9_CLASSES if args.n_classes == 9 else MACRO_10_CLASSES
    n_cls = len(macro_classes)

    part_a = json.loads(Path("output/pt_n1_part_a/N1_PART_A_REPORT.json").read_text(encoding="utf-8"))
    b = part_a["variants"]["r1a_dual_oof_blend_det"]
    t_app, t_tr, w, temp = float(b["app_temp_oof"]), float(b["traj_temp_oof"]), float(b["blend_weight_oof"]), float(b["temperature_oof"])

    dev = load_causal_r1_sequences(Path("D:/datasets/meva_n0_clip_dfine"), splits=("train", "validation"))
    tr = dev["train"]
    map_idx = map_22_to_macro_index(dev["classes"], macro_classes)
    app_oof, _ = predict_saved_ckpt_oof_and_val(Path("output/pt_n1_part_a/r1a_app_temporal_causal.pt"), tr, dev["validation"], "cpu")
    tr_oof, _ = predict_saved_ckpt_oof_and_val(Path("output/pt_n1_part_a/r1a_traj_only_ema.pt"), tr, dev["validation"], "cpu")
    oof_l = (app_oof / t_app) + w * tr["det_valid"].mean(axis=1)[:, None] * (tr_oof / t_tr)
    oof_pm = sum_probs_22_to_macro(apply_temperature(oof_l, temp), map_idx, n_cls)
    y_trm = map_idx[tr["y"]]
    oof_sel = select_abstention_threshold_oof(oof_pm, y_trm, target_selective_acc=0.80, min_coverage=0.50)
    tau_m = float(oof_sel["threshold"])

    test = load_test_new_camera(Path("D:/datasets/meva_test_new_camera_clip_dfine"))
    app_te, _ = predict_r1_ckpt_logits(Path("output/pt_n1_part_a/r1a_app_temporal_causal.pt"), test, device="cpu")
    tr_te, _ = predict_r1_ckpt_logits(Path("output/pt_n1_part_a/r1a_traj_only_ema.pt"), test, device="cpu")
    te_l = (app_te / t_app) + w * test["det_valid"].mean(axis=1)[:, None] * (tr_te / t_tr)
    te_pm = sum_probs_22_to_macro(apply_temperature(te_l, temp), map_idx, n_cls)
    y_tem = map_idx[test["y"]]
    yp_full = te_pm.argmax(axis=1)

    full_acc = 100.0 * float((y_tem == yp_full).mean())
    full_mf1 = 100.0 * _macro_f1_from_cm(_confusion_matrix(y_tem, yp_full, n_cls))
    full_diag = 100.0 * balanced_accuracy(y_tem, yp_full, n_cls)

    out_dir = Path("output/pt_figures")
    full_path = out_dir / f"cm_r1_{n_cls}class_full_test.png"
    plot_cm_generic(
        y_tem, yp_full, [c.replace("_", " ") for c in macro_classes],
        f"R1 Fine-to-Coarse {n_cls} Non-Overlapping Actions — MEVA test_new_camera (5 Unseen Cams, N={len(y_tem):,})\n"
        f"Locked r1a_dual_oof_blend_det (100% Coverage) | Top-1 = {full_acc:.2f}% | Macro-F1 = {full_mf1:.2f}% | Mean Diag = {full_diag:.2f}%",
        full_path, cmap="YlGnBu", figsize=(10.2, 8.6),
    )
    sel_info = plot_macro_selective(y_tem, te_pm, macro_classes, tau_m, out_dir / f"cm_r1_{n_cls}class_selective_test.png")

    summary = {
        "n_classes": n_cls,
        "oof_threshold_selection": oof_sel,
        "full_test": {
            "n": len(y_tem),
            "top1_acc": round(full_acc, 2),
            "macro_f1": round(full_mf1, 2),
            "mean_diag_recall": round(full_diag, 2),
            "path": str(full_path),
        },
        "selective_test": sel_info,
    }
    print(json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
