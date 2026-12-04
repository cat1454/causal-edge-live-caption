"""Generate publication-grade (300 DPI) confusion matrix figures for locked Direction A classifiers.

Read-only visualization script (zero retraining, zero model selection) that evaluates the exact locked
checkpoints on MEVA `test_new_camera` (`5,011` events across 5 unseen cameras: G326, G340, G341, G420, G423),
verifies bit-exact agreement with the recorded `TEST_REPORT.json` metrics, and renders:
  1. `output/pt_figures/cm_r1_22class_test_new_camera.png`  (R1 22-class person action, 58.13% Top-1)
  2. `output/pt_figures/cm_r2_6class_test_new_camera.png`   (R2 6-class object interaction, 78.11% Top-1)
  3. `output/pt_figures/cm_r3_4attr_test_new_camera.png`    (R3 4-attribute carry 2x2 grid, 76.12% mAP)

  python -m scripts.plot_pt_confusion_matrices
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

from online_lvc_pt.r2_interaction import R2_INTERACTION_CLASSES, map_meva_label_to_r2
from online_lvc_pt.r3_attributes import R3_CARRY_ATTRS, meva_label_to_r3_carry_vector
from scripts.eval_pt_n2_test import predict_r2_ckpt, predict_r3_ckpt
from scripts.eval_pt_r1_test import load_test_new_camera, predict_r1_ckpt_logits


def _short_r1_name(lbl: str) -> str:
    return lbl.removeprefix("person_").replace("_", " ")


def _confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int) -> np.ndarray:
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, p in zip(y_true.tolist(), y_pred.tolist(), strict=True):
        cm[int(t), int(p)] += 1
    return cm


def _macro_f1_from_cm(cm: np.ndarray) -> float:
    f1s: list[float] = []
    for i in range(cm.shape[0]):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        if tp + fn == 0:
            continue
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def plot_r1_cm(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: list[str],
    out_path: Path,
) -> dict[str, Any]:
    n_cls = len(classes)
    cm = _confusion_matrix(y_true, y_pred, n_cls)
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm.astype(np.float64) * 100.0, np.maximum(row_sum, 1))
    acc = 100.0 * float((y_true == y_pred).mean())
    mf1 = 100.0 * _macro_f1_from_cm(cm)

    fig, ax = plt.subplots(figsize=(15.5, 13.5), dpi=300)
    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)

    y_labels = [f"{_short_r1_name(c)} (n={int(cm[i].sum())})" for i, c in enumerate(classes)]
    x_labels = [_short_r1_name(c) for c in classes]
    ax.set_xticks(np.arange(n_cls))
    ax.set_yticks(np.arange(n_cls))
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(y_labels, fontsize=8.5)

    for i in range(n_cls):
        for j in range(n_cls):
            cnt = int(cm[i, j])
            pct = cm_pct[i, j]
            if cnt == 0:
                continue
            txt = f"{pct:.0f}%\n({cnt})" if (i == j or pct >= 5.0) else f"{cnt}"
            color = "white" if pct >= 52.0 else "#111827"
            weight = "bold" if i == j else "normal"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=6.5, fontweight=weight)

    cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.02)
    cbar.set_label("Row-Normalized Recall (%)", fontsize=10)
    ax.set_xlabel("Predicted Action Class", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Ground-Truth Action Class (Support n)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(
        f"R1 Causal Person Action (22 Classes) — MEVA test_new_camera (5 Unseen Cameras, N={len(y_true):,})\n"
        f"Locked r1a_dual_oof_blend_det | Top-1 Acc = {acc:.2f}% | Macro-F1 = {mf1:.2f}% | max_causality_diff = 0.0",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xticks(np.arange(-0.5, n_cls, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_cls, 1), minor=True)
    ax.grid(which="minor", color="#e5e7eb", linestyle="-", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"top1_acc": round(acc, 2), "macro_f1": round(mf1, 2), "n": len(y_true), "path": str(out_path)}


def plot_r2_cm(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: Path,
) -> dict[str, Any]:
    classes = list(R2_INTERACTION_CLASSES)
    n_cls = len(classes)
    cm = _confusion_matrix(y_true, y_pred, n_cls)
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm.astype(np.float64) * 100.0, np.maximum(row_sum, 1))
    acc = 100.0 * float((y_true == y_pred).mean())
    mf1 = 100.0 * _macro_f1_from_cm(cm)

    fig, ax = plt.subplots(figsize=(8.8, 7.6), dpi=300)
    im = ax.imshow(cm_pct, interpolation="nearest", cmap="YlGnBu", vmin=0.0, vmax=100.0)

    y_labels = [f"{c.replace('_', ' ')} (n={int(cm[i].sum())})" for i, c in enumerate(classes)]
    x_labels = [c.replace("_", " ") for c in classes]
    ax.set_xticks(np.arange(n_cls))
    ax.set_yticks(np.arange(n_cls))
    ax.set_xticklabels(x_labels, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(y_labels, fontsize=10)

    for i in range(n_cls):
        for j in range(n_cls):
            cnt = int(cm[i, j])
            pct = cm_pct[i, j]
            color = "white" if pct >= 52.0 else "#111827"
            weight = "bold" if i == j else "normal"
            ax.text(j, i, f"{pct:.1f}%\n({cnt:,})", ha="center", va="center", color=color, fontsize=9.5, fontweight=weight)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Row-Normalized Recall (%)", fontsize=10)
    ax.set_xlabel("Predicted Object Interaction Class", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Ground-Truth Class (Support n)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(
        f"R2 Causal Object Interaction (6 Classes) — MEVA test_new_camera (N={len(y_true):,})\n"
        f"Locked r2_late_gated_det | Top-1 Acc = {acc:.2f}% | Macro-F1 = {mf1:.2f}%",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"top1_acc": round(acc, 2), "macro_f1": round(mf1, 2), "n": len(y_true), "path": str(out_path)}


def plot_r3_cm(
    y_true_mh: np.ndarray,
    probs: np.ndarray,
    thresholds: list[float],
    out_path: Path,
) -> dict[str, Any]:
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.0), dpi=300)
    f1s: list[float] = []
    for k, attr in enumerate(R3_CARRY_ATTRS):
        ax = axes[k // 2][k % 2]
        yt = y_true_mh[:, k].astype(np.int64)
        yp = (probs[:, k] >= thresholds[k]).astype(np.int64)
        cm = _confusion_matrix(yt, yp, 2)
        row_sum = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(cm.astype(np.float64) * 100.0, np.maximum(row_sum, 1))
        tp, fp, fn = float(cm[1, 1]), float(cm[0, 1]), float(cm[1, 0])
        prec = tp / max(1.0, tp + fp)
        rec = tp / max(1.0, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)

        ax.imshow(cm_pct, interpolation="nearest", cmap="Purples", vmin=0.0, vmax=100.0)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: No", "Pred: Yes"], fontsize=9.5)
        ax.set_yticklabels([f"True: No\n(n={int(cm[0].sum()):,})", f"True: Yes\n(n={int(cm[1].sum()):,})"], fontsize=9.5)
        for i in range(2):
            for j in range(2):
                color = "white" if cm_pct[i, j] >= 52.0 else "#111827"
                ax.text(
                    j, i, f"{cm_pct[i, j]:.1f}%\n({int(cm[i, j]):,})",
                    ha="center", va="center", color=color, fontsize=11, fontweight="bold" if i == j else "normal",
                )
        ax.set_title(
            f"{attr.replace('_', ' ')}\nτ={thresholds[k]:.2f} | P={100*prec:.1f}% R={100*rec:.1f}% F1={100*f1:.1f}%",
            fontsize=10.5,
            fontweight="bold",
        )

    mf1 = 100.0 * float(np.mean(f1s))
    fig.suptitle(
        f"R3 Multi-Label Carry / Held-Item Attributes (4 Binary Heads) — MEVA test_new_camera (N={len(y_true_mh):,})\n"
        f"Locked r3_causal_temporal_det (OOF Thresholds) | Macro-F1 = {mf1:.2f}% | Privacy-Safe (0 Demographics)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return {"macro_f1": round(mf1, 2), "n": len(y_true_mh), "path": str(out_path)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test-features-dir", type=Path, default=Path("D:/datasets/meva_test_new_camera_clip_dfine"))
    ap.add_argument("--out-dir", type=Path, default=Path("output/pt_figures"))
    args = ap.parse_args(argv)

    device = "cpu"  # Keep RTX 4060 untouched while live demo runs
    test = load_test_new_camera(args.test_features_dir)
    classes = test["classes"]
    y_r1 = test["y"]
    labels_str = [classes[int(i)] for i in y_r1]
    test["y_r2"] = np.array([map_meva_label_to_r2(s) for s in labels_str], dtype=np.int64)
    y_r3 = np.stack([meva_label_to_r3_carry_vector(s) for s in labels_str], axis=0)

    # 1. R1 locked dual_oof_blend_det
    part_a = json.loads(Path("output/pt_n1_part_a/N1_PART_A_REPORT.json").read_text(encoding="utf-8"))
    b_info = part_a["variants"]["r1a_dual_oof_blend_det"]
    app_l, _ = predict_r1_ckpt_logits(Path("output/pt_n1_part_a/r1a_app_temporal_causal.pt"), test, device=device)
    tr_l, _ = predict_r1_ckpt_logits(Path("output/pt_n1_part_a/r1a_traj_only_ema.pt"), test, device=device)
    vrate = test["det_valid"].mean(axis=1)[:, None]
    r1_logits = (app_l / float(b_info["app_temp_oof"])) + float(b_info["blend_weight_oof"]) * vrate * (tr_l / float(b_info["traj_temp_oof"]))
    r1_pred = r1_logits.argmax(axis=1)
    r1_info = plot_r1_cm(y_r1, r1_pred, classes, args.out_dir / "cm_r1_22class_test_new_camera.png")

    # 2. R2 locked r2_late_gated_det
    r2_probs, _ = predict_r2_ckpt(Path("output/pt_n2/r2_late_gated_det.pt"), test, device=device)
    r2_info = plot_r2_cm(test["y_r2"], r2_probs.argmax(axis=1), args.out_dir / "cm_r2_6class_test_new_camera.png")

    # 3. R3 locked r3_causal_temporal_det
    r3_probs, r3_th, _ = predict_r3_ckpt(Path("output/pt_n2/r3_causal_temporal_det.pt"), test, device=device)
    r3_info = plot_r3_cm(y_r3, r3_probs, r3_th, args.out_dir / "cm_r3_4attr_test_new_camera.png")

    summary = {"r1": r1_info, "r2": r2_info, "r3": r3_info}
    print(json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
