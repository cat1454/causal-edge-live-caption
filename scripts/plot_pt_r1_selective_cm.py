"""Step 1 (Cách 4): Plot locked R1 selective confusion matrices with `unknown` abstention column.

Read-only visualization of our ALREADY-LOCKED `r1a_dual_oof_blend_det` on MEVA `test_new_camera`
(`5,011` events / 5 unseen cameras) at the two OOF-selected abstention thresholds recorded in
`output/pt_n1/test_new_camera/TEST_REPORT.json`:
  - `tau = 0.460` (OOF target 60% -> test coverage 48.5%, selective Top-1 = 81.90%)
  - `tau = 0.590` (OOF target 70% -> test coverage 34.3%, selective Top-1 = 88.84%)

Renders:
  - `output/pt_figures/cm_r1_selective_tau046_test.png` (22x23 incl. `[unknown]` column + emitted-only diagonal recall)
  - `output/pt_figures/cm_r1_selective_tau059_test.png`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from online_lvc_pt.r1_model import apply_temperature
from scripts.eval_pt_r1_test import load_test_new_camera, predict_r1_ckpt_logits
from scripts.plot_pt_confusion_matrices import _macro_f1_from_cm, _short_r1_name


def plot_selective_r1_cm(
    y_true: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    tau: float,
    out_path: Path,
) -> dict[str, Any]:
    n_cls = len(classes)
    conf = probs.max(axis=1)
    raw_pred = probs.argmax(axis=1)
    emitted = conf >= tau
    pred_ext = np.where(emitted, raw_pred, n_cls)  # index n_cls = [unknown]

    # Emitted-only 22x22 CM (diagonal convergence on accepted predictions) + extra column for [unknown]
    cm_ext = np.zeros((n_cls, n_cls + 1), dtype=np.int64)
    for t, p in zip(y_true.tolist(), pred_ext.tolist(), strict=True):
        cm_ext[int(t), int(p)] += 1

    cm_emit = cm_ext[:, :n_cls]
    emit_row_sum = cm_emit.sum(axis=1, keepdims=True)
    # Row-normalize the 22 action columns over EMITTED samples of each row,
    # and show unknown rate (%) of total row in the rightmost column.
    total_row_sum = cm_ext.sum(axis=1, keepdims=True)
    pct_grid = np.zeros((n_cls, n_cls + 1), dtype=np.float64)
    pct_grid[:, :n_cls] = np.divide(cm_emit.astype(np.float64) * 100.0, np.maximum(emit_row_sum, 1))
    pct_grid[:, n_cls] = np.divide(cm_ext[:, n_cls].astype(np.float64) * 100.0, np.maximum(total_row_sum[:, 0], 1))

    n_emit = int(emitted.sum())
    cov = 100.0 * n_emit / max(1, len(y_true))
    sel_acc = 100.0 * float((y_true[emitted] == raw_pred[emitted]).mean()) if n_emit > 0 else 0.0
    sel_mf1 = 100.0 * _macro_f1_from_cm(cm_emit)

    fig, ax = plt.subplots(figsize=(16.5, 13.5), dpi=300)
    # Mask unknown column slightly in a neutral colormap overlay by plotting main 22x22 in Blues
    # and unknown column shaded gently in gray/amber
    main_img = np.ma.masked_all((n_cls, n_cls + 1))
    main_img[:, :n_cls] = pct_grid[:, :n_cls]
    unk_img = np.ma.masked_all((n_cls, n_cls + 1))
    unk_img[:, n_cls] = pct_grid[:, n_cls]

    im = ax.imshow(main_img, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    ax.imshow(unk_img, interpolation="nearest", cmap="Oranges", vmin=0.0, vmax=100.0, alpha=0.85)

    y_labels = [
        f"{_short_r1_name(c)} (emit {int(cm_emit[i].sum())}/{int(cm_ext[i].sum())})"
        for i, c in enumerate(classes)
    ]
    x_labels = [*(_short_r1_name(c) for c in classes), "[ABSTAIN: unknown]"]
    ax.set_xticks(np.arange(n_cls + 1))
    ax.set_yticks(np.arange(n_cls))
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(y_labels, fontsize=8.3)

    for i in range(n_cls):
        for j in range(n_cls + 1):
            cnt = int(cm_ext[i, j])
            pct = pct_grid[i, j]
            if cnt == 0:
                continue
            if j == n_cls:
                txt = f"{pct:.0f}%\n({cnt})"
                color = "white" if pct >= 55.0 else "#7c2d12"
                weight = "bold"
            else:
                txt = f"{pct:.0f}%\n({cnt})" if (i == j or pct >= 6.0) else f"{cnt}"
                color = "white" if pct >= 52.0 else "#111827"
                weight = "bold" if i == j else "normal"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=6.4, fontweight=weight)

    ax.axvline(n_cls - 0.5, color="#ea580c", linewidth=2.2, linestyle="--")
    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.02)
    cbar.set_label("Emitted-Only Row Recall (%)", fontsize=10)
    ax.set_xlabel("Predicted Action Class (Rightmost Orange Column = Abstained 'unknown' % of Row)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Ground-Truth Action Class (Emitted / Total)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_title(
        f"Cách 4 — R1 Selective Confusion Matrix (OOF τ={tau:.3f}) on MEVA test_new_camera (N={len(y_true):,})\n"
        f"Coverage = {cov:.1f}% ({n_emit:,}/{len(y_true):,}) | Selective Top-1 Acc = {sel_acc:.2f}% | Emitted Macro-F1 = {sel_mf1:.2f}%",
        fontsize=12.2,
        fontweight="bold",
        pad=14,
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
        "tau": tau,
        "coverage_pct": round(cov, 2),
        "n_emitted": n_emit,
        "selective_top1_acc": round(sel_acc, 2),
        "emitted_macro_f1": round(sel_mf1, 2),
        "path": str(out_path),
    }


def main() -> int:
    test = load_test_new_camera(Path("D:/datasets/meva_test_new_camera_clip_dfine"))
    part_a = json.loads(Path("output/pt_n1_part_a/N1_PART_A_REPORT.json").read_text(encoding="utf-8"))
    b_info = part_a["variants"]["r1a_dual_oof_blend_det"]
    app_l, _ = predict_r1_ckpt_logits(Path("output/pt_n1_part_a/r1a_app_temporal_causal.pt"), test, device="cpu")
    tr_l, _ = predict_r1_ckpt_logits(Path("output/pt_n1_part_a/r1a_traj_only_ema.pt"), test, device="cpu")
    vrate = test["det_valid"].mean(axis=1)[:, None]
    r1_logits = (app_l / float(b_info["app_temp_oof"])) + float(b_info["blend_weight_oof"]) * vrate * (tr_l / float(b_info["traj_temp_oof"]))
    probs = apply_temperature(r1_logits, float(b_info["temperature_oof"]))

    out_dir = Path("output/pt_figures")
    r46 = plot_selective_r1_cm(test["y"], probs, test["classes"], 0.460, out_dir / "cm_r1_selective_tau046_test.png")
    r59 = plot_selective_r1_cm(test["y"], probs, test["classes"], 0.590, out_dir / "cm_r1_selective_tau059_test.png")
    print(json.dumps({"tau_046": r46, "tau_059": r59}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
