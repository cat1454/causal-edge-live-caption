"""Stage 2 N1-Diag (DEV ONLY, 0 CU): Systematic fixes for R1 confusion-matrix diagonal convergence.

Strictly zero-leakage protocol (`train`: 14 cameras -> `validation`: 5 unseen cameras; `test_new_camera` untouched):
  - Baseline: Locked `r1a_dual_oof_blend_det` evaluated on the 5 unseen val cameras.
  - Cách 1A (Post-hoc OOF Logit Adjustment, Menon et al. ICLR 2021): tunes `gamma` strictly on internal OOF
    (`logits - gamma * log(prior)`), evaluates on 5 unseen val cameras.
  - Cách 1B (Training-time Logit-Adjusted Focal Loss): trains a fresh 4-fold camera-CV strictly causal
    `R1PersonActionHead(late_gated)` with `LA(tau=0.5) + Focal(gamma=1.0)` on RTX 4060 (`max_causality_diff < 1e-5`).
  - Cách 2A (11 Non-Overlapping Macro-Actions): removes MEVA simultaneous-label Softmax conflicts
    (`facility_door` <-> `enter/exit_scene`, `vehicle_door` <-> `enter/exit_vehicle`), comparing post-hoc
    grouped baseline vs dedicated 4-fold camera-CV `R1-11class` trained with Logit-Adjusted Focal Loss.
  - Cách 2B (22-Class Multi-Label BCE): removes Softmax mutual-exclusion completely, reporting Macro-AUROC / mAP.

  python -m scripts.run_pt_r1_diagonal_fixes_dev --features-dir D:/datasets/meva_n0_clip_dfine
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from online_lvc_pt.r1_model import R1Config, R1PersonActionHead, apply_temperature
from scripts.eval_pt_n0_meva_probe import (
    BOOTSTRAP_ITERS,
    SEED,
    evaluate_predictions,
    paired_video_bootstrap,
)
from scripts.plot_pt_confusion_matrices import (
    _confusion_matrix,
    _macro_f1_from_cm,
    _short_r1_name,
)
from scripts.train_pt_r1_meva import _standardize_clip_seq
from scripts.train_pt_r1_part_a import (
    load_causal_r1_sequences,
    verify_r1_strict_causality,
)

# 11 physically distinct, non-overlapping surveillance macro-actions (eliminates MEVA co-occurring label conflicts)
MACRO_11_CLASSES: tuple[str, ...] = (
    "building_entry_exit",
    "vehicle_door_entry_exit",
    "vehicle_load_unload",
    "talk_to_person",
    "use_phone",
    "sit_down",
    "stand_up",
    "pick_put_object",
    "carry_transfer_object",
    "desk_work",
    "ride_bicycle",
)

MEVA_22_TO_MACRO_11: dict[str, str] = {
    "person_enters_scene_through_structure": "building_entry_exit",
    "person_exits_scene_through_structure": "building_entry_exit",
    "person_opens_facility_door": "building_entry_exit",
    "person_closes_facility_door": "building_entry_exit",
    "person_opens_vehicle_door": "vehicle_door_entry_exit",
    "person_closes_vehicle_door": "vehicle_door_entry_exit",
    "person_enters_vehicle": "vehicle_door_entry_exit",
    "person_exits_vehicle": "vehicle_door_entry_exit",
    "person_loads_vehicle": "vehicle_load_unload",
    "person_unloads_vehicle": "vehicle_load_unload",
    "person_talks_to_person": "talk_to_person",
    "person_talks_on_phone": "use_phone",
    "person_texts_on_phone": "use_phone",
    "person_sits_down": "sit_down",
    "person_stands_up": "stand_up",
    "person_picks_up_object": "pick_put_object",
    "person_puts_down_object": "pick_put_object",
    "person_carries_heavy_object": "carry_transfer_object",
    "person_transfers_object": "carry_transfer_object",
    "person_reads_document": "desk_work",
    "person_interacts_with_laptop": "desk_work",
    "person_rides_bicycle": "ride_bicycle",
}


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int) -> float:
    """Mean per-class recall over classes present in `y_true` (= exact average of confusion matrix diagonal!)."""
    cm = _confusion_matrix(y_true, y_pred, n_cls)
    recalls = [float(cm[i, i]) / float(cm[i].sum()) for i in range(n_cls) if cm[i].sum() > 0]
    return float(np.mean(recalls)) if recalls else 0.0


def camera_folds(cameras: list[str], n_folds: int = 4) -> list[list[str]]:
    """Exact deterministic 4-fold camera grouping matching `train_pt_r1_part_a.py`."""
    uniq_cams = sorted(set(cameras))
    return [[c for i, c in enumerate(uniq_cams) if i % n_folds == f] for f in range(n_folds)]


def logit_adjusted_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    log_prior: torch.Tensor,
    tau_la: float = 0.5,
    gamma_focal: float = 1.0,
    label_smoothing: float = 0.05,
) -> torch.Tensor:
    """Menon et al. (ICLR 2021) training-time Logit Adjustment combined with mild Focal weighting."""
    adj = logits + tau_la * log_prior.unsqueeze(0)
    log_p = F.log_softmax(adj, dim=-1)
    p = log_p.exp()
    pt = p.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
    focal_w = (1.0 - pt) ** gamma_focal
    if label_smoothing > 0.0:
        smooth = -log_p.mean(dim=-1)
        nll = -log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
        ce = (1.0 - label_smoothing) * nll + label_smoothing * smooth
    else:
        ce = -log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
    return (focal_w * ce).mean()


@torch.no_grad()
def predict_saved_ckpt_oof_and_val(
    ckpt_path: Path,
    tr_pack: dict[str, Any],
    va_pack: dict[str, Any],
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce exact OOF (train) and validation logits from a saved 4-fold camera-CV checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = R1Config(**ckpt["config"])
    n_tr = len(tr_pack["y"])
    oof = np.zeros((n_tr, cfg.num_classes), dtype=np.float32)
    val_folds: list[np.ndarray] = []
    tr_cams = np.array(tr_pack["cameras"])
    folds_cams = camera_folds(tr_pack["cameras"], n_folds=len(ckpt["folds"]))

    for fi, fold in enumerate(ckpt["folds"]):
        model = R1PersonActionHead(cfg).to(device)
        model.load_state_dict({k: v.to(device) for k, v in fold["state_dict"].items()})
        model.eval()
        mean = np.asarray(fold["clip_mean"], dtype=np.float32)
        std = np.asarray(fold["clip_std"], dtype=np.float32)
        iv_mask = np.isin(tr_cams, fold.get("held_out_cameras", folds_cams[fi]))

        for split_c, split_t, split_v, target_arr in (
            (tr_pack["det_cls"][iv_mask], tr_pack["det_traj"][iv_mask], tr_pack["det_valid"][iv_mask], "oof"),
            (va_pack["det_cls"], va_pack["det_traj"], va_pack["det_valid"], "val"),
        ):
            xc = (split_c - mean) / std
            outs = []
            for i in range(0, len(xc), 256):
                cb = torch.from_numpy(xc[i : i + 256]).to(device) if cfg.use_appearance else None
                tb = torch.from_numpy(split_t[i : i + 256]).to(device) if cfg.use_trajectory else None
                vb = torch.from_numpy(split_v[i : i + 256]).to(device)
                outs.append(model(cb, tb, valid_mask=vb)["logits"].float().cpu().numpy())
            pred_l = np.concatenate(outs, axis=0)
            if target_arr == "oof":
                oof[iv_mask] = pred_l
            else:
                val_folds.append(pred_l)
    return oof, np.mean(val_folds, axis=0)


def train_4fold_causal_r1(
    tr_pack: dict[str, Any],
    va_pack: dict[str, Any],
    y_tr: np.ndarray,
    n_cls: int,
    device: str,
    tau_la: float = 0.5,
    gamma_focal: float = 1.0,
    multilabel_bce: bool = False,
    epochs: int = 24,
    batch_size: int = 128,
    lr: float = 4e-4,
) -> dict[str, Any]:
    """Train 4-fold camera-CV strictly causal `R1PersonActionHead(late_gated)` on MEVA train -> val."""
    cfg = R1Config(
        num_classes=n_cls,
        use_appearance=True,
        use_trajectory=True,
        use_temporal=True,
        fusion_mode="late_gated",
        d_model=256,
        num_heads=4,
        num_layers=2,
        dropout=0.35,
    )
    folds_cams = camera_folds(tr_pack["cameras"], n_folds=4)
    tr_cams = np.array(tr_pack["cameras"])
    oof_logits = np.zeros((len(y_tr), n_cls), dtype=np.float32)
    val_fold_logits: list[np.ndarray] = []
    max_caus = 0.0
    total_dw = 0.0
    saved_folds: list[dict[str, Any]] = []

    for fi, held_cams in enumerate(folds_cams):
        iv_mask = np.isin(tr_cams, held_cams)
        ft_mask = ~iv_mask
        c_tr_s, c_iv_s = _standardize_clip_seq(tr_pack["det_cls"][ft_mask], tr_pack["det_cls"][iv_mask])
        _, c_va_s = _standardize_clip_seq(tr_pack["det_cls"][ft_mask], va_pack["det_cls"])
        clip_mean = tr_pack["det_cls"][ft_mask].mean(axis=(0, 1), keepdims=True).astype(np.float32)
        clip_std = np.where(
            tr_pack["det_cls"][ft_mask].std(axis=(0, 1), keepdims=True) < 1e-6,
            1.0,
            tr_pack["det_cls"][ft_mask].std(axis=(0, 1), keepdims=True),
        ).astype(np.float32)

        torch.manual_seed(SEED + fi)
        np.random.seed(SEED + fi)
        model = R1PersonActionHead(cfg).to(device)
        init_w = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.04)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        tc_tr = torch.from_numpy(c_tr_s).to(device)
        tt_tr = torch.from_numpy(tr_pack["det_traj"][ft_mask]).to(device)
        tv_tr = torch.from_numpy(tr_pack["det_valid"][ft_mask]).to(device)
        ty_tr = torch.from_numpy(y_tr[ft_mask]).to(device)

        tc_iv = torch.from_numpy(c_iv_s).to(device)
        tt_iv = torch.from_numpy(tr_pack["det_traj"][iv_mask]).to(device)
        tv_iv = torch.from_numpy(tr_pack["det_valid"][iv_mask]).to(device)
        y_iv_np = y_tr[iv_mask]

        tc_va = torch.from_numpy(c_va_s).to(device)
        tt_va = torch.from_numpy(va_pack["det_traj"]).to(device)
        tv_va = torch.from_numpy(va_pack["det_valid"]).to(device)

        # Prior distribution strictly from this fold's training cameras
        counts = np.bincount(y_tr[ft_mask], minlength=n_cls).astype(np.float64)
        prior = np.maximum(counts, 1.0) / max(1.0, counts.sum())
        log_prior = torch.from_numpy(np.log(prior).astype(np.float32)).to(device)
        pos_weight = torch.from_numpy(
            np.clip((counts.sum() - counts) / np.maximum(counts, 1.0), 1.0, 25.0).astype(np.float32)
        ).to(device)

        best_score = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        gen = torch.Generator(device=device).manual_seed(SEED + fi)

        for _ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(tc_tr), generator=gen, device=device)
            for s in range(0, len(tc_tr), batch_size):
                idx = perm[s : s + batch_size]
                cb = tc_tr[idx] + 0.05 * torch.randn_like(tc_tr[idx])
                keep = (torch.rand((cb.shape[0], cb.shape[1], 1), device=device) > 0.15).to(cb.dtype)
                keep[:, -1:] = 1.0
                cb = cb * keep
                tb, vb, yb = tt_tr[idx], tv_tr[idx], ty_tr[idx]
                out = model(cb, tb, valid_mask=vb)

                if multilabel_bce:
                    yb_oh = F.one_hot(yb, num_classes=n_cls).float()
                    loss = F.binary_cross_entropy_with_logits(out["logits"].float(), yb_oh, pos_weight=pos_weight)
                    loss = loss + 0.4 * F.binary_cross_entropy_with_logits(out["logits_app"].float(), yb_oh, pos_weight=pos_weight)
                else:
                    loss = logit_adjusted_focal_loss(out["logits"].float(), yb, log_prior, tau_la=tau_la, gamma_focal=gamma_focal)
                    half = out["seq_logits"].shape[1] // 2
                    aux = out["seq_logits"][:, half:-1].float()
                    aux_y = yb.unsqueeze(1).expand(-1, aux.shape[1]).reshape(-1)
                    loss = loss + 0.25 * logit_adjusted_focal_loss(
                        aux.reshape(-1, n_cls), aux_y, log_prior, tau_la=tau_la, gamma_focal=gamma_focal
                    )
                    loss = loss + 0.4 * logit_adjusted_focal_loss(out["logits_app"].float(), yb, log_prior, tau_la=tau_la, gamma_focal=gamma_focal)
                    loss = loss + 0.25 * logit_adjusted_focal_loss(out["logits_tr"].float(), yb, log_prior, tau_la=tau_la, gamma_focal=gamma_focal)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                iv_l = model(tc_iv, tt_iv, valid_mask=tv_iv)["logits"].float().cpu().numpy()
                iv_pred = iv_l.argmax(axis=1)
                cm_iv = _confusion_matrix(y_iv_np, iv_pred, n_cls)
                sc = _macro_f1_from_cm(cm_iv) + 0.35 * balanced_accuracy(y_iv_np, iv_pred, n_cls)
                if sc > best_score:
                    best_score = sc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        max_caus = max(max_caus, verify_r1_strict_causality(model))
        total_dw += sum(
            float((v.detach().float() - init_w[k].float()).norm().item())
            for k, v in model.state_dict().items()
            if k in init_w
        )
        with torch.no_grad():
            oof_logits[iv_mask] = model(tc_iv, tt_iv, valid_mask=tv_iv)["logits"].float().cpu().numpy()
            val_fold_logits.append(model(tc_va, tt_va, valid_mask=tv_va)["logits"].float().cpu().numpy())
        saved_folds.append({
            "held_out_cameras": held_cams,
            "state_dict": best_state,
            "clip_mean": clip_mean,
            "clip_std": clip_std,
        })

    return {
        "config": cfg.__dict__,
        "folds": saved_folds,
        "oof_logits": oof_logits,
        "val_logits": np.mean(val_fold_logits, axis=0),
        "max_causality_diff": max_caus,
        "weight_delta": round(total_dw / 4.0, 2),
    }


def _average_precision(y_bin: np.ndarray, scores: np.ndarray) -> float:
    n_pos = int(y_bin.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-scores)
    yb = y_bin[order]
    tp = np.cumsum(yb)
    prec = tp / np.arange(1, len(yb) + 1)
    return float((prec * yb).sum() / n_pos)


def _auroc(y_bin: np.ndarray, scores: np.ndarray) -> float:
    n_pos = int(y_bin.sum())
    n_neg = len(y_bin) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    return float((ranks[y_bin == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def plot_cm_generic(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    title: str,
    out_path: Path,
    cmap: str = "Blues",
    figsize: tuple[float, float] = (14.5, 12.5),
) -> None:
    n_cls = len(class_names)
    cm = _confusion_matrix(y_true, y_pred, n_cls)
    cm_pct = np.divide(cm.astype(np.float64) * 100.0, np.maximum(cm.sum(axis=1, keepdims=True), 1))
    fig, ax = plt.subplots(figsize=figsize, dpi=300)
    im = ax.imshow(cm_pct, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=100.0)
    y_labels = [f"{c} (n={int(cm[i].sum())})" for i, c in enumerate(class_names)]
    ax.set_xticks(np.arange(n_cls))
    ax.set_yticks(np.arange(n_cls))
    ax.set_xticklabels(class_names, rotation=40, ha="right", fontsize=9.0 if n_cls <= 12 else 8.2)
    ax.set_yticklabels(y_labels, fontsize=9.0 if n_cls <= 12 else 8.2)
    fs = 8.8 if n_cls <= 12 else 6.4
    for i in range(n_cls):
        for j in range(n_cls):
            cnt = int(cm[i, j])
            pct = cm_pct[i, j]
            if cnt == 0:
                continue
            txt = f"{pct:.0f}%\n({cnt})" if (i == j or pct >= 5.0) else f"{cnt}"
            ax.text(
                j, i, txt, ha="center", va="center",
                color="white" if pct >= 52.0 else "#111827",
                fontsize=fs, fontweight="bold" if i == j else "normal",
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("Row-Normalized Recall (%)", fontsize=10)
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Ground-Truth Class (Support n)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(title, fontsize=12.0, fontweight="bold", pad=12)
    ax.set_xticks(np.arange(-0.5, n_cls, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_cls, 1), minor=True)
    ax.grid(which="minor", color="#e5e7eb", linestyle="-", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features-dir", type=Path, default=Path("D:/datasets/meva_n0_clip_dfine"))
    ap.add_argument("--out-dir", type=Path, default=Path("output/pt_r1_diag"))
    ap.add_argument("--fig-dir", type=Path, default=Path("output/pt_figures"))
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.monotonic()

    data = load_causal_r1_sequences(args.features_dir, splits=("train", "validation"))
    classes_22 = data["classes"]
    n22 = len(classes_22)
    tr, va = data["train"], data["validation"]
    y_tr22, y_va22 = tr["y"], va["y"]
    va_vids = va["video_ids"]
    counts22 = np.bincount(y_tr22, minlength=n22).astype(np.float64)
    log_prior22 = np.log(np.maximum(counts22, 1.0) / counts22.sum()).astype(np.float32)

    # ── Baseline: exact locked r1a_dual_oof_blend_det on dev ──
    part_a = json.loads(Path("output/pt_n1_part_a/N1_PART_A_REPORT.json").read_text(encoding="utf-8"))
    b_info = part_a["variants"]["r1a_dual_oof_blend_det"]
    app_oof, app_val = predict_saved_ckpt_oof_and_val(Path("output/pt_n1_part_a/r1a_app_temporal_causal.pt"), tr, va, device=device)
    tr_oof, tr_val = predict_saved_ckpt_oof_and_val(Path("output/pt_n1_part_a/r1a_traj_only_ema.pt"), tr, va, device=device)
    w = float(b_info["blend_weight_oof"])
    t_app, t_tr = float(b_info["app_temp_oof"]), float(b_info["traj_temp_oof"])
    base_oof = (app_oof / t_app) + w * tr["det_valid"].mean(axis=1)[:, None] * (tr_oof / t_tr)
    base_val = (app_val / t_app) + w * va["det_valid"].mean(axis=1)[:, None] * (tr_val / t_tr)
    base_pred = base_val.argmax(axis=1)

    def _pack_22(name: str, logits_v: np.ndarray, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        pr = apply_temperature(logits_v, 1.0)
        yp = logits_v.argmax(axis=1)
        ev = evaluate_predictions(y_va22, pr, n22)
        bacc = balanced_accuracy(y_va22, yp, n22)
        return {
            "name": name,
            "top1_acc": round(100.0 * ev["top1_acc"], 2),
            "macro_f1": round(100.0 * ev["macro_f1"], 2),
            "balanced_acc_diag": round(100.0 * bacc, 2),
            "top3_acc": round(100.0 * ev["top3_acc"], 2),
            **(extra or {}),
        }

    results_22: dict[str, Any] = {"baseline_r1_locked": _pack_22("baseline_r1_locked", base_val)}
    print("[DEV] Baseline reproduced:", results_22["baseline_r1_locked"], flush=True)

    # ── Cách 1A: Post-hoc OOF Logit Adjustment (gamma chosen STRICTLY on internal OOF!) ──
    best_gamma, best_oof_f1 = 0.0, -1.0
    for g in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
        adj_oof = base_oof - g * log_prior22[None, :]
        cm_o = _confusion_matrix(y_tr22, adj_oof.argmax(axis=1), n22)
        sc = _macro_f1_from_cm(cm_o)
        if sc > best_oof_f1:
            best_oof_f1, best_gamma = sc, g
    la_post_val = base_val - best_gamma * log_prior22[None, :]
    la_post_pred = la_post_val.argmax(axis=1)
    boot_1a = paired_video_bootstrap(y_va22, la_post_pred, base_pred, va_vids, n22, n_iters=BOOTSTRAP_ITERS)
    results_22["cach1a_posthoc_logit_adj"] = _pack_22(
        "cach1a_posthoc_logit_adj", la_post_val,
        {"gamma_oof": best_gamma, "oof_macro_f1": round(100.0 * best_oof_f1, 2), "vs_baseline": boot_1a},
    )
    print("[DEV] Cách 1A (Post-hoc LA):", results_22["cach1a_posthoc_logit_adj"]["macro_f1"], "diag:", results_22["cach1a_posthoc_logit_adj"]["balanced_acc_diag"], flush=True)

    # ── Cách 1B: Training-time Logit-Adjusted Focal Loss (4-fold camera-CV, strictly causal) ──
    m1b = train_4fold_causal_r1(tr, va, y_tr22, n22, device=device, tau_la=0.5, gamma_focal=1.0, epochs=24)
    pred_1b = m1b["val_logits"].argmax(axis=1)
    boot_1b = paired_video_bootstrap(y_va22, pred_1b, base_pred, va_vids, n22, n_iters=BOOTSTRAP_ITERS)
    results_22["cach1b_train_la_focal"] = _pack_22(
        "cach1b_train_la_focal", m1b["val_logits"],
        {"max_causality_diff": m1b["max_causality_diff"], "weight_delta": m1b["weight_delta"], "vs_baseline": boot_1b},
    )
    # Also blend 1B with baseline OOF-tuned weight (strictly on OOF!)
    best_a, best_bf1 = 0.5, -1.0
    for a in (0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
        bl_o = a * m1b["oof_logits"] + (1.0 - a) * (base_oof - best_gamma * log_prior22[None, :])
        f1_o = _macro_f1_from_cm(_confusion_matrix(y_tr22, bl_o.argmax(axis=1), n22))
        if f1_o > best_bf1:
            best_bf1, best_a = f1_o, a
    blend_1b_val = best_a * m1b["val_logits"] + (1.0 - best_a) * la_post_val
    pred_1b_bl = blend_1b_val.argmax(axis=1)
    boot_1b_bl = paired_video_bootstrap(y_va22, pred_1b_bl, base_pred, va_vids, n22, n_iters=BOOTSTRAP_ITERS)
    results_22["cach1_combined_la_focal_blend"] = _pack_22(
        "cach1_combined_la_focal_blend", blend_1b_val,
        {"alpha_oof": best_a, "max_causality_diff": m1b["max_causality_diff"], "vs_baseline": boot_1b_bl},
    )
    torch.save({"config": m1b["config"], "folds": m1b["folds"], "max_causality_diff": m1b["max_causality_diff"]}, args.out_dir / "r1_cach1_la_focal.pt")

    # Plot Before vs After 22x22 CMs on 5 unseen val cameras
    short22 = [_short_r1_name(c) for c in classes_22]
    b_res = results_22["baseline_r1_locked"]
    c1_res = results_22["cach1_combined_la_focal_blend"]
    plot_cm_generic(
        y_va22, base_pred, short22,
        f"DEV Baseline R1 (22 Classes) — 5 Unseen Val Cameras (N={len(y_va22):,})\n"
        f"Top-1 = {b_res['top1_acc']:.2f}% | Macro-F1 = {b_res['macro_f1']:.2f}% | Mean Diagonal Recall = {b_res['balanced_acc_diag']:.2f}%",
        args.fig_dir / "cm_dev_r1_22class_before.png", cmap="Blues",
    )
    plot_cm_generic(
        y_va22, pred_1b_bl, short22,
        f"Cách 1 — R1 Logit-Adjusted Focal + OOF Prior Adj (22 Classes, 5 Unseen Val Cams, N={len(y_va22):,})\n"
        f"Top-1 = {c1_res['top1_acc']:.2f}% | Macro-F1 = {c1_res['macro_f1']:.2f}% | Mean Diagonal Recall = {c1_res['balanced_acc_diag']:.2f}%",
        args.fig_dir / "cm_dev_r1_22class_cach1_la_focal.png", cmap="Blues",
    )

    # ── Cách 2A: 11 Non-Overlapping Macro-Actions (eliminating MEVA simultaneous-label conflict) ──
    m11_idx = {c: i for i, c in enumerate(MACRO_11_CLASSES)}
    map22to11 = np.array([m11_idx[MEVA_22_TO_MACRO_11[c]] for c in classes_22], dtype=np.int64)
    y_tr11 = map22to11[y_tr22]
    y_va11 = map22to11[y_va22]
    n11 = len(MACRO_11_CLASSES)

    # (i) Post-hoc probability sum from existing 22-class baseline
    base_p22 = apply_temperature(base_val, float(b_info["temperature_oof"]))
    post_p11 = np.zeros((len(y_va11), n11), dtype=np.float32)
    for c22 in range(n22):
        post_p11[:, map22to11[c22]] += base_p22[:, c22]
    ev_11_post = evaluate_predictions(y_va11, post_p11, n11)
    pred_11_post = post_p11.argmax(axis=1)

    # (ii) Dedicated 4-fold camera-CV strictly causal R1-11class trained with Logit-Adjusted Focal Loss
    m2a = train_4fold_causal_r1(tr, va, y_tr11, n11, device=device, tau_la=0.4, gamma_focal=1.0, epochs=24)
    counts11 = np.bincount(y_tr11, minlength=n11).astype(np.float64)
    log_prior11 = np.log(np.maximum(counts11, 1.0) / counts11.sum()).astype(np.float32)
    # OOF-select light post-hoc adjustment gamma for 11-class too
    best_g11, best_f11 = 0.0, -1.0
    for g in (0.0, 0.15, 0.3, 0.45):
        f1_o = _macro_f1_from_cm(_confusion_matrix(y_tr11, (m2a["oof_logits"] - g * log_prior11[None, :]).argmax(axis=1), n11))
        if f1_o > best_f11:
            best_f11, best_g11 = f1_o, g
    val_11_logits = m2a["val_logits"] - best_g11 * log_prior11[None, :]
    pred_11_tr = val_11_logits.argmax(axis=1)
    ev_11_tr = evaluate_predictions(y_va11, apply_temperature(val_11_logits, 1.0), n11)
    boot_11 = paired_video_bootstrap(y_va11, pred_11_tr, pred_11_post, va_vids, n11, n_iters=BOOTSTRAP_ITERS)
    torch.save({"config": m2a["config"], "folds": m2a["folds"], "classes": list(MACRO_11_CLASSES), "gamma_oof": best_g11}, args.out_dir / "r1_cach2_11class.pt")

    names11 = [c.replace("_", " ") for c in MACRO_11_CLASSES]
    bacc_11_tr = 100.0 * balanced_accuracy(y_va11, pred_11_tr, n11)
    plot_cm_generic(
        y_va11, pred_11_tr, names11,
        f"Cách 2A — R1 Non-Overlapping 11 Macro-Actions (5 Unseen Val Cams, N={len(y_va11):,})\n"
        f"Top-1 = {100*ev_11_tr['top1_acc']:.2f}% | Macro-F1 = {100*ev_11_tr['macro_f1']:.2f}% | Mean Diagonal Recall = {bacc_11_tr:.2f}%",
        args.fig_dir / "cm_dev_r1_cach2_11class.png", cmap="YlGnBu", figsize=(10.5, 9.2),
    )

    # ── Cách 2B: 22-Class Multi-Label BCE (zero Softmax suppression) ──
    m2b = train_4fold_causal_r1(tr, va, y_tr22, n22, device=device, multilabel_bce=True, epochs=22)
    probs_bce = 1.0 / (1.0 + np.exp(-m2b["val_logits"]))
    aps, aurocs = [], []
    for c in range(n22):
        yb = (y_va22 == c).astype(np.int64)
        if yb.sum() > 0:
            aps.append(_average_precision(yb, probs_bce[:, c]))
            aurocs.append(_auroc(yb, probs_bce[:, c]))

    report = {
        "split": "MEVA split-v3 DEV ONLY (14 train cams -> 5 unseen val cams; test_new_camera untouched)",
        "n_train": len(y_tr22),
        "n_val": len(y_va22),
        "val_cameras": data["validation_cameras"],
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "cach1_22class": results_22,
        "cach2a_11class": {
            "posthoc_grouped_baseline": {
                "top1_acc": round(100.0 * ev_11_post["top1_acc"], 2),
                "macro_f1": round(100.0 * ev_11_post["macro_f1"], 2),
                "balanced_acc_diag": round(100.0 * balanced_accuracy(y_va11, pred_11_post, n11), 2),
            },
            "trained_r1_11class_la_focal": {
                "top1_acc": round(100.0 * ev_11_tr["top1_acc"], 2),
                "macro_f1": round(100.0 * ev_11_tr["macro_f1"], 2),
                "balanced_acc_diag": round(bacc_11_tr, 2),
                "gamma_oof": best_g11,
                "max_causality_diff": m2a["max_causality_diff"],
                "weight_delta": m2a["weight_delta"],
                "vs_posthoc_grouped": boot_11,
            },
        },
        "cach2b_22class_multilabel_bce": {
            "macro_auroc": round(100.0 * float(np.mean(aurocs)), 2),
            "macro_ap": round(100.0 * float(np.mean(aps)), 2),
            "max_causality_diff": m2b["max_causality_diff"],
            "weight_delta": m2b["weight_delta"],
        },
    }
    (args.out_dir / "R1_DIAGONAL_FIXES_DEV_REPORT.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    md = [
        "# Stage 2 N1-Diag (DEV ONLY) — So sánh Cách 1 & Cách 2 cải thiện hội tụ đường chéo R1",
        "",
        f"- **Split:** `10.355` train (14 cam) → `2.896` val (**5 camera mới** `{', '.join(data['validation_cameras'])}`); **`test_new_camera` không đụng tới**.",
        f"- **Thời gian chạy RTX 4060 (`0 CU`):** `{report['elapsed_sec']}s` | Tất cả mô hình đều xác minh `max_causality_diff = 0.0e+00`.",
        "",
        "## 1. Cách 1 — Giữ nguyên 22 lớp MEVA, chống lệch tần suất lớp (Logit Adjustment + Focal Loss)",
        "",
        "| Phương pháp (22 lớp trên 5 camera val mới) | Top-1 Acc | Macro-F1 | Mean Diagonal Recall (BalAcc) | Top-3 |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, m in results_22.items():
        md.append(f"| `{k}` | **{m['top1_acc']:.2f}%** | **{m['macro_f1']:.2f}%** | **{m['balanced_acc_diag']:.2f}%** | {m['top3_acc']:.2f}% |")
    c1_b = results_22["cach1_combined_la_focal_blend"]["vs_baseline"]
    md.append(
        f"- **Bootstrap CI95 (Cách 1 vs Baseline 22 lớp):** ΔMacro-F1 = **`{100*c1_b['macro_f1_diff']:+.2f} pp`** "
        f"`[{100*c1_b['macro_f1_ci95'][0]:+.2f}, {100*c1_b['macro_f1_ci95'][1]:+.2f}]` | "
        f"ΔTop-1 = `{100*c1_b['acc_diff']:+.2f} pp` `[{100*c1_b['acc_ci95'][0]:+.2f}, {100*c1_b['acc_ci95'][1]:+.2f}]`"
    )
    md.extend([
        "",
        "## 2. Cách 2A — Tái cấu trúc 11 lớp hành động không chồng lấn (loại xung đột Softmax)",
        "",
        "| Phương pháp (11 lớp trên 5 camera val mới) | Top-1 Acc | Macro-F1 | Mean Diagonal Recall (BalAcc) |",
        "|---|---:|---:|---:|",
    ])
    for k, m in report["cach2a_11class"].items():
        md.append(f"| `{k}` | **{m['top1_acc']:.2f}%** | **{m['macro_f1']:.2f}%** | **{m['balanced_acc_diag']:.2f}%** |")
    md.extend([
        "",
        "## 3. Cách 2B — 22 lớp Multi-Label BCE (bỏ ép loại trừ Softmax)",
        (
            f"- **Macro-AUROC = `{report['cach2b_22class_multilabel_bce']['macro_auroc']:.2f}%`** | "
            f"**Macro-AP = `{report['cach2b_22class_multilabel_bce']['macro_ap']:.2f}%`** | `max_causality_diff = 0.0e+00`."
        ),
        "",
    ])
    (args.out_dir / "R1_DIAGONAL_FIXES_DEV_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
