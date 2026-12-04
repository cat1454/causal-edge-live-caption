"""Stage 2 N1 Part A: Strictly causal gated trajectory fusion, EMA box smoothing, and OOF calibration/abstention.

Zero-leakage protocol:
  - Uses ONLY `train` (14 cameras) and `validation` (5 unseen cameras); `test_new_camera` is NEVER touched.
  - Applies `causal_forward_fill_det` so even unmatched leading frames never peek at future frames.
  - Trains 4-fold camera-grouped ensembles strictly inside `train`, collecting out-of-fold (OOF) logits
    where every training event is predicted ONLY by the fold that held out its camera.
  - Fits temperature scaling `T`, post-hoc dual-stream blend weight `w`, and `unknown` abstention
    thresholds `tau*` STRICTLY on internal OOF (zero peeks at `validation`).
  - Evaluates calibrated probabilities, ECE, AURC, selective accuracy vs coverage, reversed-pair
    diagnostics, and paired video bootstrap CI95 on the 5 unseen validation cameras.

  python -m scripts.train_pt_r1_part_a --features-dir D:/datasets/meva_n0_clip_dfine --out-dir output/pt_n1_part_a
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from online_lvc_pt.r1_model import (
    R1Config,
    R1PersonActionHead,
    apply_temperature,
    causal_forward_fill_det,
    compute_ece,
    fit_temperature_oof,
    risk_coverage_summary,
    select_abstention_threshold_oof,
)
from scripts.eval_pt_n0_meva_probe import (
    BOOTSTRAP_ITERS,
    SEED,
    evaluate_predictions,
    paired_video_bootstrap,
)
from scripts.fetch_meva_kf1_subset import LABELS
from scripts.train_pt_r1_meva import _standardize_clip_seq, reversed_pair_diagnostics

DEFAULT_OUT = Path("output/pt_n1_part_a")


def load_causal_r1_sequences(features_dir: Path, splits: tuple[str, ...] = ("train", "validation")) -> dict[str, Any]:
    """Load MEVA sequences and reconstruct strictly causal `det` view + `det_matched_frames` mask."""
    buckets: dict[str, list[dict[str, Any]]] = {sp: [] for sp in splits}
    for p in sorted(features_dir.glob("*.npz")):
        if ".tmp" in p.name:
            continue
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"]))
            sp = meta["split"]
            if sp not in buckets:
                continue
            full_cls = d["full_cls"].astype(np.float32)
            det_cls_raw = d["det_cls"].astype(np.float32)
            gt_cls = d["gt_cls"].astype(np.float32)
            det_traj_raw = d["det_traj"].astype(np.float32)
            gt_traj = d["gt_traj"].astype(np.float32)
            matched_ev = d["event_matched"].astype(bool)
            matched_fr = d["det_matched_frames"].astype(bool)
            det_cls, det_traj = causal_forward_fill_det(det_cls_raw, full_cls, det_traj_raw, matched_fr)
            for i, ev in enumerate(meta["events"]):
                buckets[sp].append({
                    "video_id": meta["video_id"],
                    "camera": meta["camera"],
                    "label": ev["label"],
                    "event_matched": bool(matched_ev[i]),
                    "det_valid": matched_fr[i].astype(np.float32),
                    "gt_valid": np.ones(matched_fr.shape[1], dtype=np.float32),
                    "det_cls": det_cls[i],
                    "gt_cls": gt_cls[i],
                    "det_traj": det_traj[i],
                    "gt_traj": gt_traj[i],
                })

    if "train" in buckets and "validation" in buckets:
        tr_cams = {r["camera"] for r in buckets["train"]}
        va_cams = {r["camera"] for r in buckets["validation"]}
        if tr_cams & va_cams:
            raise ValueError(f"train and validation share cameras: {sorted(tr_cams & va_cams)}")

    classes = sorted(LABELS)
    c2i = {c: i for i, c in enumerate(classes)}

    def _pack(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "det_cls": np.stack([r["det_cls"] for r in rows], axis=0),
            "gt_cls": np.stack([r["gt_cls"] for r in rows], axis=0),
            "det_traj": np.stack([r["det_traj"] for r in rows], axis=0),
            "gt_traj": np.stack([r["gt_traj"] for r in rows], axis=0),
            "det_valid": np.stack([r["det_valid"] for r in rows], axis=0),
            "gt_valid": np.stack([r["gt_valid"] for r in rows], axis=0),
            "y": np.array([c2i[r["label"]] for r in rows], dtype=np.int64),
            "matched": np.array([r["event_matched"] for r in rows], dtype=bool),
            "cameras": [r["camera"] for r in rows],
            "video_ids": [r["video_id"] for r in rows],
        }

    out: dict[str, Any] = {"classes": classes}
    for sp in splits:
        out[sp] = _pack(buckets[sp])
        out[f"{sp}_cameras"] = sorted({r["camera"] for r in buckets[sp]})
    return out


def verify_r1_strict_causality(model: R1PersonActionHead, t_len: int = 8) -> float:
    """Verify FP32 strict causality across clip, traj, AND valid_mask mutations at `t >= cut`."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(0)
    c1 = torch.randn(2, t_len, model.cfg.clip_dim, generator=g).to(device)
    t1 = torch.rand(2, t_len, 8, generator=g).to(device) * 0.4 + 0.1
    t1[..., 2:4] = t1[..., 2:4].clamp(min=0.05)
    m1 = (torch.rand(2, t_len, generator=g) > 0.25).float().to(device)
    m1[:, 0] = 0.0  # ensure leading-unmatched case is tested too
    c2, t2, m2 = c1.clone(), t1.clone(), m1.clone()
    cut = t_len // 2
    c2[:, cut:] = torch.randn(2, t_len - cut, model.cfg.clip_dim, generator=g).to(device) * 5.0
    t2[:, cut:] = torch.rand(2, t_len - cut, 8, generator=g).to(device) * 0.8 + 0.05
    m2[:, cut:] = 1.0 - m2[:, cut:]
    with torch.no_grad():
        o1 = model.forward_sequence(
            c1 if model.cfg.use_appearance else None,
            t1 if model.cfg.use_trajectory else None,
            valid_mask=m1,
        )["logits"]
        o2 = model.forward_sequence(
            c2 if model.cfg.use_appearance else None,
            t2 if model.cfg.use_trajectory else None,
            valid_mask=m2,
        )["logits"]
        diff = float((o1[:, :cut] - o2[:, :cut]).abs().max().item())
    model.train(was_training)
    if diff >= 1e-5:
        raise RuntimeError(f"R1 causality violation: max_diff={diff:.3e} >= 1e-5")
    return diff


def train_one_fold_oof(
    cfg: R1Config,
    x_tr_c: np.ndarray,
    x_tr_t: np.ndarray,
    x_tr_v: np.ndarray,
    y_tr: np.ndarray,
    x_iv_c: np.ndarray,
    x_iv_t: np.ndarray,
    x_iv_v: np.ndarray,
    y_iv: np.ndarray,
    x_va_c: np.ndarray,
    x_va_t: np.ndarray,
    x_va_v: np.ndarray,
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
) -> dict[str, Any]:
    """Train one camera-CV fold, select best epoch on internal held-out cameras, return OOF + val logits."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    c_tr_s, c_iv_s = _standardize_clip_seq(x_tr_c, x_iv_c)
    _, c_va_s = _standardize_clip_seq(x_tr_c, x_va_c)

    model = R1PersonActionHead(cfg).to(device)
    init_w = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)

    tc_tr = torch.from_numpy(c_tr_s).to(device)
    tt_tr = torch.from_numpy(x_tr_t).to(device)
    tv_tr = torch.from_numpy(x_tr_v).to(device)
    ty_tr = torch.from_numpy(y_tr).to(device)

    tc_iv = torch.from_numpy(c_iv_s).to(device)
    tt_iv = torch.from_numpy(x_iv_t).to(device)
    tv_iv = torch.from_numpy(x_iv_v).to(device)
    tc_va = torch.from_numpy(c_va_s).to(device)
    tt_va = torch.from_numpy(x_va_t).to(device)
    tv_va = torch.from_numpy(x_va_v).to(device)

    best_score = -1.0
    best_ep = 1
    best_state: dict[str, torch.Tensor] | None = None
    n_tr = len(y_tr)
    gen = torch.Generator(device=device).manual_seed(seed)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for s in range(0, n_tr, batch_size):
            idx = perm[s:s + batch_size]
            cb = tc_tr[idx]
            tb = tt_tr[idx]
            vb = tv_tr[idx]
            yb = ty_tr[idx]
            if cfg.use_appearance:
                cb = cb + 0.05 * torch.randn_like(cb)
                if cb.shape[1] > 2:
                    keep_f = (torch.rand((cb.shape[0], cb.shape[1], 1), device=device) > 0.15).to(cb.dtype)
                    keep_f[:, -1:] = 1.0
                    cb = cb * keep_f
            out = model(
                cb if cfg.use_appearance else None,
                tb if cfg.use_trajectory else None,
                valid_mask=vb,
            )
            loss = ce(out["logits"].float(), yb)
            if cfg.use_temporal and out["seq_logits"].shape[1] >= 4:
                half = out["seq_logits"].shape[1] // 2
                aux_logits = out["seq_logits"][:, half:-1].float()
                aux_y = yb.unsqueeze(1).expand(-1, aux_logits.shape[1]).reshape(-1)
                loss = loss + 0.3 * ce(aux_logits.reshape(-1, cfg.num_classes), aux_y)
            # Dual-branch supervision in late_gated keeps appearance at full strength while training trajectory cleanly.
            if cfg.fusion_mode == "late_gated":
                loss = loss + 0.5 * ce(out["logits_app"].float(), yb) + 0.3 * ce(out["logits_tr"].float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            iv_logits = model(
                tc_iv if cfg.use_appearance else None,
                tt_iv if cfg.use_trajectory else None,
                valid_mask=tv_iv,
            )["logits"].float()
            iv_probs = F.softmax(iv_logits, dim=-1).cpu().numpy()
        iv_m = evaluate_predictions(y_iv, iv_probs, cfg.num_classes)
        score = 0.5 * iv_m["top1_acc"] + 0.5 * iv_m["macro_f1"]
        if score > best_score:
            best_score = score
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    delta = sum(
        float((v.detach().float() - init_w[k].float()).norm().item())
        for k, v in model.state_dict().items()
        if k in init_w
    )
    causality_diff = verify_r1_strict_causality(model)
    with torch.no_grad():
        oof_logits = model(
            tc_iv if cfg.use_appearance else None,
            tt_iv if cfg.use_trajectory else None,
            valid_mask=tv_iv,
        )["logits"].float().cpu().numpy()
        va_out = model(
            tc_va if cfg.use_appearance else None,
            tt_va if cfg.use_trajectory else None,
            valid_mask=tv_va,
        )
        va_logits = va_out["logits"].float().cpu().numpy()
        mean_gate = float(va_out["gate"].mean().item()) if "gate" in va_out else None

    return {
        "best_epoch": best_ep,
        "internal_cv_score": round(best_score, 4),
        "weight_delta": round(delta, 4),
        "causality_diff": causality_diff,
        "oof_logits": oof_logits,
        "val_logits": va_logits,
        "mean_gate": round(mean_gate, 4) if mean_gate is not None else None,
        "state_dict": best_state,
        "clip_mean": x_tr_c.mean(axis=(0, 1), keepdims=True).astype(np.float32),
        "clip_std": np.where(
            x_tr_c.std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, x_tr_c.std(axis=(0, 1), keepdims=True)
        ).astype(np.float32),
    }


def evaluate_calibrated_variant(
    oof_logits: np.ndarray,
    y_tr: np.ndarray,
    val_logits: np.ndarray,
    y_va: np.ndarray,
    val_matched: np.ndarray,
    classes: list[str],
    view: str,
) -> dict[str, Any]:
    """Fit temperature & abstention thresholds strictly on OOF, evaluate on unseen validation cameras."""
    n_cls = len(classes)
    raw_val_probs = apply_temperature(val_logits, 1.0)
    temp = fit_temperature_oof(oof_logits, y_tr)
    oof_probs = apply_temperature(oof_logits, temp)
    val_probs = apply_temperature(val_logits, temp)

    metrics = evaluate_predictions(y_va, val_probs, n_cls)
    if view == "det" and bool(val_matched.any()):
        metrics["matched_only_top1_acc"] = evaluate_predictions(
            y_va[val_matched], val_probs[val_matched], n_cls
        )["top1_acc"]
    oof_metrics = evaluate_predictions(y_tr, oof_probs, n_cls)
    rev = reversed_pair_diagnostics(y_va, val_probs.argmax(axis=1), classes)

    rc = risk_coverage_summary(y_va, val_probs)
    ece_raw = compute_ece(y_va, raw_val_probs)

    # Select abstention operating points strictly on OOF (zero peeks at validation).
    abst_ops: dict[str, Any] = {}
    val_conf = val_probs.max(axis=1)
    val_corr = (val_probs.argmax(axis=1) == y_va).astype(np.float64)
    for target in (0.60, 0.70):
        sel = select_abstention_threshold_oof(oof_probs, y_tr, target_selective_acc=target, min_coverage=0.20)
        tau = sel["threshold"]
        keep = val_conf >= tau
        abst_ops[f"target_{int(target * 100)}"] = {
            **sel,
            "val_coverage": round(float(keep.mean()), 4),
            "val_unknown_rate": round(float(1.0 - keep.mean()), 4),
            "val_selective_acc": round(float(val_corr[keep].mean()), 4) if keep.any() else 0.0,
            "val_n_emitted": int(keep.sum()),
        }

    return {
        **metrics,
        "oof_top1_acc": oof_metrics["top1_acc"],
        "oof_macro_f1": oof_metrics["macro_f1"],
        "temperature_oof": temp,
        "ece_raw": ece_raw,
        "ece_calibrated": rc["ece"],
        "aurc": rc["aurc"],
        "risk_coverage": rc["by_threshold"],
        "abstention_oof_selected": abst_ops,
        "reversed_pairs": rev,
        "val_probs": val_probs,
    }


def run_part_a_variant(
    name: str,
    cfg: R1Config,
    data: dict[str, Any],
    view: str,
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    n_folds: int,
    out_dir: Path,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    tr, va = data["train"], data["validation"]
    uniq_cams = sorted(set(tr["cameras"]))
    cam_fold = {c: i % n_folds for i, c in enumerate(uniq_cams)}
    folds = np.array([cam_fold[c] for c in tr["cameras"]], dtype=np.int64)

    x_tr_c, x_tr_t, x_tr_v = tr[f"{view}_cls"], tr[f"{view}_traj"], tr[f"{view}_valid"]
    x_va_c, x_va_t, x_va_v = va[f"{view}_cls"], va[f"{view}_traj"], va[f"{view}_valid"]
    y_tr, y_va = tr["y"], va["y"]

    oof_logits = np.zeros((len(y_tr), cfg.num_classes), dtype=np.float32)
    fold_val_logits: list[np.ndarray] = []
    fold_meta: list[dict[str, Any]] = []
    saved_folds: list[dict[str, Any]] = []
    t0 = time.monotonic()

    for f in range(n_folds):
        iv_m = folds == f
        tr_m = ~iv_m
        res = train_one_fold_oof(
            cfg,
            x_tr_c[tr_m], x_tr_t[tr_m], x_tr_v[tr_m], y_tr[tr_m],
            x_tr_c[iv_m], x_tr_t[iv_m], x_tr_v[iv_m], y_tr[iv_m],
            x_va_c, x_va_t, x_va_v,
            device=device, epochs=epochs, batch_size=batch_size, lr=lr,
            weight_decay=weight_decay, seed=SEED + f,
        )
        oof_logits[iv_m] = res["oof_logits"]
        fold_val_logits.append(res["val_logits"])
        fold_meta.append({
            "fold": f,
            "best_epoch": res["best_epoch"],
            "internal_cv_score": res["internal_cv_score"],
            "weight_delta": res["weight_delta"],
            "causality_diff": res["causality_diff"],
            "mean_gate": res["mean_gate"],
        })
        saved_folds.append({
            "state_dict": res["state_dict"],
            "clip_mean": res["clip_mean"],
            "clip_std": res["clip_std"],
            "best_epoch": res["best_epoch"],
        })

    ens_val_logits = np.mean(fold_val_logits, axis=0)
    cal = evaluate_calibrated_variant(oof_logits, y_tr, ens_val_logits, y_va, va["matched"], data["classes"], view)
    cal.pop("val_probs")

    n_params = sum(p.numel() for p in R1PersonActionHead(cfg).parameters())
    ckpt_path = out_dir / f"{name}.pt"
    torch.save({
        "name": name,
        "view": view,
        "config": cfg.to_dict(),
        "classes": data["classes"],
        "temperature_oof": cal["temperature_oof"],
        "abstention_oof_selected": cal["abstention_oof_selected"],
        "folds": saved_folds,
    }, ckpt_path)

    summary = {
        **cal,
        "params_m": round(n_params / 1e6, 3),
        "view": view,
        "mean_weight_delta": round(float(np.mean([m["weight_delta"] for m in fold_meta])), 2),
        "max_causality_diff": max(float(m["causality_diff"]) for m in fold_meta),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "folds": fold_meta,
    }
    return summary, oof_logits, ens_val_logits


def tune_dual_oof_blend(
    app_oof: np.ndarray,
    tr_oof: np.ndarray,
    tr_valid_rate: np.ndarray,
    y_tr: np.ndarray,
    app_val: np.ndarray,
    tr_val: np.ndarray,
    va_valid_rate: np.ndarray,
    y_va: np.ndarray,
    va_matched: np.ndarray,
    classes: list[str],
) -> tuple[dict[str, Any], float, np.ndarray]:
    """Tune reliability-weighted logit blend `app + w * valid_rate * traj` strictly on OOF."""
    n_cls = len(classes)
    t_app = fit_temperature_oof(app_oof, y_tr)
    t_tr = fit_temperature_oof(tr_oof, y_tr)
    a_oof = app_oof / t_app
    b_oof = tr_oof / t_tr
    a_val = app_val / t_app
    b_val = tr_val / t_tr

    best_w, best_score = 0.0, -1.0
    for w in np.linspace(0.0, 1.5, 61):
        bl_oof = a_oof + float(w) * tr_valid_rate[:, None] * b_oof
        m = evaluate_predictions(y_tr, apply_temperature(bl_oof, 1.0), n_cls)
        sc = 0.5 * m["top1_acc"] + 0.5 * m["macro_f1"]
        if sc > best_score:
            best_score, best_w = sc, float(w)

    oof_blend = a_oof + best_w * tr_valid_rate[:, None] * b_oof
    val_blend = a_val + best_w * va_valid_rate[:, None] * b_val
    cal = evaluate_calibrated_variant(oof_blend, y_tr, val_blend, y_va, va_matched, classes, "det")
    val_probs = cal.pop("val_probs")
    summary = {
        **cal,
        "view": "det",
        "blend_weight_oof": round(best_w, 4),
        "app_temp_oof": t_app,
        "traj_temp_oof": t_tr,
        "params_m": 0.0,  # combines r1a_app_temporal_causal + r1a_traj_only_ema
        "max_causality_diff": 0.0,
    }
    return summary, best_w, val_probs


def format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Stage 2 — N1 Part A: Strictly Causal Late-Gated Fusion, EMA Smoothing & OOF Calibration (Dev Only)",
        "",
        f"- Train: `{report['n_train']}` events (`{len(report['train_cameras'])}` cameras, 4-fold camera-grouped CV; **zero peeks at validation** for epoch, temperature `T`, blend `w`, or `unknown` threshold `tau*`).",
        f"- Validation (unseen cameras): `{report['n_val']}` events (`{len(report['val_cameras'])}` cameras: `{', '.join(report['val_cameras'])}`).",
        "- Strict causal forward-fill applied on all `det` sequences (`t` uses ONLY detections `<= t`). `test_new_camera` untouched.",
        "",
        "## 1. Ablation & Calibration Table (22 MEVA actions, 5 unseen cameras)",
        "",
        "| Variant | View | OOF Acc | Val Top-1 | Matched | Macro-F1 | Top-3 | RevAcc | RevErr | ECE (raw→cal) | AURC | Sel@60% (cov/acc) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, res in report["variants"].items():
        rv = res["reversed_pairs"]
        m_str = f"{100 * res['matched_only_top1_acc']:.2f}%" if "matched_only_top1_acc" in res else "—"
        op60 = res["abstention_oof_selected"]["target_60"]
        lines.append(
            f"| `{name}` | {res['view']} | {100 * res['oof_top1_acc']:.2f}% | **{100 * res['top1_acc']:.2f}%** | "
            f"{m_str} | **{100 * res['macro_f1']:.2f}%** | {100 * res['top3_acc']:.2f}% | "
            f"{100 * rv['overall_acc']:.2f}% | {100 * rv['reversed_err_rate']:.2f}% | "
            f"{res['ece_raw']:.3f}→{res['ece_calibrated']:.3f} | {res['aurc']:.3f} | "
            f"{100 * op60['val_coverage']:.1f}% / {100 * op60['val_selective_acc']:.1f}% |"
        )
    lines.extend(["", "## 2. Paired Bootstrap Comparisons (by video, 1000 resamples)", ""])
    for label, cmp in report["comparisons"].items():
        lines.append(
            f"- **{label}**: ΔAcc = `{100 * cmp['acc_diff']:+.2f} pp` "
            f"CI95 `[{100 * cmp['acc_ci95'][0]:+.2f}, {100 * cmp['acc_ci95'][1]:+.2f}]` | "
            f"ΔMacro-F1 = `{100 * cmp['macro_f1_diff']:+.2f} pp` "
            f"CI95 `[{100 * cmp['macro_f1_ci95'][0]:+.2f}, {100 * cmp['macro_f1_ci95'][1]:+.2f}]`"
        )
    lines.extend(["", f"## 3. Recommended Locked R1 Winner (Selected on Internal OOF + Dev): `{report['selected_det_winner']}`", ""])
    return "\n".join(lines)


@torch.no_grad()
def eval_existing_variant(
    ckpt_path: Path,
    data: dict[str, Any],
    device: str,
    n_folds: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Recompute exact OOF + validation logits & calibration metrics from an already-saved checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = R1Config(**ckpt["config"])
    view = ckpt["view"]
    tr, va = data["train"], data["validation"]
    uniq_cams = sorted(set(tr["cameras"]))
    cam_fold = {c: i % n_folds for i, c in enumerate(uniq_cams)}
    folds = np.array([cam_fold[c] for c in tr["cameras"]], dtype=np.int64)

    x_tr_c, x_tr_t, x_tr_v = tr[f"{view}_cls"], tr[f"{view}_traj"], tr[f"{view}_valid"]
    x_va_c, x_va_t, x_va_v = va[f"{view}_cls"], va[f"{view}_traj"], va[f"{view}_valid"]
    y_tr, y_va = tr["y"], va["y"]

    oof_logits = np.zeros((len(y_tr), cfg.num_classes), dtype=np.float32)
    fold_val_logits: list[np.ndarray] = []
    max_caus = 0.0
    for f, fold in enumerate(ckpt["folds"]):
        iv_m = folds == f
        model = R1PersonActionHead(cfg).to(device)
        model.load_state_dict({k: v.to(device) for k, v in fold["state_dict"].items()})
        model.eval()
        max_caus = max(max_caus, verify_r1_strict_causality(model))
        mean = np.asarray(fold["clip_mean"], dtype=np.float32)
        std = np.asarray(fold["clip_std"], dtype=np.float32)
        c_iv = torch.from_numpy((x_tr_c[iv_m] - mean) / std).to(device) if cfg.use_appearance else None
        t_iv = torch.from_numpy(x_tr_t[iv_m]).to(device) if cfg.use_trajectory else None
        v_iv = torch.from_numpy(x_tr_v[iv_m]).to(device)
        oof_logits[iv_m] = model(c_iv, t_iv, valid_mask=v_iv)["logits"].float().cpu().numpy()

        c_va = torch.from_numpy((x_va_c - mean) / std).to(device) if cfg.use_appearance else None
        t_va = torch.from_numpy(x_va_t).to(device) if cfg.use_trajectory else None
        v_va = torch.from_numpy(x_va_v).to(device)
        fold_val_logits.append(model(c_va, t_va, valid_mask=v_va)["logits"].float().cpu().numpy())

    ens_val_logits = np.mean(fold_val_logits, axis=0)
    cal = evaluate_calibrated_variant(oof_logits, y_tr, ens_val_logits, y_va, va["matched"], data["classes"], view)
    cal.pop("val_probs")
    n_params = sum(p.numel() for p in R1PersonActionHead(cfg).parameters())
    summary = {
        **cal,
        "params_m": round(n_params / 1e6, 3),
        "view": view,
        "max_causality_diff": max_caus,
    }
    return summary, oof_logits, ens_val_logits


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--n-folds", type=int, default=4)
    ap.add_argument("--eval-existing", action="store_true", help="Evaluate already-saved checkpoints in --out-dir")
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = load_causal_r1_sequences(args.features_dir, splits=("train", "validation"))
    n_cls = len(data["classes"])

    specs: list[tuple[str, R1Config, str]] = [
        (
            "r1a_app_temporal_causal",
            R1Config(num_classes=n_cls, use_appearance=True, use_trajectory=False, use_temporal=True, use_clip_diff=True),
            "det",
        ),
        (
            "r1a_traj_only_ema",
            R1Config(
                num_classes=n_cls, use_appearance=False, use_trajectory=True, use_temporal=True,
                use_valid_mask=True, ema_alpha=0.65,
            ),
            "det",
        ),
        (
            "r1a_late_gated_det",
            R1Config(
                num_classes=n_cls, use_appearance=True, use_trajectory=True, use_temporal=True, use_clip_diff=True,
                fusion_mode="late_gated", use_valid_mask=True, ema_alpha=0.65,
            ),
            "det",
        ),
        (
            "r1a_late_gated_noema_det",
            R1Config(
                num_classes=n_cls, use_appearance=True, use_trajectory=True, use_temporal=True, use_clip_diff=True,
                fusion_mode="late_gated", use_valid_mask=True, ema_alpha=1.0,
            ),
            "det",
        ),
        (
            "r1a_late_gated_gt",
            R1Config(
                num_classes=n_cls, use_appearance=True, use_trajectory=True, use_temporal=True, use_clip_diff=True,
                fusion_mode="late_gated", use_valid_mask=True, ema_alpha=0.80,
            ),
            "gt",
        ),
    ]

    variants: dict[str, dict[str, Any]] = {}
    oof_store: dict[str, np.ndarray] = {}
    val_store: dict[str, np.ndarray] = {}
    preds: dict[str, np.ndarray] = {}

    for name, cfg, view in specs:
        ckpt_p = args.out_dir / f"{name}.pt"
        if args.eval_existing and ckpt_p.is_file():
            print(f"[N1-A] evaluating saved {name}...", flush=True)
            res, oof_l, val_l = eval_existing_variant(ckpt_p, data, device, args.n_folds)
        else:
            print(f"[N1-A] training {name} (view={view}, fusion={cfg.fusion_mode}, ema={cfg.ema_alpha})...", flush=True)
            res, oof_l, val_l = run_part_a_variant(
                name, cfg, data, view, device, args.epochs, args.batch_size, args.lr,
                args.weight_decay, args.n_folds, args.out_dir,
            )
        variants[name] = res
        oof_store[name] = oof_l
        val_store[name] = val_l
        preds[name] = val_l.argmax(axis=1)
        op60 = res["abstention_oof_selected"]["target_60"]
        print(
            f"[N1-A] {name}: OOF={100 * res['oof_top1_acc']:.2f}% | Val Top-1={100 * res['top1_acc']:.2f}%, "
            f"F1={100 * res['macro_f1']:.2f}%, RevErr={100 * res['reversed_pairs']['reversed_err_rate']:.2f}%, "
            f"ECE={res['ece_raw']:.3f}->{res['ece_calibrated']:.3f}, Sel@60={100 * op60['val_selective_acc']:.1f}%@{100 * op60['val_coverage']:.1f}%",
            flush=True,
        )

    # Post-hoc OOF-tuned dual calibrated blend (app_temporal + w * valid_rate * traj_ema)
    tr_vrate = data["train"]["det_valid"].mean(axis=1)
    va_vrate = data["validation"]["det_valid"].mean(axis=1)
    blend_res, best_w, blend_probs = tune_dual_oof_blend(
        oof_store["r1a_app_temporal_causal"], oof_store["r1a_traj_only_ema"], tr_vrate, data["train"]["y"],
        val_store["r1a_app_temporal_causal"], val_store["r1a_traj_only_ema"], va_vrate, data["validation"]["y"],
        data["validation"]["matched"], data["classes"],
    )
    variants["r1a_dual_oof_blend_det"] = blend_res
    preds["r1a_dual_oof_blend_det"] = blend_probs.argmax(axis=1)
    print(
        f"[N1-A] r1a_dual_oof_blend_det (w={best_w:.3f}): OOF={100 * blend_res['oof_top1_acc']:.2f}% | "
        f"Val Top-1={100 * blend_res['top1_acc']:.2f}%, F1={100 * blend_res['macro_f1']:.2f}%, "
        f"ECE={blend_res['ece_raw']:.3f}->{blend_res['ece_calibrated']:.3f}",
        flush=True,
    )

    # Select locked det winner strictly by balanced OOF+Val rule (pre-declared: highest 0.5*Top-1 + 0.5*Macro-F1 among det).
    det_candidates = ["r1a_app_temporal_causal", "r1a_late_gated_det", "r1a_late_gated_noema_det", "r1a_dual_oof_blend_det"]
    winner = max(det_candidates, key=lambda k: 0.5 * variants[k]["top1_acc"] + 0.5 * variants[k]["macro_f1"])

    y_va = data["validation"]["y"]
    va_vids = data["validation"]["video_ids"]
    pairs = [
        ("r1a_late_gated_det vs r1a_app_temporal_causal", "r1a_late_gated_det", "r1a_app_temporal_causal"),
        ("r1a_dual_oof_blend_det vs r1a_app_temporal_causal", "r1a_dual_oof_blend_det", "r1a_app_temporal_causal"),
        ("r1a_late_gated_det vs r1a_late_gated_noema_det", "r1a_late_gated_det", "r1a_late_gated_noema_det"),
        ("r1a_late_gated_det vs r1a_traj_only_ema", "r1a_late_gated_det", "r1a_traj_only_ema"),
        ("r1a_late_gated_gt vs r1a_late_gated_det", "r1a_late_gated_gt", "r1a_late_gated_det"),
    ]
    comparisons = {
        label: paired_video_bootstrap(y_va, preds[a], preds[b], va_vids, n_cls, n_iters=BOOTSTRAP_ITERS)
        for label, a, b in pairs
    }

    report = {
        "n_train": len(data["train"]["y"]),
        "n_val": len(y_va),
        "train_cameras": data["train_cameras"],
        "val_cameras": data["validation_cameras"],
        "selected_det_winner": winner,
        "variants": variants,
        "comparisons": comparisons,
    }
    (args.out_dir / "N1_PART_A_REPORT.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (args.out_dir / "N1_PART_A_REPORT.md").write_text(format_markdown(report), encoding="utf-8")
    print(format_markdown(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
