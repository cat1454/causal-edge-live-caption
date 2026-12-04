"""Stage 2 N2: Train & ablate causal R2 (person–object interaction) and R3 (carry/item attributes) on MEVA dev.

Zero-leakage protocol:
  - Uses ONLY `train` (14 cameras) and `validation` (5 unseen cameras); `test_new_camera` is NEVER touched.
  - Strict `causal_forward_fill_det` on all `det` sequences (`t` uses ONLY detections `<= t`).
  - Every self-trained head uses a 4-fold camera-grouped CV ensemble strictly inside `train`, selecting
    epochs, temperature `T`, and `unknown`/F1 thresholds ONLY on internal OOF (zero peeks at `validation`).
  - Benchmarks R2 against `{majority, spatial_geometry_rule, zeroshot_clip_object, probe_det_crop, r2_static_mlp}`
    and R3 Carry against `{zeroshot_clip_carry, probe_det_crop_carry, r3_static_mlp}` with paired video
    bootstrap CI95 (1,000 resamples).

  python -m scripts.train_pt_n2_r2_r3 --features-dir D:/datasets/meva_n0_clip_dfine --out-dir output/pt_n2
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

from online_lvc_pt.infra.clip_encoder import CLIP_L14
from online_lvc_pt.r1_model import (
    apply_temperature,
    causal_forward_fill_det,
    compute_ece,
    fit_temperature_oof,
    risk_coverage_summary,
    select_abstention_threshold_oof,
)
from online_lvc_pt.r2_interaction import (
    R2_CLIP_PROMPTS,
    R2_INTERACTION_CLASSES,
    R2Config,
    R2ObjectInteractionHead,
    map_meva_label_to_r2,
    spatial_trajectory_rule_predict,
)
from online_lvc_pt.r3_attributes import (
    R3_CARRY_ATTRS,
    R3_CARRY_CLIP_PROMPTS,
    R3CarryAttributeHead,
    R3CarryConfig,
    auroc_binary,
    average_precision_binary,
    best_f1_threshold_oof,
    f1_at_threshold,
    meva_label_to_r3_carry_vector,
)
from scripts.eval_pt_n0_meva_probe import (
    BOOTSTRAP_ITERS,
    SEED,
    evaluate_predictions,
    fit_l2_linear_probe,
    paired_video_bootstrap,
    tune_weight_decay_camera_cv,
    zero_shot_probs,
)
from scripts.train_pt_r1_meva import _standardize_clip_seq

DEFAULT_OUT = Path("output/pt_n2")


def load_n2_dataset(features_dir: Path) -> dict[str, Any]:
    """Load strictly causal MEVA `train` and `validation` tensors plus R2 (6-class) and R3 (4-attr) targets."""
    buckets: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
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
            det_proj = d["det_proj"].astype(np.float32)
            matched_ev = d["event_matched"].astype(bool)
            matched_fr = d["det_matched_frames"].astype(bool)
            det_cls, det_traj = causal_forward_fill_det(det_cls_raw, full_cls, det_traj_raw, matched_fr)
            for i, ev in enumerate(meta["events"]):
                lbl = ev["label"]
                buckets[sp].append({
                    "video_id": meta["video_id"],
                    "camera": meta["camera"],
                    "y_r2": map_meva_label_to_r2(lbl),
                    "y_r3": meva_label_to_r3_carry_vector(lbl),
                    "event_matched": bool(matched_ev[i]),
                    "det_valid": matched_fr[i].astype(np.float32),
                    "gt_valid": np.ones(matched_fr.shape[1], dtype=np.float32),
                    "det_cls": det_cls[i],
                    "gt_cls": gt_cls[i],
                    "det_traj": det_traj[i],
                    "gt_traj": gt_traj[i],
                    "det_proj": det_proj[i],
                })
    tr_cams = {r["camera"] for r in buckets["train"]}
    va_cams = {r["camera"] for r in buckets["validation"]}
    if tr_cams & va_cams:
        raise ValueError(f"Camera leakage between train and validation: {sorted(tr_cams & va_cams)}")

    def _pack(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "det_cls": np.stack([r["det_cls"] for r in rows], axis=0),
            "gt_cls": np.stack([r["gt_cls"] for r in rows], axis=0),
            "det_traj": np.stack([r["det_traj"] for r in rows], axis=0),
            "gt_traj": np.stack([r["gt_traj"] for r in rows], axis=0),
            "det_valid": np.stack([r["det_valid"] for r in rows], axis=0),
            "gt_valid": np.stack([r["gt_valid"] for r in rows], axis=0),
            "det_proj": np.stack([r["det_proj"] for r in rows], axis=0),
            "y_r2": np.array([r["y_r2"] for r in rows], dtype=np.int64),
            "y_r3": np.stack([r["y_r3"] for r in rows], axis=0).astype(np.float32),
            "matched": np.array([r["event_matched"] for r in rows], dtype=bool),
            "cameras": [r["camera"] for r in rows],
            "video_ids": [r["video_id"] for r in rows],
        }

    return {
        "train": _pack(buckets["train"]),
        "validation": _pack(buckets["validation"]),
        "train_cameras": sorted(tr_cams),
        "val_cameras": sorted(va_cams),
    }


@torch.no_grad()
def encode_clip_prompts(prompts: list[str], device: str) -> np.ndarray:
    from transformers import CLIPModel, CLIPTokenizer

    tok = CLIPTokenizer.from_pretrained(CLIP_L14.name, revision=CLIP_L14.revision)
    model = CLIPModel.from_pretrained(CLIP_L14.name, revision=CLIP_L14.revision).to(device).eval()
    inputs = tok(prompts, padding=True, truncation=True, return_tensors="pt").to(device)
    feats = model.text_projection(model.text_model(**inputs).pooler_output).float()
    feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return feats.cpu().numpy()


def verify_r2_causality(model: R2ObjectInteractionHead, t_len: int = 8) -> float:
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(0)
    c1 = torch.randn(2, t_len, model.cfg.clip_dim, generator=g).to(device)
    t1 = torch.rand(2, t_len, 8, generator=g).to(device) * 0.4 + 0.1
    t1[..., 2:4] = t1[..., 2:4].clamp(min=0.05)
    m1 = (torch.rand(2, t_len, generator=g) > 0.25).float().to(device)
    o1_in = torch.rand(2, t_len, model.cfg.obj_ctx_dim, generator=g).to(device) if model.cfg.obj_ctx_dim > 0 else None
    c2, t2, m2 = c1.clone(), t1.clone(), m1.clone()
    o2_in = o1_in.clone() if o1_in is not None else None
    cut = t_len // 2
    c2[:, cut:] = torch.randn(2, t_len - cut, model.cfg.clip_dim, generator=g).to(device) * 5.0
    t2[:, cut:] = torch.rand(2, t_len - cut, 8, generator=g).to(device) * 0.8 + 0.05
    m2[:, cut:] = 1.0 - m2[:, cut:]
    if o2_in is not None:
        o2_in[:, cut:] = torch.rand(2, t_len - cut, model.cfg.obj_ctx_dim, generator=g).to(device) * 4.0
    with torch.no_grad():
        y1 = model.forward_sequence(
            c1 if model.cfg.use_appearance else None,
            t1 if model.cfg.use_trajectory else None,
            valid_mask=m1, obj_ctx_seq=o1_in,
        )["logits"]
        y2 = model.forward_sequence(
            c2 if model.cfg.use_appearance else None,
            t2 if model.cfg.use_trajectory else None,
            valid_mask=m2, obj_ctx_seq=o2_in,
        )["logits"]
        diff = float((y1[:, :cut] - y2[:, :cut]).abs().max().item())
    model.train(was_training)
    if diff >= 1e-5:
        raise RuntimeError(f"R2 causality violation: {diff:.3e}")
    return diff


def verify_r3_causality(model: R3CarryAttributeHead, t_len: int = 8) -> float:
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(0)
    c1 = torch.randn(2, t_len, model.cfg.clip_dim, generator=g).to(device)
    c2 = c1.clone()
    cut = t_len // 2
    c2[:, cut:] = torch.randn(2, t_len - cut, model.cfg.clip_dim, generator=g).to(device) * 5.0
    with torch.no_grad():
        y1 = model.forward_sequence(c1)["logits"]
        y2 = model.forward_sequence(c2)["logits"]
        diff = float((y1[:, :cut] - y2[:, :cut]).abs().max().item())
    model.train(was_training)
    if diff >= 1e-5:
        raise RuntimeError(f"R3 causality violation: {diff:.3e}")
    return diff


def _camera_folds(cameras: list[str], n_folds: int) -> np.ndarray:
    uniq = sorted(set(cameras))
    c2f = {c: i % n_folds for i, c in enumerate(uniq)}
    return np.array([c2f[c] for c in cameras], dtype=np.int64)


def run_r2_variant(
    name: str,
    cfg: R2Config,
    data: dict[str, Any],
    view: str,
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    n_folds: int,
    out_dir: Path,
) -> tuple[dict[str, Any], np.ndarray]:
    tr, va = data["train"], data["validation"]
    folds = _camera_folds(tr["cameras"], n_folds)
    x_tr_c, x_tr_t, x_tr_v, y_tr = tr[f"{view}_cls"], tr[f"{view}_traj"], tr[f"{view}_valid"], tr["y_r2"]
    x_va_c, x_va_t, x_va_v, y_va = va[f"{view}_cls"], va[f"{view}_traj"], va[f"{view}_valid"], va["y_r2"]

    oof_logits = np.zeros((len(y_tr), cfg.num_classes), dtype=np.float32)
    fold_val_logits: list[np.ndarray] = []
    saved_folds: list[dict[str, Any]] = []
    deltas: list[float] = []
    max_caus = 0.0
    t0 = time.monotonic()

    for f in range(n_folds):
        iv_m = folds == f
        tr_m = ~iv_m
        torch.manual_seed(SEED + f)
        np.random.seed(SEED + f)
        c_tr_s, c_iv_s = _standardize_clip_seq(x_tr_c[tr_m], x_tr_c[iv_m])
        _, c_va_s = _standardize_clip_seq(x_tr_c[tr_m], x_va_c)

        model = R2ObjectInteractionHead(cfg).to(device)
        init_w = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        ce = nn.CrossEntropyLoss(label_smoothing=0.08)

        tc_tr = torch.from_numpy(c_tr_s).to(device)
        tt_tr = torch.from_numpy(x_tr_t[tr_m]).to(device)
        tv_tr = torch.from_numpy(x_tr_v[tr_m]).to(device)
        ty_tr = torch.from_numpy(y_tr[tr_m]).to(device)
        tc_iv = torch.from_numpy(c_iv_s).to(device)
        tt_iv = torch.from_numpy(x_tr_t[iv_m]).to(device)
        tv_iv = torch.from_numpy(x_tr_v[iv_m]).to(device)
        tc_va = torch.from_numpy(c_va_s).to(device)
        tt_va = torch.from_numpy(x_va_t).to(device)
        tv_va = torch.from_numpy(x_va_v).to(device)

        best_sc, best_ep, best_st = -1.0, 1, None
        gen = torch.Generator(device=device).manual_seed(SEED + f)
        n_tr = len(ty_tr)
        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_tr, generator=gen, device=device)
            for s in range(0, n_tr, batch_size):
                idx = perm[s:s + batch_size]
                cb, tb, vb, yb = tc_tr[idx], tt_tr[idx], tv_tr[idx], ty_tr[idx]
                if cfg.use_appearance:
                    cb = cb + 0.05 * torch.randn_like(cb)
                out = model(cb if cfg.use_appearance else None, tb if cfg.use_trajectory else None, valid_mask=vb)
                loss = ce(out["logits"].float(), yb)
                if cfg.use_appearance and cfg.use_trajectory:
                    loss = loss + 0.5 * ce(out["logits_app"].float(), yb) + 0.3 * ce(out["logits_tr"].float(), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                iv_lg = model(tc_iv if cfg.use_appearance else None, tt_iv if cfg.use_trajectory else None, valid_mask=tv_iv)["logits"].float()
                iv_pr = F.softmax(iv_lg, dim=-1).cpu().numpy()
            m_iv = evaluate_predictions(y_tr[iv_m], iv_pr, cfg.num_classes)
            sc = 0.5 * m_iv["top1_acc"] + 0.5 * m_iv["macro_f1"]
            if sc > best_sc:
                best_sc, best_ep = sc, ep
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_st is not None
        model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        model.eval()
        deltas.append(sum(float((v.detach().float() - init_w[k].float()).norm().item()) for k, v in model.state_dict().items() if k in init_w))
        max_caus = max(max_caus, verify_r2_causality(model))
        with torch.no_grad():
            oof_logits[iv_m] = model(tc_iv if cfg.use_appearance else None, tt_iv if cfg.use_trajectory else None, valid_mask=tv_iv)["logits"].float().cpu().numpy()
            fold_val_logits.append(model(tc_va if cfg.use_appearance else None, tt_va if cfg.use_trajectory else None, valid_mask=tv_va)["logits"].float().cpu().numpy())
        saved_folds.append({
            "state_dict": best_st,
            "clip_mean": x_tr_c[tr_m].mean(axis=(0, 1), keepdims=True).astype(np.float32),
            "clip_std": np.where(x_tr_c[tr_m].std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, x_tr_c[tr_m].std(axis=(0, 1), keepdims=True)).astype(np.float32),
            "best_epoch": best_ep,
        })

    ens_val = np.mean(fold_val_logits, axis=0)
    temp = fit_temperature_oof(oof_logits, y_tr)
    oof_probs = apply_temperature(oof_logits, temp)
    val_probs = apply_temperature(ens_val, temp)
    metrics = evaluate_predictions(y_va, val_probs, cfg.num_classes)
    if view == "det" and bool(va["matched"].any()):
        metrics["matched_only_top1_acc"] = evaluate_predictions(y_va[va["matched"]], val_probs[va["matched"]], cfg.num_classes)["top1_acc"]
    rc = risk_coverage_summary(y_va, val_probs)
    sel75 = select_abstention_threshold_oof(oof_probs, y_tr, target_selective_acc=0.75, min_coverage=0.25)
    tau = sel75["threshold"]
    keep = val_probs.max(axis=1) >= tau
    val_corr = (val_probs.argmax(axis=1) == y_va).astype(np.float64)

    n_params = sum(p.numel() for p in R2ObjectInteractionHead(cfg).parameters())
    torch.save({
        "name": name, "view": view, "config": cfg.to_dict(), "classes": list(R2_INTERACTION_CLASSES),
        "temperature_oof": temp, "abstention_target_75": sel75, "folds": saved_folds,
    }, out_dir / f"{name}.pt")

    summary = {
        **metrics,
        "oof_top1_acc": evaluate_predictions(y_tr, oof_probs, cfg.num_classes)["top1_acc"],
        "temperature_oof": temp,
        "ece_raw": compute_ece(y_va, apply_temperature(ens_val, 1.0)),
        "ece_calibrated": rc["ece"],
        "aurc": rc["aurc"],
        "abstention_target_75": {
            **sel75,
            "val_coverage": round(float(keep.mean()), 4),
            "val_selective_acc": round(float(val_corr[keep].mean()), 4) if keep.any() else 0.0,
        },
        "params_m": round(n_params / 1e6, 3),
        "view": view,
        "mean_weight_delta": round(float(np.mean(deltas)), 2),
        "max_causality_diff": max_caus,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    return summary, val_probs.argmax(axis=1)


def evaluate_multilabel_r3(
    y_true: np.ndarray,
    scores: np.ndarray,
    thresholds: list[float],
) -> dict[str, Any]:
    per_attr: dict[str, dict[str, float]] = {}
    aps, aucs, f1s = [], [], []
    for k, attr in enumerate(R3_CARRY_ATTRS):
        ap = average_precision_binary(y_true[:, k], scores[:, k])
        auc = auroc_binary(y_true[:, k], scores[:, k])
        f1 = f1_at_threshold(y_true[:, k], scores[:, k], thresholds[k])
        per_attr[attr] = {"ap": ap, "auroc": auc, "f1": f1, "threshold_oof": thresholds[k], "n_pos": int((y_true[:, k] > 0.5).sum())}
        if (y_true[:, k] > 0.5).any():
            aps.append(ap)
            aucs.append(auc)
            f1s.append(f1)
    return {
        "macro_ap": round(float(np.mean(aps)), 4),
        "macro_auroc": round(float(np.mean(aucs)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_attr": per_attr,
    }


def paired_video_bootstrap_r3(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    thresh_a: list[float],
    scores_b: np.ndarray,
    thresh_b: list[float],
    video_ids: list[str],
    n_iters: int = BOOTSTRAP_ITERS,
) -> dict[str, Any]:
    by_vid: dict[str, list[int]] = {}
    for i, v in enumerate(video_ids):
        by_vid.setdefault(v, []).append(i)
    groups = [np.array(idxs, dtype=np.int64) for idxs in by_vid.values()]
    rng = np.random.default_rng(SEED)
    ap_diffs = np.empty(n_iters, dtype=np.float64)
    f1_diffs = np.empty(n_iters, dtype=np.float64)
    for k in range(n_iters):
        pick = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[g] for g in pick])
        ma = evaluate_multilabel_r3(y_true[idx], scores_a[idx], thresh_a)
        mb = evaluate_multilabel_r3(y_true[idx], scores_b[idx], thresh_b)
        ap_diffs[k] = ma["macro_ap"] - mb["macro_ap"]
        f1_diffs[k] = ma["macro_f1"] - mb["macro_f1"]
    obs_a = evaluate_multilabel_r3(y_true, scores_a, thresh_a)
    obs_b = evaluate_multilabel_r3(y_true, scores_b, thresh_b)
    return {
        "macro_ap_diff": round(obs_a["macro_ap"] - obs_b["macro_ap"], 4),
        "macro_ap_ci95": [round(float(np.percentile(ap_diffs, 2.5)), 4), round(float(np.percentile(ap_diffs, 97.5)), 4)],
        "macro_f1_diff": round(obs_a["macro_f1"] - obs_b["macro_f1"], 4),
        "macro_f1_ci95": [round(float(np.percentile(f1_diffs, 2.5)), 4), round(float(np.percentile(f1_diffs, 97.5)), 4)],
    }


def run_r3_variant(
    name: str,
    cfg: R3CarryConfig,
    data: dict[str, Any],
    view: str,
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    n_folds: int,
    out_dir: Path,
) -> tuple[dict[str, Any], np.ndarray, list[float]]:
    tr, va = data["train"], data["validation"]
    folds = _camera_folds(tr["cameras"], n_folds)
    x_tr_c, y_tr = tr[f"{view}_cls"], tr["y_r3"]
    x_va_c, y_va = va[f"{view}_cls"], va["y_r3"]

    oof_probs = np.zeros_like(y_tr)
    fold_val_probs: list[np.ndarray] = []
    saved_folds: list[dict[str, Any]] = []
    deltas: list[float] = []
    max_caus = 0.0
    t0 = time.monotonic()

    for f in range(n_folds):
        iv_m = folds == f
        tr_m = ~iv_m
        torch.manual_seed(SEED + f)
        np.random.seed(SEED + f)
        c_tr_s, c_iv_s = _standardize_clip_seq(x_tr_c[tr_m], x_tr_c[iv_m])
        _, c_va_s = _standardize_clip_seq(x_tr_c[tr_m], x_va_c)

        model = R3CarryAttributeHead(cfg).to(device)
        init_w = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        # Mild damped positive weighting for rare carry attributes (like bicycle/phone)
        pos_cnt = np.maximum(y_tr[tr_m].sum(axis=0), 1.0)
        neg_cnt = np.maximum(len(y_tr[tr_m]) - pos_cnt, 1.0)
        pos_w = torch.tensor(np.sqrt(neg_cnt / pos_cnt), dtype=torch.float32, device=device)
        bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)

        tc_tr = torch.from_numpy(c_tr_s).to(device)
        ty_tr = torch.from_numpy(y_tr[tr_m]).to(device)
        tc_iv = torch.from_numpy(c_iv_s).to(device)
        tc_va = torch.from_numpy(c_va_s).to(device)

        best_sc, best_ep, best_st = -1.0, 1, None
        gen = torch.Generator(device=device).manual_seed(SEED + f)
        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(ty_tr), generator=gen, device=device)
            for s in range(0, len(ty_tr), batch_size):
                idx = perm[s:s + batch_size]
                cb = tc_tr[idx] + 0.05 * torch.randn_like(tc_tr[idx])
                yb = ty_tr[idx]
                loss = bce(model(cb)["logits"].float(), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                iv_pr = torch.sigmoid(model(tc_iv)["logits"].float()).cpu().numpy()
            sc = float(np.mean([average_precision_binary(y_tr[iv_m, k], iv_pr[:, k]) for k in range(cfg.num_attrs) if (y_tr[iv_m, k] > 0.5).any()]))
            if sc > best_sc:
                best_sc, best_ep = sc, ep
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_st is not None
        model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        model.eval()
        deltas.append(sum(float((v.detach().float() - init_w[k].float()).norm().item()) for k, v in model.state_dict().items() if k in init_w))
        max_caus = max(max_caus, verify_r3_causality(model))
        with torch.no_grad():
            oof_probs[iv_m] = torch.sigmoid(model(tc_iv)["logits"].float()).cpu().numpy()
            fold_val_probs.append(torch.sigmoid(model(tc_va)["logits"].float()).cpu().numpy())
        saved_folds.append({
            "state_dict": best_st,
            "clip_mean": x_tr_c[tr_m].mean(axis=(0, 1), keepdims=True).astype(np.float32),
            "clip_std": np.where(x_tr_c[tr_m].std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, x_tr_c[tr_m].std(axis=(0, 1), keepdims=True)).astype(np.float32),
            "best_epoch": best_ep,
        })

    ens_val = np.mean(fold_val_probs, axis=0)
    thresholds = [best_f1_threshold_oof(y_tr[:, k], oof_probs[:, k])[0] for k in range(cfg.num_attrs)]
    val_eval = evaluate_multilabel_r3(y_va, ens_val, thresholds)
    n_params = sum(p.numel() for p in R3CarryAttributeHead(cfg).parameters())
    torch.save({
        "name": name, "view": view, "config": cfg.to_dict(), "attrs": list(R3_CARRY_ATTRS),
        "thresholds_oof": thresholds, "folds": saved_folds,
    }, out_dir / f"{name}.pt")

    summary = {
        **val_eval,
        "params_m": round(n_params / 1e6, 3),
        "view": view,
        "mean_weight_delta": round(float(np.mean(deltas)), 2),
        "max_causality_diff": max_caus,
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    return summary, ens_val, thresholds


def format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Stage 2 — N2: Causal R2 (Person–Object Interaction) & R3 (Carry/Item Attributes) on MEVA Dev",
        "",
        f"- Train: `{report['n_train']}` events (`{len(report['train_cameras'])}` cameras, 4-fold camera-grouped CV; **zero peeks at validation**).",
        f"- Validation (unseen cameras): `{report['n_val']}` events (`{len(report['val_cameras'])}` cameras: `{', '.join(report['val_cameras'])}`).",
        "- Strict causal forward-fill on all `det` sequences; `test_new_camera` untouched.",
        "",
        "## 1. R2 Person–Object Interaction (6 surveillance object classes, unseen cameras)",
        "",
        "| Method | View | Top-1 Acc | Matched | Macro-F1 | Top-3 | ECE (cal) | AURC | Sel@75% (cov / acc) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in report["r2_methods"].items():
        ms = f"{100 * m['matched_only_top1_acc']:.2f}%" if "matched_only_top1_acc" in m else "—"
        ece = f"{m['ece_calibrated']:.3f}" if "ece_calibrated" in m else "—"
        aurc = f"{m['aurc']:.3f}" if "aurc" in m else "—"
        sel = (
            f"{100 * m['abstention_target_75']['val_coverage']:.1f}% / {100 * m['abstention_target_75']['val_selective_acc']:.1f}%"
            if "abstention_target_75" in m else "—"
        )
        lines.append(
            f"| `{name}` | {m.get('view', 'det')} | **{100 * m['top1_acc']:.2f}%** | {ms} | "
            f"**{100 * m['macro_f1']:.2f}%** | {100 * m['top3_acc']:.2f}% | {ece} | {aurc} | {sel} |"
        )
    lines.extend(["", "### R2 Paired Video Bootstrap CI95 (1000 resamples)", ""])
    for label, cmp in report["r2_comparisons"].items():
        lines.append(
            f"- **{label}**: ΔAcc = `{100 * cmp['acc_diff']:+.2f} pp` CI95 `[{100 * cmp['acc_ci95'][0]:+.2f}, {100 * cmp['acc_ci95'][1]:+.2f}]` | "
            f"ΔMacro-F1 = `{100 * cmp['macro_f1_diff']:+.2f} pp` CI95 `[{100 * cmp['macro_f1_ci95'][0]:+.2f}, {100 * cmp['macro_f1_ci95'][1]:+.2f}]`"
        )

    lines.extend([
        "",
        "## 2. R3 Carry / Held-Item Attributes (4 binary privacy-safe attributes, unseen cameras)",
        "",
        "| Method | View | Macro-AP | Macro-AUROC | Macro-F1 | carrying_obj AP | phone AP | vehicle AP | bicycle AP |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, m in report["r3_methods"].items():
        pa = m["per_attr"]
        lines.append(
            f"| `{name}` | {m.get('view', 'det')} | **{100 * m['macro_ap']:.2f}%** | **{100 * m['macro_auroc']:.2f}%** | "
            f"**{100 * m['macro_f1']:.2f}%** | {100 * pa['carrying_or_holding_object']['ap']:.1f}% | "
            f"{100 * pa['holding_phone']['ap']:.1f}% | {100 * pa['interacting_with_vehicle']['ap']:.1f}% | "
            f"{100 * pa['with_bicycle']['ap']:.1f}% |"
        )
    lines.extend(["", "### R3 Paired Video Bootstrap CI95 (1000 resamples)", ""])
    for label, cmp in report["r3_comparisons"].items():
        lines.append(
            f"- **{label}**: ΔMacro-AP = `{100 * cmp['macro_ap_diff']:+.2f} pp` CI95 `[{100 * cmp['macro_ap_ci95'][0]:+.2f}, {100 * cmp['macro_ap_ci95'][1]:+.2f}]` | "
            f"ΔMacro-F1 = `{100 * cmp['macro_f1_diff']:+.2f} pp` CI95 `[{100 * cmp['macro_f1_ci95'][0]:+.2f}, {100 * cmp['macro_f1_ci95'][1]:+.2f}]`"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--n-folds", type=int, default=4)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = load_n2_dataset(args.features_dir)
    tr, va = data["train"], data["validation"]
    n_r2 = len(R2_INTERACTION_CLASSES)
    y_tr_r2, y_va_r2 = tr["y_r2"], va["y_r2"]
    va_vids = va["video_ids"]

    # ── R2 Baselines ──
    r2_methods: dict[str, dict[str, Any]] = {}
    r2_preds: dict[str, np.ndarray] = {}

    maj_cls = int(np.bincount(y_tr_r2, minlength=n_r2).argmax())
    maj_p = np.zeros((len(y_va_r2), n_r2), dtype=np.float32)
    maj_p[:, maj_cls] = 1.0
    r2_methods["majority_baseline"] = {**evaluate_predictions(y_va_r2, maj_p, n_r2), "view": "—"}
    r2_preds["majority_baseline"] = maj_p.argmax(axis=1)

    rule_p = spatial_trajectory_rule_predict(va["det_traj"])
    r2_methods["spatial_geometry_rule"] = {**evaluate_predictions(y_va_r2, rule_p, n_r2), "view": "det"}
    r2_preds["spatial_geometry_rule"] = rule_p.argmax(axis=1)

    r2_text = encode_clip_prompts([R2_CLIP_PROMPTS[c] for c in R2_INTERACTION_CLASSES], device=device)
    zs_r2_p = zero_shot_probs(va["det_proj"], r2_text)
    r2_methods["zeroshot_clip_object"] = {
        **evaluate_predictions(y_va_r2, zs_r2_p, n_r2),
        "ece_calibrated": compute_ece(y_va_r2, zs_r2_p),
        "aurc": risk_coverage_summary(y_va_r2, zs_r2_p)["aurc"],
        "view": "det",
    }
    r2_preds["zeroshot_clip_object"] = zs_r2_p.argmax(axis=1)

    tr_mean_det = tr["det_cls"].mean(axis=1)
    va_mean_det = va["det_cls"].mean(axis=1)
    wd_r2 = tune_weight_decay_camera_cv(tr_mean_det, y_tr_r2, tr["cameras"], n_r2, device=device)
    pr_r2_p, _ = fit_l2_linear_probe(tr_mean_det, y_tr_r2, va_mean_det, n_r2, weight_decay=wd_r2, device=device)
    r2_methods["probe_det_crop"] = {
        **evaluate_predictions(y_va_r2, pr_r2_p, n_r2),
        "matched_only_top1_acc": evaluate_predictions(y_va_r2[va["matched"]], pr_r2_p[va["matched"]], n_r2)["top1_acc"],
        "weight_decay": wd_r2,
        "view": "det",
    }
    r2_preds["probe_det_crop"] = pr_r2_p.argmax(axis=1)

    # ── Self-Trained Causal R2 Variants ──
    r2_specs = [
        ("r2_static_mlp_det", R2Config(use_appearance=True, use_trajectory=False, use_temporal=False, use_clip_diff=False), "det"),
        ("r2_app_temporal_det", R2Config(use_appearance=True, use_trajectory=False, use_temporal=True, use_clip_diff=True), "det"),
        ("r2_late_gated_det", R2Config(use_appearance=True, use_trajectory=True, use_temporal=True, use_clip_diff=True, use_valid_mask=True, ema_alpha=1.0), "det"),
        ("r2_late_gated_gt", R2Config(use_appearance=True, use_trajectory=True, use_temporal=True, use_clip_diff=True, use_valid_mask=True, ema_alpha=1.0), "gt"),
    ]
    for name, cfg, view in r2_specs:
        print(f"[N2-R2] training {name}...", flush=True)
        res, pred = run_r2_variant(name, cfg, data, view, device, args.epochs, args.batch_size, args.lr, args.weight_decay, args.n_folds, args.out_dir)
        r2_methods[name] = res
        r2_preds[name] = pred
        print(f"[N2-R2] {name}: Top-1={100 * res['top1_acc']:.2f}%, F1={100 * res['macro_f1']:.2f}%, ECE={res['ece_calibrated']:.3f} ({res['elapsed_sec']}s)", flush=True)

    r2_cmp_pairs = [
        ("r2_late_gated_det vs spatial_geometry_rule", "r2_late_gated_det", "spatial_geometry_rule"),
        ("r2_late_gated_det vs zeroshot_clip_object", "r2_late_gated_det", "zeroshot_clip_object"),
        ("r2_late_gated_det vs probe_det_crop", "r2_late_gated_det", "probe_det_crop"),
        ("r2_late_gated_det vs r2_static_mlp_det", "r2_late_gated_det", "r2_static_mlp_det"),
        ("r2_late_gated_det vs r2_app_temporal_det", "r2_late_gated_det", "r2_app_temporal_det"),
        ("r2_late_gated_gt vs r2_late_gated_det", "r2_late_gated_gt", "r2_late_gated_det"),
    ]
    r2_comparisons = {
        label: paired_video_bootstrap(y_va_r2, r2_preds[a], r2_preds[b], va_vids, n_r2, n_iters=BOOTSTRAP_ITERS)
        for label, a, b in r2_cmp_pairs
    }

    # ── R3 Carry Attributes: Zero-Shot vs Linear Probe vs Causal Temporal Head ──
    r3_methods: dict[str, dict[str, Any]] = {}
    r3_scores: dict[str, np.ndarray] = {}
    r3_thresh: dict[str, list[float]] = {}

    # Zero-shot positive-vs-negative prompt pairs on det_proj (thresholds fit strictly on train)
    zs_tr_scores = np.zeros_like(tr["y_r3"])
    zs_va_scores = np.zeros_like(va["y_r3"])
    for k, attr in enumerate(R3_CARRY_ATTRS):
        pair_emb = encode_clip_prompts(list(R3_CARRY_CLIP_PROMPTS[attr]), device=device)
        zs_tr_scores[:, k] = zero_shot_probs(tr["det_proj"], pair_emb, temp=25.0)[:, 0]
        zs_va_scores[:, k] = zero_shot_probs(va["det_proj"], pair_emb, temp=25.0)[:, 0]
    zs_r3_t = [best_f1_threshold_oof(tr["y_r3"][:, k], zs_tr_scores[:, k])[0] for k in range(len(R3_CARRY_ATTRS))]
    r3_methods["zeroshot_clip_carry"] = {**evaluate_multilabel_r3(va["y_r3"], zs_va_scores, zs_r3_t), "view": "det"}
    r3_scores["zeroshot_clip_carry"] = zs_va_scores
    r3_thresh["zeroshot_clip_carry"] = zs_r3_t

    # Per-attribute L2 binary linear probe (OOF thresholds inside train)
    folds = _camera_folds(tr["cameras"], args.n_folds)
    pr_oof = np.zeros_like(tr["y_r3"])
    pr_va = np.zeros_like(va["y_r3"])
    for k in range(len(R3_CARRY_ATTRS)):
        yk_tr = tr["y_r3"][:, k].astype(np.int64)
        for f in range(args.n_folds):
            iv_m = folds == f
            pr_f, _ = fit_l2_linear_probe(tr_mean_det[~iv_m], yk_tr[~iv_m], tr_mean_det[iv_m], 2, weight_decay=0.01, device=device, steps=80)
            pr_oof[iv_m, k] = pr_f[:, 1]
        pr_all, _ = fit_l2_linear_probe(tr_mean_det, yk_tr, va_mean_det, 2, weight_decay=0.01, device=device, steps=120)
        pr_va[:, k] = pr_all[:, 1]
    pr_r3_t = [best_f1_threshold_oof(tr["y_r3"][:, k], pr_oof[:, k])[0] for k in range(len(R3_CARRY_ATTRS))]
    r3_methods["probe_det_crop_carry"] = {**evaluate_multilabel_r3(va["y_r3"], pr_va, pr_r3_t), "view": "det"}
    r3_scores["probe_det_crop_carry"] = pr_va
    r3_thresh["probe_det_crop_carry"] = pr_r3_t

    r3_specs = [
        ("r3_static_mlp_det", R3CarryConfig(use_temporal=False, use_clip_diff=False), "det"),
        ("r3_causal_temporal_det", R3CarryConfig(use_temporal=True, use_clip_diff=True), "det"),
        ("r3_causal_temporal_gt", R3CarryConfig(use_temporal=True, use_clip_diff=True), "gt"),
    ]
    for name, cfg, view in r3_specs:
        print(f"[N2-R3] training {name}...", flush=True)
        res, sc, th = run_r3_variant(name, cfg, data, view, device, args.epochs, args.batch_size, args.lr, args.weight_decay, args.n_folds, args.out_dir)
        r3_methods[name] = res
        r3_scores[name] = sc
        r3_thresh[name] = th
        print(f"[N2-R3] {name}: Macro-AP={100 * res['macro_ap']:.2f}%, AUROC={100 * res['macro_auroc']:.2f}%, F1={100 * res['macro_f1']:.2f}% ({res['elapsed_sec']}s)", flush=True)

    r3_cmp_pairs = [
        ("r3_causal_temporal_det vs zeroshot_clip_carry", "r3_causal_temporal_det", "zeroshot_clip_carry"),
        ("r3_causal_temporal_det vs probe_det_crop_carry", "r3_causal_temporal_det", "probe_det_crop_carry"),
        ("r3_causal_temporal_det vs r3_static_mlp_det", "r3_causal_temporal_det", "r3_static_mlp_det"),
        ("r3_causal_temporal_gt vs r3_causal_temporal_det", "r3_causal_temporal_gt", "r3_causal_temporal_det"),
    ]
    r3_comparisons = {
        label: paired_video_bootstrap_r3(va["y_r3"], r3_scores[a], r3_thresh[a], r3_scores[b], r3_thresh[b], va_vids)
        for label, a, b in r3_cmp_pairs
    }

    report = {
        "n_train": len(y_tr_r2),
        "n_val": len(y_va_r2),
        "train_cameras": data["train_cameras"],
        "val_cameras": data["val_cameras"],
        "r2_classes": list(R2_INTERACTION_CLASSES),
        "r2_methods": r2_methods,
        "r2_comparisons": r2_comparisons,
        "r3_attrs": list(R3_CARRY_ATTRS),
        "r3_methods": r3_methods,
        "r3_comparisons": r3_comparisons,
    }
    (args.out_dir / "N2_DEV_REPORT.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (args.out_dir / "N2_DEV_REPORT.md").write_text(format_markdown(report), encoding="utf-8")
    print(format_markdown(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
