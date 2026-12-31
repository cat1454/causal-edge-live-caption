"""Chặng 2 MEVA Dev Pilot local RTX 4060 evaluation suite (P1 Dual-crop, P2 SAHI 2x2, P3 ViTPose).

Zero-leakage protocol:
  - Uses ONLY the 110 pilot videos (`train`: 14 cameras / 70 videos; `validation`: 5 held-out unseen
    cameras G300/G421/G509/G638/G639 / 40 videos). `test_new_camera` is NEVER touched.
  - Every R1 ablation is trained as a 4-fold camera-grouped ensemble strictly inside the 14 training
    cameras (best epoch selected ONLY on held-out train cameras, zero peeks at validation).
  - Evaluates:
      Part A (P2 Detection vs ALL 34,535 real Kitware GT person boxes on 5,612 val frames):
        Recall@0.5/0.3 (overall + small/medium/large), Precision@0.5/0.3, F1@0.5, FP/frame across
        confidence thresholds 0.25 / 0.35 / 0.45.
      Part B (P1/P2/P3 Downstream R1 Causal Action Recognition on 5 unseen val cameras):
        A0 baseline (std tight), A1 (+P1 dual-crop), A2 (+P2 SAHI tight), A3 (+P1+P2 SAHI dual-crop),
        A4 (+P1+P3 std dual-crop + ViTPose), A5 (+P1+P2+P3 full combo), A6 (Oracle GT upper bound),
        with paired video bootstrap CI95 (1000 resamples), small-actor subset Top-1, reversed-pair
        accuracy, strict FP32 causality check (< 1e-5), and ||DeltaW||_2 > 0.

  python -m scripts.eval_pt_ch2_meva_pilot --features-dir D:/datasets/meva_ch2_pilot_features
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from online_lvc_pt.infra.pose_vitpose import (
    POSE_KIN_DIM,
    camera_invariant_pose_features,
)
from online_lvc_pt.meva_crops import size_bucket
from online_lvc_pt.r1_model import R1Config, R1PersonActionHead, causal_forward_fill_det
from scripts.eval_pt_n0_meva_probe import (
    BOOTSTRAP_ITERS,
    SEED,
    evaluate_predictions,
    paired_video_bootstrap,
)
from scripts.fetch_meva_kf1_subset import LABELS
from scripts.train_pt_r1_meva import (
    REVERSED_PAIRS,
    _class_weights,
    _standardize_clip_seq,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "output/pt_ch2_pilot/report"

# Measured locally on RTX 4060 FP16 (1080p frames + batch-8 ViTPose+ Small)
RTX4060_LATENCY = {
    "dfine_std_ms_per_frame": 58.73,
    "dfine_sahi2x2_ms_per_frame": 84.21,
    "sahi_vs_std_ratio": 1.43,
    "vitpose_plus_small_ms_per_person": 3.39,
    "vitpose_plus_small_ms_batch8": 27.15,
}


def causal_forward_fill_multimodal(
    tight_cls: np.ndarray,
    ctx_cls: np.ndarray,
    full_cls: np.ndarray,
    pose_raw: np.ndarray,
    traj: np.ndarray,
    matched: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal forward-fill (`s <= t` only) for tight, ctx, pose, and traj."""
    out_tight, out_traj = causal_forward_fill_det(tight_cls, full_cls, traj, matched)
    n_ev, t_len, _ = ctx_cls.shape
    out_ctx = np.empty_like(ctx_cls)
    out_pose = np.zeros_like(pose_raw)
    for i in range(n_ev):
        last_s = -1
        for t in range(t_len):
            if bool(matched[i, t]):
                last_s = t
                out_ctx[i, t] = ctx_cls[i, t]
                out_pose[i, t] = pose_raw[i, t]
            elif last_s >= 0:
                out_ctx[i, t] = ctx_cls[i, last_s]
                out_pose[i, t] = pose_raw[i, last_s]
            else:
                out_ctx[i, t] = full_cls[i, t]
    return out_tight, out_ctx, out_pose, out_traj


def load_pilot_dataset(features_dir: Path) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    p2_merged: dict[str, dict[str, dict[str, int]]] = {}
    val_vids_p2 = 0

    for p in sorted(features_dir.glob("*.npz")):
        if ".tmp" in p.name:
            continue
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"]))
            sp = meta["split"]
            if sp not in buckets:
                continue
            p2 = meta.get("p2_det_eval")
            if sp == "validation" and p2:
                val_vids_p2 += 1
                for mode, th_map in p2.items():
                    p2_merged.setdefault(mode, {})
                    for th_s, counts in th_map.items():
                        dst = p2_merged[mode].setdefault(th_s, {})
                        for k, v in counts.items():
                            dst[k] = int(dst.get(k, 0)) + int(v)

            full_c = d["full_cls"].astype(np.float32)
            gt_t, gt_c, gt_p, gt_tr = (
                d["gt_tight"].astype(np.float32),
                d["gt_ctx"].astype(np.float32),
                d["gt_pose"].astype(np.float32),
                d["gt_traj"].astype(np.float32),
            )
            st_t, st_c, st_p, st_tr = causal_forward_fill_multimodal(
                d["std_tight"].astype(np.float32),
                d["std_ctx"].astype(np.float32),
                full_c,
                d["std_pose"].astype(np.float32),
                d["std_traj"].astype(np.float32),
                d["std_matched"].astype(bool),
            )
            sh_t, sh_c, sh_p, sh_tr = causal_forward_fill_multimodal(
                d["sahi_tight"].astype(np.float32),
                d["sahi_ctx"].astype(np.float32),
                full_c,
                d["sahi_pose"].astype(np.float32),
                d["sahi_traj"].astype(np.float32),
                d["sahi_matched"].astype(bool),
            )
            st_m = d["std_matched"].astype(bool)
            sh_m = d["sahi_matched"].astype(bool)

            for i, ev in enumerate(meta["events"]):
                heights = [float(b[3]) - float(b[1]) for b in ev["gt_frame_boxes"]]
                med_h = float(np.median(heights)) if heights else 0.0
                bkt = size_bucket([0.0, 0.0, med_h, med_h])
                buckets[sp].append(
                    {
                        "video_id": meta["video_id"],
                        "camera": meta["camera"],
                        "label": ev["label"],
                        "size_bucket": bkt,
                        "std_matched_frames": st_m[i],
                        "sahi_matched_frames": sh_m[i],
                        "gt_tight": gt_t[i],
                        "gt_ctx": gt_c[i],
                        "gt_pose": gt_p[i],
                        "gt_traj": gt_tr[i],
                        "std_tight": st_t[i],
                        "std_ctx": st_c[i],
                        "std_pose": st_p[i],
                        "std_traj": st_tr[i],
                        "sahi_tight": sh_t[i],
                        "sahi_ctx": sh_c[i],
                        "sahi_pose": sh_p[i],
                        "sahi_traj": sh_tr[i],
                    }
                )

    tr_cams = {r["camera"] for r in buckets["train"]}
    va_cams = {r["camera"] for r in buckets["validation"]}
    if tr_cams & va_cams:
        raise ValueError(f"Camera leakage: {sorted(tr_cams & va_cams)}")

    classes = sorted(LABELS)
    c2i = {c: i for i, c in enumerate(classes)}

    def _pack(rows: list[dict[str, Any]]) -> dict[str, Any]:
        keys = (
            "gt_tight", "gt_ctx", "gt_pose", "gt_traj",
            "std_tight", "std_ctx", "std_pose", "std_traj",
            "sahi_tight", "sahi_ctx", "sahi_pose", "sahi_traj",
        )
        out: dict[str, Any] = {k: np.stack([r[k] for r in rows], axis=0) for k in keys}
        out["std_matched_frames"] = np.stack([r["std_matched_frames"] for r in rows], axis=0)
        out["sahi_matched_frames"] = np.stack([r["sahi_matched_frames"] for r in rows], axis=0)
        out["y"] = np.array([c2i[r["label"]] for r in rows], dtype=np.int64)
        out["cameras"] = [r["camera"] for r in rows]
        out["video_ids"] = [r["video_id"] for r in rows]
        out["size_buckets"] = [r["size_bucket"] for r in rows]
        return out

    return {
        "classes": classes,
        "train": _pack(buckets["train"]),
        "validation": _pack(buckets["validation"]),
        "train_cameras": sorted(tr_cams),
        "val_cameras": sorted(va_cams),
        "p2_val_videos": val_vids_p2,
        "p2_counters": p2_merged,
    }


def summarize_p2_detection(p2_counters: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mode in ("std", "sahi"):
        out[mode] = {}
        for th_s, c in sorted(p2_counters.get(mode, {}).items()):
            fr = max(1, int(c["frames"]))
            gt_all = max(1, int(c["gt_total"]))
            raw = int(c["raw_dets"])
            tp05, fp05 = int(c["tp_05"]), int(c["fp_05"])
            tp03, fp03 = int(c["tp_03"]), int(c["fp_03"])
            rec05 = tp05 / gt_all
            prec05 = tp05 / max(1, tp05 + fp05)
            f1_05 = 2 * rec05 * prec05 / max(1e-9, rec05 + prec05)
            rec03 = tp03 / gt_all
            prec03 = tp03 / max(1, tp03 + fp03)
            out[mode][th_s] = {
                "frames": fr,
                "gt_total": int(c["gt_total"]),
                "raw_dets_per_frame": round(raw / fr, 3),
                "recall_05": round(100.0 * rec05, 2),
                "precision_05": round(100.0 * prec05, 2),
                "f1_05": round(100.0 * f1_05, 2),
                "fp_per_frame_05": round(fp05 / fr, 3),
                "recall_03": round(100.0 * rec03, 2),
                "precision_03": round(100.0 * prec03, 2),
                "fp_per_frame_03": round(fp03 / fr, 3),
                "small_gt": int(c["gt_small"]),
                "small_recall_05": round(100.0 * int(c["hit_05_small"]) / max(1, int(c["gt_small"])), 2),
                "small_recall_03": round(100.0 * int(c["hit_03_small"]) / max(1, int(c["gt_small"])), 2),
                "medium_gt": int(c["gt_medium"]),
                "medium_recall_05": round(100.0 * int(c["hit_05_medium"]) / max(1, int(c["gt_medium"])), 2),
                "large_gt": int(c["gt_large"]),
                "large_recall_05": round(100.0 * int(c["hit_05_large"]) / max(1, int(c["gt_large"])), 2),
            }
    return out


def verify_r1_causality_with_pose(model: R1PersonActionHead, t_len: int = 8) -> float:
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(0)
    c1 = torch.randn(2, t_len, model.cfg.clip_dim, generator=g).to(device)
    t1 = torch.rand(2, t_len, 8, generator=g).to(device) * 0.4 + 0.1
    t1[..., 2:4] = t1[..., 2:4].clamp(min=0.05)
    p1 = (
        torch.randn(2, t_len, model.cfg.pose_dim, generator=g).to(device)
        if model.cfg.pose_dim > 0
        else None
    )
    c2, t2 = c1.clone(), t1.clone()
    p2 = p1.clone() if p1 is not None else None
    cut = t_len // 2
    c2[:, cut:] = torch.randn(2, t_len - cut, model.cfg.clip_dim, generator=g).to(device) * 5.0
    t2[:, cut:] = torch.rand(2, t_len - cut, 8, generator=g).to(device) * 0.8 + 0.05
    if p2 is not None:
        p2[:, cut:] = torch.randn(2, t_len - cut, model.cfg.pose_dim, generator=g).to(device) * 5.0
    with torch.no_grad():
        o1 = model.forward_sequence(c1, t1, p1)["logits"]
        o2 = model.forward_sequence(c2, t2, p2)["logits"]
        diff = float((o1[:, :cut] - o2[:, :cut]).abs().max().item())
    model.train(was_training)
    if diff >= 1e-5:
        raise RuntimeError(f"R1 causality leak: {diff:.3e} >= 1e-5")
    return diff


def make_camera_folds(cameras: list[str], n_folds: int = 4) -> list[set[str]]:
    uniq = sorted(set(cameras))
    folds: list[set[str]] = [set() for _ in range(n_folds)]
    for i, c in enumerate(uniq):
        folds[i % n_folds].add(c)
    return folds


def _compute_pose_kin_np(pose_raw: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        t = torch.from_numpy(pose_raw.astype(np.float32))
        return camera_invariant_pose_features(t).numpy().astype(np.float32)


def train_and_eval_config(
    name: str,
    tr_clip: np.ndarray,
    tr_traj: np.ndarray,
    tr_pose: np.ndarray | None,
    va_clip: np.ndarray,
    va_traj: np.ndarray,
    va_pose: np.ndarray | None,
    data: dict[str, Any],
    device: str,
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 5e-4,
    weight_decay: float = 2e-2,
    class_weight_power: float = 0.25,
) -> dict[str, Any]:
    y_tr = data["train"]["y"]
    y_va = data["validation"]["y"]
    tr_cams = data["train"]["cameras"]
    classes = data["classes"]
    n_classes = len(classes)
    folds = make_camera_folds(tr_cams, n_folds=4)

    pose_dim = POSE_KIN_DIM if tr_pose is not None else 0
    cfg = R1Config(
        num_classes=n_classes,
        clip_dim=int(tr_clip.shape[-1]),
        pose_dim=pose_dim,
        d_model=256,
        num_heads=4,
        num_layers=2,
        dropout=0.35,
        use_appearance=True,
        use_trajectory=True,
        use_temporal=True,
        use_clip_diff=True,
        fusion_mode="early_sum",
        ema_alpha=0.65,
    )

    va_probs_sum = np.zeros((len(y_va), n_classes), dtype=np.float64)
    delta_norms: list[float] = []
    max_causal_diff = 0.0
    best_iv_scores: list[float] = []

    for fi, iv_cams in enumerate(folds):
        tr_idx = np.array([i for i, c in enumerate(tr_cams) if c not in iv_cams], dtype=np.int64)
        iv_idx = np.array([i for i, c in enumerate(tr_cams) if c in iv_cams], dtype=np.int64)

        xc_tr, xc_iv = _standardize_clip_seq(tr_clip[tr_idx], tr_clip[iv_idx])
        _, xc_va = _standardize_clip_seq(tr_clip[tr_idx], va_clip)
        xt_tr, xt_iv, xt_va = tr_traj[tr_idx], tr_traj[iv_idx], va_traj

        if tr_pose is not None and va_pose is not None:
            xp_tr, xp_iv = _standardize_clip_seq(tr_pose[tr_idx], tr_pose[iv_idx])
            _, xp_va = _standardize_clip_seq(tr_pose[tr_idx], va_pose)
        else:
            xp_tr = xp_iv = xp_va = None

        torch.manual_seed(SEED + fi)
        np.random.seed(SEED + fi)
        model = R1PersonActionHead(cfg).to(device)
        init_w = torch.cat([p.detach().float().reshape(-1) for p in model.parameters()]).clone()
        cw = _class_weights(y_tr[tr_idx], n_classes, class_weight_power)
        if cw is not None:
            cw = cw.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        xc_tr_t = torch.from_numpy(xc_tr).to(device)
        xt_tr_t = torch.from_numpy(xt_tr).to(device)
        xp_tr_t = torch.from_numpy(xp_tr).to(device) if xp_tr is not None else None
        y_tr_t = torch.from_numpy(y_tr[tr_idx]).to(device)

        xc_iv_t = torch.from_numpy(xc_iv).to(device)
        xt_iv_t = torch.from_numpy(xt_iv).to(device)
        xp_iv_t = torch.from_numpy(xp_iv).to(device) if xp_iv is not None else None

        xc_va_t = torch.from_numpy(xc_va).to(device)
        xt_va_t = torch.from_numpy(xt_va).to(device)
        xp_va_t = torch.from_numpy(xp_va).to(device) if xp_va is not None else None

        best_score = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        rng = np.random.default_rng(SEED + 100 + fi)

        for _ep in range(epochs):
            model.train()
            perm = rng.permutation(len(tr_idx))
            for s in range(0, len(tr_idx), batch_size):
                b = perm[s : s + batch_size]
                opt.zero_grad(set_to_none=True)
                pb = xp_tr_t[b] if xp_tr_t is not None else None
                out = model.forward_sequence(xc_tr_t[b], xt_tr_t[b], pb)["logits"]
                # Supervise last step + gentle causal prefix average
                loss_last = F.cross_entropy(out[:, -1], y_tr_t[b], weight=cw, label_smoothing=0.05)
                loss_mid = F.cross_entropy(out[:, -2], y_tr_t[b], weight=cw, label_smoothing=0.05)
                loss = 0.75 * loss_last + 0.25 * loss_mid
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                iv_logits = model.forward_sequence(xc_iv_t, xt_iv_t, xp_iv_t)["logits"][:, -1]
                iv_probs = F.softmax(iv_logits, dim=-1).cpu().numpy()
                iv_m = evaluate_predictions(y_tr[iv_idx], iv_probs, n_classes)
                score = 0.5 * iv_m["top1_acc"] + 0.5 * iv_m["macro_f1"]
                if score > best_score:
                    best_score = score
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        cur_w = torch.cat([p.detach().float().reshape(-1) for p in model.parameters()])
        delta_norms.append(float(torch.linalg.vector_norm(cur_w - init_w).item()))
        max_causal_diff = max(max_causal_diff, verify_r1_causality_with_pose(model))
        best_iv_scores.append(best_score)

        with torch.no_grad():
            va_logits = model.forward_sequence(xc_va_t, xt_va_t, xp_va_t)["logits"][:, -1]
            va_probs_sum += F.softmax(va_logits, dim=-1).cpu().numpy()

    va_probs = va_probs_sum / len(folds)
    va_pred = va_probs.argmax(axis=-1)
    metrics = evaluate_predictions(y_va, va_probs, n_classes)

    # Size-bucketed Top-1 accuracy on unseen validation cameras
    sb = data["validation"]["size_buckets"]
    size_acc: dict[str, dict[str, Any]] = {}
    for bkt in ("small", "medium", "large"):
        idxs = [i for i, b in enumerate(sb) if b == bkt]
        acc = float((va_pred[idxs] == y_va[idxs]).mean()) if idxs else 0.0
        size_acc[bkt] = {"n": len(idxs), "top1_pct": round(100.0 * acc, 2)}

    # Reversed-action-pair accuracy
    c2i = {c: i for i, c in enumerate(classes)}
    rev_hits = 0
    rev_tot = 0
    for a, b in REVERSED_PAIRS:
        ia, ib = c2i[a], c2i[b]
        mask = (y_va == ia) | (y_va == ib)
        if mask.any():
            sub_p = np.where(va_probs[mask, ia] >= va_probs[mask, ib], ia, ib)
            rev_hits += int((sub_p == y_va[mask]).sum())
            rev_tot += int(mask.sum())

    return {
        "name": name,
        "top1_pct": round(100.0 * metrics["top1_acc"], 2),
        "macro_f1_pct": round(100.0 * metrics["macro_f1"], 2),
        "mean_iv_score_pct": round(100.0 * float(np.mean(best_iv_scores)), 2),
        "reversed_pair_acc_pct": round(100.0 * rev_hits / max(1, rev_tot), 2),
        "reversed_pair_n": rev_tot,
        "size_top1": size_acc,
        "min_delta_w_l2": round(min(delta_norms), 3),
        "max_causality_diff": max_causal_diff,
        "va_pred": va_pred,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=24)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = load_pilot_dataset(args.features_dir)
    p2_summary = summarize_p2_detection(data["p2_counters"])

    tr, va = data["train"], data["validation"]
    std_pose_tr = _compute_pose_kin_np(tr["std_pose"])
    std_pose_va = _compute_pose_kin_np(va["std_pose"])
    sahi_pose_tr = _compute_pose_kin_np(tr["sahi_pose"])
    sahi_pose_va = _compute_pose_kin_np(va["sahi_pose"])
    gt_pose_tr = _compute_pose_kin_np(tr["gt_pose"])
    gt_pose_va = _compute_pose_kin_np(va["gt_pose"])

    std_dual_tr = np.concatenate([tr["std_tight"], tr["std_ctx"]], axis=-1)
    std_dual_va = np.concatenate([va["std_tight"], va["std_ctx"]], axis=-1)
    sahi_dual_tr = np.concatenate([tr["sahi_tight"], tr["sahi_ctx"]], axis=-1)
    sahi_dual_va = np.concatenate([va["sahi_tight"], va["sahi_ctx"]], axis=-1)
    gt_dual_tr = np.concatenate([tr["gt_tight"], tr["gt_ctx"]], axis=-1)
    gt_dual_va = np.concatenate([va["gt_tight"], va["gt_ctx"]], axis=-1)

    configs = [
        ("A0_std_tight", tr["std_tight"], tr["std_traj"], None, va["std_tight"], va["std_traj"], None),
        ("A1_P1_std_dualcrop", std_dual_tr, tr["std_traj"], None, std_dual_va, va["std_traj"], None),
        ("A2_P2_sahi_tight", tr["sahi_tight"], tr["sahi_traj"], None, va["sahi_tight"], va["sahi_traj"], None),
        ("A3_P1P2_sahi_dualcrop", sahi_dual_tr, tr["sahi_traj"], None, sahi_dual_va, va["sahi_traj"], None),
        ("A4_P1P3_std_dual_pose", std_dual_tr, tr["std_traj"], std_pose_tr, std_dual_va, va["std_traj"], std_pose_va),
        ("A5_ALL_sahi_dual_pose", sahi_dual_tr, tr["sahi_traj"], sahi_pose_tr, sahi_dual_va, va["sahi_traj"], sahi_pose_va),
        ("A6_oracle_gt_dual_pose", gt_dual_tr, tr["gt_traj"], gt_pose_tr, gt_dual_va, va["gt_traj"], gt_pose_va),
    ]

    results: dict[str, dict[str, Any]] = {}
    for name, trc, trt, trp, vac, vat, vap in configs:
        print(f"[CH2-EVAL] Training {name} ...", flush=True)
        res = train_and_eval_config(name, trc, trt, trp, vac, vat, vap, data, device=device, epochs=args.epochs)
        results[name] = res
        print(
            f"  -> {name}: Top1={res['top1_pct']:.2f}% MacroF1={res['macro_f1_pct']:.2f}% "
            f"SmallTop1={res['size_top1']['small']['top1_pct']:.2f}% RevPair={res['reversed_pair_acc_pct']:.2f}% "
            f"causality={res['max_causality_diff']:.1e}",
            flush=True,
        )

    # Paired video bootstrap CI95 comparisons
    y_va = va["y"]
    vids_va = va["video_ids"]
    classes = data["classes"]
    pairs = [
        ("P1_dualcrop_vs_A0", "A1_P1_std_dualcrop", "A0_std_tight"),
        ("P2_sahi_tight_vs_A0", "A2_P2_sahi_tight", "A0_std_tight"),
        ("P2_sahi_on_dual_vs_A1", "A3_P1P2_sahi_dualcrop", "A1_P1_std_dualcrop"),
        ("P3_pose_on_std_dual_vs_A1", "A4_P1P3_std_dual_pose", "A1_P1_std_dualcrop"),
        ("P3_pose_on_sahi_dual_vs_A3", "A5_ALL_sahi_dual_pose", "A3_P1P2_sahi_dualcrop"),
        ("ALL_combo_vs_A0", "A5_ALL_sahi_dual_pose", "A0_std_tight"),
    ]
    boot_summary: dict[str, Any] = {}
    for pname, cand, base in pairs:
        b = paired_video_bootstrap(
            y_va, results[cand]["va_pred"], results[base]["va_pred"], vids_va, len(classes), n_iters=BOOTSTRAP_ITERS
        )
        boot_summary[pname] = {
            "cand": cand,
            "base": base,
            "delta_top1_pct": round(100.0 * b["acc_diff"], 2),
            "ci95_top1_pct": [round(100.0 * b["acc_ci95"][0], 2), round(100.0 * b["acc_ci95"][1], 2)],
            "delta_macro_f1_pct": round(100.0 * b["macro_f1_diff"], 2),
            "ci95_macro_f1_pct": [round(100.0 * b["macro_f1_ci95"][0], 2), round(100.0 * b["macro_f1_ci95"][1], 2)],
        }

    # Strip raw arrays before JSON export
    clean_results = {k: {rk: rv for rk, rv in v.items() if rk != "va_pred"} for k, v in results.items()}
    report_obj = {
        "pilot": "ch2_meva_dev_pilot_p1_p2_p3",
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "dataset": {
            "train_cameras": data["train_cameras"],
            "val_cameras": data["val_cameras"],
            "train_events": len(tr["y"]),
            "val_events": len(va["y"]),
            "p2_val_videos": data["p2_val_videos"],
            "val_std_event_frame_match_pct": round(100.0 * float(va["std_matched_frames"].mean()), 2),
            "val_sahi_event_frame_match_pct": round(100.0 * float(va["sahi_matched_frames"].mean()), 2),
        },
        "rtx4060_latency": RTX4060_LATENCY,
        "p2_detection_vs_all_gt": p2_summary,
        "r1_ablations": clean_results,
        "paired_bootstrap_ci95": boot_summary,
    }
    (args.out_dir / "CH2_MEVA_DEV_PILOT_REPORT.json").write_text(
        json.dumps(report_obj, indent=2), encoding="utf-8"
    )

    # Render concise Vietnamese Markdown report
    ds = report_obj["dataset"]
    lines = [
        "# Chặng 2 — MEVA Dev Pilot (`P1 Dual-crop` → `P2 SAHI 2×2` → `P3 ViTPose+ Small`)",
        "",
        "## 1. Thiết lập không rò rỉ (Dev Only — KHÔNG chạm `test_new_camera`)",
        f"- **Train:** `{len(ds['train_cameras'])}` camera MEVA (`{ds['train_events']}` sự kiện), ensemble 4-fold theo nhóm camera.",
        f"- **Validation (5 camera chưa thấy `G300/G421/G509/G638/G639`):** `{ds['val_events']}` sự kiện (`{ds['p2_val_videos']}` video).",
        f"- **Tỉ lệ khớp detector trên event-frames (IoU ≥ 0.3):** `D-FINE-640 = {ds['val_std_event_frame_match_pct']}%` vs `SAHI 2×2 = {ds['val_sahi_event_frame_match_pct']}%`.",
        f"- **Độ trễ thực đo trên RTX 4060 FP16 (1080p):** `D-FINE-640 = {RTX4060_LATENCY['dfine_std_ms_per_frame']} ms/f`, `SAHI 2×2 = {RTX4060_LATENCY['dfine_sahi2x2_ms_per_frame']} ms/f ({RTX4060_LATENCY['sahi_vs_std_ratio']}×)`, `ViTPose+ Small (Apache-2.0) = {RTX4060_LATENCY['vitpose_plus_small_ms_per_person']} ms/người`.",
        "",
        "## 2. Kết quả P2 — SAHI 2×2 vs D-FINE-640 đối chiếu toàn bộ người thật (All-Person Kitware GT)",
        "| Mode | Thresh | Frames | GT Persons | Recall@0.5 | Small R@0.5 | Small R@0.3 | Prec@0.5 | F1@0.5 | FP/frame@0.5 | Raw det/f |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in ("std", "sahi"):
        for th_s, r in sorted(p2_summary[mode].items()):
            lines.append(
                f"| `{mode}` | {th_s} | {r['frames']} | {r['gt_total']} | **{r['recall_05']:.2f}%** | "
                f"**{r['small_recall_05']:.2f}%** | {r['small_recall_03']:.2f}% | {r['precision_05']:.2f}% | "
                f"{r['f1_05']:.2f}% | {r['fp_per_frame_05']:.2f} | {r['raw_dets_per_frame']:.2f} |"
            )

    lines += [
        "",
        "## 3. Kết quả R1 Nhân quả (`P1 Dual-crop`, `P2 SAHI`, `P3 ViTPose`) trên 5 Camera Chưa thấy",
        "| Cấu hình | Top-1 | Macro-F1 | Small Top-1 | Med Top-1 | Large Top-1 | Rev-Pair | `‖ΔW‖₂` | Max Causal Diff |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in [c[0] for c in configs]:
        r = clean_results[name]
        lines.append(
            f"| `{name}` | **{r['top1_pct']:.2f}%** | **{r['macro_f1_pct']:.2f}%** | "
            f"{r['size_top1']['small']['top1_pct']:.2f}% | {r['size_top1']['medium']['top1_pct']:.2f}% | "
            f"{r['size_top1']['large']['top1_pct']:.2f}% | {r['reversed_pair_acc_pct']:.2f}% | "
            f"{r['min_delta_w_l2']:.2f} | `{r['max_causality_diff']:.1e}` |"
        )

    lines += [
        "",
        "## 4. So sánh ghép cặp Paired Video Bootstrap CI95 (1.000 resamples)",
        "| Phép so sánh | ΔTop-1 [CI95] | ΔMacro-F1 [CI95] |",
        "|---|---|---|",
    ]
    for pname, b in boot_summary.items():
        lines.append(
            f"| `{pname}` (`{b['cand']}` vs `{b['base']}`) | **{b['delta_top1_pct']:+.2f}%** `[{b['ci95_top1_pct'][0]:+.2f}, {b['ci95_top1_pct'][1]:+.2f}]` | "
            f"**{b['delta_macro_f1_pct']:+.2f}%** `[{b['ci95_macro_f1_pct'][0]:+.2f}, {b['ci95_macro_f1_pct'][1]:+.2f}]` |"
        )

    md_path = args.out_dir / "CH2_MEVA_DEV_PILOT_REPORT.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
