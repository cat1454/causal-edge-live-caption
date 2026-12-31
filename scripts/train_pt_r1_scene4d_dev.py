r"""Full MEVA Dev Ablation + Cold-Start Stress Test + 3-Seed Stability for Smooth 4D Scene-Zone Memory.

Zero-leakage guarantees:
  - Loads ONLY `D:/datasets/meva_full_sahi_pose_trainval` (`train` 14 cams + `validation` 5 unseen cams).
  - Refuses to run if any `test_new_camera` file is present.
  - 4-fold camera-grouped CV strictly inside 14 training cameras; OOF temperature fit strictly on train OOF.
  - Dedicated `scene_dim=8` residual-gated branch in `R1PersonActionHead` (keeps ViTPose pure; exact 0.0 under cold-start).
  - Evaluates EVERY trained `4D` variant across 3 operating regimes on `validation`:
      (a) Cold-Start (`scene=0`), (b) Per-Video (1-5 min), (c) Camera-Stream (>5 min, wall-clock chronological).
  - Runs 3-seed stability check on the winning `4D` config vs `B0_v2e_baseline` and locks the single
    dev winner checkpoint (`output/pt_scene_memory_full/r1_v3_scene4d_dev_winner.pt`) if Dev Gate passes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from online_lvc_pt.infra.pose_vitpose import POSE_KIN_DIM
from online_lvc_pt.r1_model import (
    R1Config,
    R1PersonActionHead,
    apply_temperature,
    compute_ece,
    fit_temperature_oof,
    risk_coverage_summary,
)
from online_lvc_pt.scene_memory import SMOOTH_4D_DIM, build_causal_smooth_4d_features
from scripts.eval_pt_ch2_meva_pilot import make_camera_folds
from scripts.eval_pt_n0_meva_probe import (
    BOOTSTRAP_ITERS,
    SEED,
    evaluate_predictions,
    paired_video_bootstrap,
)
from scripts.eval_pt_scene_memory_meva_dev import load_trainval_with_timestamps
from scripts.train_pt_r1_meva import REVERSED_PAIRS, _class_weights
from scripts.train_pt_r1_meva_sahi_pose_v2 import (
    _pose_kin_batched,
    causal_fill_sahi_pose_with_thresh,
)

ROOT = Path(__file__).resolve().parents[1]
FEATURES_DIR = Path("D:/datasets/meva_full_sahi_pose_trainval")
OUT_DIR = ROOT / "output" / "pt_scene_memory_full"


def verify_r1_causality_with_scene(model: R1PersonActionHead, pose_dim: int, scene_dim: int) -> float:
    """Verify strict causality (`max |diff| < 1e-5`) under simultaneous future perturbation of clip, traj, pose, and scene."""
    device = next(model.parameters()).device
    model.eval()
    rng = torch.Generator(device=device).manual_seed(777)
    bsz, t_len = 2, 8
    c = torch.randn((bsz, t_len, model.cfg.clip_dim), generator=rng, device=device)
    tr = torch.zeros((bsz, t_len, 8), device=device)
    tr[..., :4] = torch.tensor([0.5, 0.5, 0.1, 0.2], device=device)
    p = torch.randn((bsz, t_len, pose_dim), generator=rng, device=device) if pose_dim > 0 else None
    sc = torch.randn((bsz, t_len, scene_dim), generator=rng, device=device) if scene_dim > 0 else None
    if sc is not None:
        sc[..., -1] = 1.0

    max_diff = 0.0
    with torch.no_grad():
        base = model.forward_sequence(c, tr, p, scene_seq=sc)["logits"]
        for cut in (2, 4, 6):
            c2 = c.clone()
            tr2 = tr.clone()
            c2[:, cut:] = torch.randn_like(c2[:, cut:])
            tr2[:, cut:, :4] = torch.rand_like(tr2[:, cut:, :4]) * 0.5 + 0.1
            p2 = p.clone() if p is not None else None
            if p2 is not None:
                p2[:, cut:] = torch.randn_like(p2[:, cut:])
            sc2 = sc.clone() if sc is not None else None
            if sc2 is not None:
                sc2[:, cut:] = torch.randn_like(sc2[:, cut:])
                sc2[:, cut:, -1] = 1.0
            pert = model.forward_sequence(c2, tr2, p2, scene_seq=sc2)["logits"]
            diff = float((base[:, :cut] - pert[:, :cut]).abs().max().item())
            max_diff = max(max_diff, diff)
    return max_diff


def _eval_probs_detailed(
    y_va: np.ndarray,
    va_probs: np.ndarray,
    va_cams: list[str],
    va_bkts: list[str],
    classes: list[str],
) -> dict[str, Any]:
    n_classes = len(classes)
    preds = va_probs.argmax(axis=-1)
    ev = evaluate_predictions(y_va, va_probs, n_classes)
    ece = compute_ece(y_va, va_probs)
    rc = risk_coverage_summary(y_va, va_probs)

    per_cam: dict[str, dict[str, Any]] = {}
    for cam in sorted(set(va_cams)):
        idx = np.array([i for i, c in enumerate(va_cams) if c == cam], dtype=np.int64)
        cev = evaluate_predictions(y_va[idx], va_probs[idx], n_classes)
        per_cam[cam] = {
            "n": len(idx),
            "top1": round(100.0 * cev["top1_acc"], 2),
            "f1": round(100.0 * cev["macro_f1"], 2),
        }

    per_size: dict[str, dict[str, Any]] = {}
    for bkt in ("small", "medium", "large"):
        idx = np.array([i for i, b in enumerate(va_bkts) if b == bkt], dtype=np.int64)
        if len(idx) > 0:
            sev = evaluate_predictions(y_va[idx], va_probs[idx], n_classes)
            per_size[bkt] = {
                "n": len(idx),
                "top1": round(100.0 * sev["top1_acc"], 2),
                "f1": round(100.0 * sev["macro_f1"], 2),
            }

    # Per-class F1
    per_class_f1: dict[str, float] = {}
    for ci, cname in enumerate(classes):
        tp = int(((preds == ci) & (y_va == ci)).sum())
        fp = int(((preds == ci) & (y_va != ci)).sum())
        fn = int(((preds != ci) & (y_va == ci)).sum())
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        if (tp + fn) > 0:
            per_class_f1[cname] = round(100.0 * f1, 2)

    c2i = {c: i for i, c in enumerate(classes)}
    rh, rt = 0, 0
    for a, b in REVERSED_PAIRS:
        ia, ib = c2i[a], c2i[b]
        msk = (y_va == ia) | (y_va == ib)
        if msk.any():
            sp = np.where(va_probs[msk, ia] >= va_probs[msk, ib], ia, ib)
            rh += int((sp == y_va[msk]).sum())
            rt += int(msk.sum())

    return {
        "top1_pct": round(100.0 * ev["top1_acc"], 2),
        "top3_pct": round(100.0 * ev["top3_acc"], 2),
        "macro_f1_pct": round(100.0 * ev["macro_f1"], 2),
        "combined_pct": round(50.0 * (ev["top1_acc"] + ev["macro_f1"]), 2),
        "reversed_pair_acc_pct": round(100.0 * rh / max(1, rt), 2),
        "ece": round(float(ece), 4),
        "aurc": round(float(rc["aurc"]), 4),
        "per_camera": per_cam,
        "per_size": per_size,
        "per_class_f1": per_class_f1,
        "_preds": preds,
    }


def train_and_eval_variant(
    name: str,
    tr_c: np.ndarray,
    va_c: np.ndarray,
    tr_t: np.ndarray,
    va_t: np.ndarray,
    tr_p: np.ndarray,
    va_p: np.ndarray,
    tr_sc: np.ndarray | None,
    va_sc_video: np.ndarray | None,
    va_sc_cam: np.ndarray | None,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    tr_cams: list[str],
    va_cams: list[str],
    va_bkts: list[str],
    classes: list[str],
    device: str,
    map_dropout: float = 0.25,
    seed: int = SEED,
    epochs: int = 26,
    batch_size: int = 128,
    lr: float = 5e-4,
    weight_decay: float = 2e-2,
    class_weight_power: float = 0.25,
    primary_eval_regime: str = "camstream",
    save_checkpoint: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    n_classes = len(classes)
    folds = make_camera_folds(tr_cams, n_folds=4)
    scene_dim = SMOOTH_4D_DIM if tr_sc is not None else 0

    cfg = R1Config(
        num_classes=n_classes,
        clip_dim=1024,
        pose_dim=POSE_KIN_DIM,
        scene_dim=scene_dim,
        d_model=384,
        num_heads=6,
        num_layers=2,
        dropout=0.35,
        use_appearance=True,
        use_trajectory=True,
        use_temporal=True,
        use_clip_diff=True,
        fusion_mode="early_sum",
        ema_alpha=0.65,
    )

    oof_logits = np.zeros((len(y_tr), n_classes), dtype=np.float64)
    va_logits_cold_folds: list[np.ndarray] = []
    va_logits_vid_folds: list[np.ndarray] = []
    va_logits_cam_folds: list[np.ndarray] = []
    fold_bundles: list[dict[str, Any]] = []
    delta_norms: list[float] = []
    max_causal = 0.0

    for fi, iv_cams in enumerate(folds):
        tr_idx = np.array([i for i, c in enumerate(tr_cams) if c not in iv_cams], dtype=np.int64)
        iv_idx = np.array([i for i, c in enumerate(tr_cams) if c in iv_cams], dtype=np.int64)

        c_mean = tr_c[tr_idx].mean(axis=(0, 1), keepdims=True)
        c_std = np.where(tr_c[tr_idx].std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, tr_c[tr_idx].std(axis=(0, 1), keepdims=True))
        xc_tr = (tr_c[tr_idx] - c_mean) / c_std
        xc_iv = (tr_c[iv_idx] - c_mean) / c_std
        xc_va = (va_c - c_mean) / c_std

        p_mean = tr_p[tr_idx].mean(axis=(0, 1), keepdims=True)
        p_std = np.where(tr_p[tr_idx].std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, tr_p[tr_idx].std(axis=(0, 1), keepdims=True))
        xp_tr = (tr_p[tr_idx] - p_mean) / p_std
        xp_iv = (tr_p[iv_idx] - p_mean) / p_std
        xp_va = (va_p - p_mean) / p_std

        torch.manual_seed(seed + fi)
        np.random.seed(seed + fi)
        model = R1PersonActionHead(cfg).to(device)
        init_w = torch.cat([p.detach().float().reshape(-1) for p in model.parameters()]).clone()
        cw = _class_weights(y_tr[tr_idx], n_classes, class_weight_power)
        if cw is not None:
            cw = cw.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        xc_tr_t = torch.from_numpy(xc_tr).to(device)
        xt_tr_t = torch.from_numpy(tr_t[tr_idx]).to(device)
        xp_tr_t = torch.from_numpy(xp_tr).to(device)
        xs_tr_t = torch.from_numpy(tr_sc[tr_idx]).to(device) if tr_sc is not None else None
        y_tr_t = torch.from_numpy(y_tr[tr_idx]).to(device)

        xc_iv_t = torch.from_numpy(xc_iv).to(device)
        xt_iv_t = torch.from_numpy(tr_t[iv_idx]).to(device)
        xp_iv_t = torch.from_numpy(xp_iv).to(device)
        xs_iv_t = torch.from_numpy(tr_sc[iv_idx]).to(device) if tr_sc is not None else None

        best_score = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        rng = np.random.default_rng(seed + 200 + fi)

        for _ep in range(epochs):
            model.train()
            perm = rng.permutation(len(tr_idx))
            for s in range(0, len(tr_idx), batch_size):
                bi = perm[s : s + batch_size]
                bs = None
                if xs_tr_t is not None:
                    bs = xs_tr_t[bi]
                    if map_dropout > 0.0:
                        drop_m = torch.rand((len(bi), 1, 1), device=device) < map_dropout
                        bs = torch.where(drop_m, torch.zeros_like(bs), bs)
                opt.zero_grad(set_to_none=True)
                logits = model.forward_sequence(xc_tr_t[bi], xt_tr_t[bi], xp_tr_t[bi], scene_seq=bs)["logits"]
                loss = 0.75 * F.cross_entropy(logits[:, -1], y_tr_t[bi], weight=cw, label_smoothing=0.05) + 0.25 * F.cross_entropy(
                    logits[:, -2], y_tr_t[bi], weight=cw, label_smoothing=0.05
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                iv_lg = model.forward_sequence(xc_iv_t, xt_iv_t, xp_iv_t, scene_seq=xs_iv_t)["logits"][:, -1]
                iv_m = evaluate_predictions(y_tr[iv_idx], F.softmax(iv_lg, dim=-1).cpu().numpy(), n_classes)
                sc = 0.5 * iv_m["top1_acc"] + 0.5 * iv_m["macro_f1"]
                if sc > best_score:
                    best_score = sc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        cur_w = torch.cat([p.detach().float().reshape(-1) for p in model.parameters()])
        delta_norms.append(float(torch.linalg.vector_norm(cur_w - init_w).item()))
        max_causal = max(max_causal, verify_r1_causality_with_scene(model, pose_dim=POSE_KIN_DIM, scene_dim=scene_dim))

        xc_va_t = torch.from_numpy(xc_va).to(device)
        xt_va_t = torch.from_numpy(va_t).to(device)
        xp_va_t = torch.from_numpy(xp_va).to(device)
        with torch.no_grad():
            oof_logits[iv_idx] = model.forward_sequence(xc_iv_t, xt_iv_t, xp_iv_t, scene_seq=xs_iv_t)["logits"][:, -1].cpu().numpy()
            if scene_dim == 0:
                lg = model.forward_sequence(xc_va_t, xt_va_t, xp_va_t)["logits"][:, -1].cpu().numpy()
                va_logits_cold_folds.append(lg)
                va_logits_vid_folds.append(lg)
                va_logits_cam_folds.append(lg)
            else:
                zero_sc = torch.zeros((len(y_va), va_t.shape[1], scene_dim), device=device, dtype=torch.float32)
                va_logits_cold_folds.append(model.forward_sequence(xc_va_t, xt_va_t, xp_va_t, scene_seq=zero_sc)["logits"][:, -1].cpu().numpy())
                assert va_sc_video is not None and va_sc_cam is not None
                va_logits_vid_folds.append(
                    model.forward_sequence(xc_va_t, xt_va_t, xp_va_t, scene_seq=torch.from_numpy(va_sc_video).to(device))["logits"][:, -1].cpu().numpy()
                )
                va_logits_cam_folds.append(
                    model.forward_sequence(xc_va_t, xt_va_t, xp_va_t, scene_seq=torch.from_numpy(va_sc_cam).to(device))["logits"][:, -1].cpu().numpy()
                )

        if save_checkpoint:
            fold_bundles.append(
                {
                    "fold": fi,
                    "iv_cameras": sorted(iv_cams),
                    "state_dict": best_state,
                    "clip_mean": c_mean.astype(np.float32),
                    "clip_std": c_std.astype(np.float32),
                    "pose_mean": p_mean.astype(np.float32),
                    "pose_std": p_std.astype(np.float32),
                }
            )

    t_oof = fit_temperature_oof(oof_logits, y_tr)
    regimes = {
        "cold_start": _eval_probs_detailed(y_va, apply_temperature(np.mean(va_logits_cold_folds, axis=0), t_oof), va_cams, va_bkts, classes),
        "per_video": _eval_probs_detailed(y_va, apply_temperature(np.mean(va_logits_vid_folds, axis=0), t_oof), va_cams, va_bkts, classes),
        "camstream": _eval_probs_detailed(y_va, apply_temperature(np.mean(va_logits_cam_folds, axis=0), t_oof), va_cams, va_bkts, classes),
    }
    prim = regimes[primary_eval_regime]
    elapsed = round(time.perf_counter() - t0, 1)
    print(
        f"[{name} s={seed}] {primary_eval_regime}: Top1={prim['top1_pct']:.2f}% F1={prim['macro_f1_pct']:.2f}% "
        f"ECE={prim['ece']:.4f} G509={prim['per_camera']['G509']['top1']:.2f}% G639={prim['per_camera']['G639']['top1']:.2f}% | "
        f"ColdStart={regimes['cold_start']['top1_pct']:.2f}%/{regimes['cold_start']['macro_f1_pct']:.2f}% | "
        f"Causal={max_causal:.1e} ||dW||={min(delta_norms):.1f} ({elapsed}s)",
        flush=True,
    )

    out: dict[str, Any] = {
        "name": name,
        "seed": seed,
        "scene_dim": scene_dim,
        "map_dropout": map_dropout,
        "primary_regime": primary_eval_regime,
        "t_oof": round(float(t_oof), 4),
        "min_delta_w_l2": round(min(delta_norms), 3),
        "max_causality_diff": float(max_causal),
        "elapsed_sec": elapsed,
        "regimes": regimes,
    }
    if save_checkpoint:
        out["_checkpoint"] = {
            "name": name,
            "seed": seed,
            "config": cfg.to_dict(),
            "classes": classes,
            "score_thresh": 0.25,
            "use_pose": True,
            "use_scene_4d": scene_dim > 0,
            "scene_4d_config": {"grid_size": 8, "decay": 0.998, "splat_sigma": 0.75, "dim": SMOOTH_4D_DIM},
            "oof_temperature": float(t_oof),
            "folds": fold_bundles,
        }
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Full Approach 4 Dev] Loading MEVA trainval on {device} (DEV ONLY, 0 test touch)...", flush=True)
    raw = load_trainval_with_timestamps(FEATURES_DIR)
    tr_raw, va_raw = raw["train"], raw["validation"]
    classes = raw["classes"]
    n_cls = len(classes)

    tr_c, tr_p_raw, tr_t, tr_m = causal_fill_sahi_pose_with_thresh(
        tr_raw["sahi_tight"], tr_raw["full_cls"], tr_raw["sahi_pose"],
        tr_raw["sahi_traj"], tr_raw["sahi_matched"], tr_raw["sahi_scores"], 0.25,
    )
    va_c, va_p_raw, va_t, va_m = causal_fill_sahi_pose_with_thresh(
        va_raw["sahi_tight"], va_raw["full_cls"], va_raw["sahi_pose"],
        va_raw["sahi_traj"], va_raw["sahi_matched"], va_raw["sahi_scores"], 0.25,
    )
    tr_pose = _pose_kin_batched(tr_p_raw)
    va_pose = _pose_kin_batched(va_p_raw)

    print("[Full Approach 4 Dev] Building smooth bounded 4D Scene-Zone features (per-video & wall-clock camstream)...", flush=True)
    tr_4d_vid = build_causal_smooth_4d_features(
        tr_raw["video_ids"], tr_raw["cameras"], tr_raw["start_frames"], tr_t, tr_m, stream_by_camera=False
    )
    va_4d_vid = build_causal_smooth_4d_features(
        va_raw["video_ids"], va_raw["cameras"], va_raw["start_frames"], va_t, va_m, stream_by_camera=False
    )
    tr_4d_cam = build_causal_smooth_4d_features(
        tr_raw["video_ids"], tr_raw["cameras"], tr_raw["start_frames"], tr_t, tr_m, stream_by_camera=True
    )
    va_4d_cam = build_causal_smooth_4d_features(
        va_raw["video_ids"], va_raw["cameras"], va_raw["start_frames"], va_t, va_m, stream_by_camera=True
    )

    specs = [
        ("B0_v2e_baseline", None, 0.0, "camstream", False),
        ("D1_smooth4d_video_drop25", tr_4d_vid, 0.25, "per_video", True),
        ("D2_smooth4d_camstream_drop25", tr_4d_cam, 0.25, "camstream", True),
        ("D3_smooth4d_camstream_drop40", tr_4d_cam, 0.40, "camstream", True),
    ]

    ablation: list[dict[str, Any]] = []
    for name, tr_sc, drop, preg, save_ck in specs:
        r = train_and_eval_variant(
            name=name,
            tr_c=tr_c, va_c=va_c, tr_t=tr_t, va_t=va_t, tr_p=tr_pose, va_p=va_pose,
            tr_sc=tr_sc, va_sc_video=va_4d_vid if tr_sc is not None else None,
            va_sc_cam=va_4d_cam if tr_sc is not None else None,
            y_tr=tr_raw["y"], y_va=va_raw["y"],
            tr_cams=tr_raw["cameras"], va_cams=va_raw["cameras"], va_bkts=va_raw["size_buckets"],
            classes=classes, device=device, map_dropout=drop, seed=SEED,
            primary_eval_regime=preg, save_checkpoint=save_ck,
        )
        ablation.append(r)

    b0 = ablation[0]
    b0_preds = b0["regimes"]["camstream"]["_preds"]
    b0_top1 = b0["regimes"]["camstream"]["top1_pct"]
    b0["regimes"]["camstream"]["macro_f1_pct"]

    for r in ablation[1:]:
        r["vs_b0_ci95"] = {}
        for reg_name in ("cold_start", "per_video", "camstream"):
            b = paired_video_bootstrap(
                va_raw["y"], r["regimes"][reg_name]["_preds"], b0_preds, va_raw["video_ids"], n_cls, n_iters=BOOTSTRAP_ITERS
            )
            r["vs_b0_ci95"][reg_name] = {
                "delta_top1_pct": round(100.0 * b["acc_diff"], 2),
                "top1_ci95": [round(100.0 * b["acc_ci95"][0], 2), round(100.0 * b["acc_ci95"][1], 2)],
                "delta_macro_f1_pct": round(100.0 * b["macro_f1_diff"], 2),
                "macro_f1_ci95": [round(100.0 * b["macro_f1_ci95"][0], 2), round(100.0 * b["macro_f1_ci95"][1], 2)],
            }
        pm = r["vs_b0_ci95"][r["primary_regime"]]
        cm = r["vs_b0_ci95"]["cold_start"]
        print(
            f"  [CI95 {r['name']} vs B0] {r['primary_regime']}: dTop1={pm['delta_top1_pct']:+.2f} {pm['top1_ci95']} "
            f"dF1={pm['delta_macro_f1_pct']:+.2f} {pm['macro_f1_ci95']} | "
            f"cold_start: dTop1={cm['delta_top1_pct']:+.2f} dF1={cm['delta_macro_f1_pct']:+.2f}",
            flush=True,
        )

    # Select dev winner by combined_pct on its primary regime (subject to cold-start & causality sanity)
    candidates = ablation[1:]
    winner = max(candidates, key=lambda r: r["regimes"][r["primary_regime"]]["combined_pct"])
    w_reg = winner["primary_regime"]
    w_ci = winner["vs_b0_ci95"][w_reg]
    w_cold = winner["regimes"]["cold_start"]
    w_g509 = winner["regimes"][w_reg]["per_camera"]["G509"]["top1"]
    b0_g509 = b0["regimes"]["camstream"]["per_camera"]["G509"]["top1"]

    dev_gate_pass = bool(
        w_ci["macro_f1_ci95"][0] > 0.0
        and w_ci["delta_top1_pct"] >= 0.0
        and w_cold["top1_pct"] >= (b0_top1 - 0.6)
        and winner["max_causality_diff"] < 1e-5
    )

    # 3-seed stability verification on the winning config vs B0 (seeds 11 and 22; SEED already done!)
    print(f"\n[Full Approach 4 Dev] Running 3-seed stability check for winner `{winner['name']}` vs `B0_v2e_baseline`...", flush=True)
    seed_runs_b0 = [b0]
    seed_runs_win = [winner]
    w_tr_sc = tr_4d_vid if winner["name"] == "D1_smooth4d_video_drop25" else tr_4d_cam
    for extra_seed in (11, 22):
        rb = train_and_eval_variant(
            name="B0_v2e_baseline",
            tr_c=tr_c, va_c=va_c, tr_t=tr_t, va_t=va_t, tr_p=tr_pose, va_p=va_pose,
            tr_sc=None, va_sc_video=None, va_sc_cam=None,
            y_tr=tr_raw["y"], y_va=va_raw["y"],
            tr_cams=tr_raw["cameras"], va_cams=va_raw["cameras"], va_bkts=va_raw["size_buckets"],
            classes=classes, device=device, map_dropout=0.0, seed=extra_seed,
            primary_eval_regime="camstream", save_checkpoint=False,
        )
        rw = train_and_eval_variant(
            name=winner["name"],
            tr_c=tr_c, va_c=va_c, tr_t=tr_t, va_t=va_t, tr_p=tr_pose, va_p=va_pose,
            tr_sc=w_tr_sc, va_sc_video=va_4d_vid, va_sc_cam=va_4d_cam,
            y_tr=tr_raw["y"], y_va=va_raw["y"],
            tr_cams=tr_raw["cameras"], va_cams=va_raw["cameras"], va_bkts=va_raw["size_buckets"],
            classes=classes, device=device, map_dropout=winner["map_dropout"], seed=extra_seed,
            primary_eval_regime=w_reg, save_checkpoint=False,
        )
        seed_runs_b0.append(rb)
        seed_runs_win.append(rw)

    b0_t1_s = [r["regimes"]["camstream"]["top1_pct"] for r in seed_runs_b0]
    b0_f1_s = [r["regimes"]["camstream"]["macro_f1_pct"] for r in seed_runs_b0]
    w_t1_s = [r["regimes"][w_reg]["top1_pct"] for r in seed_runs_win]
    w_f1_s = [r["regimes"][w_reg]["macro_f1_pct"] for r in seed_runs_win]
    w_cold_t1_s = [r["regimes"]["cold_start"]["top1_pct"] for r in seed_runs_win]
    w_cold_f1_s = [r["regimes"]["cold_start"]["macro_f1_pct"] for r in seed_runs_win]

    seed_summary = {
        "seeds": [SEED, 11, 22],
        "b0_top1_mean_std": [round(float(np.mean(b0_t1_s)), 2), round(float(np.std(b0_t1_s)), 2)],
        "b0_f1_mean_std": [round(float(np.mean(b0_f1_s)), 2), round(float(np.std(b0_f1_s)), 2)],
        "winner_name": winner["name"],
        "winner_regime": w_reg,
        "winner_top1_mean_std": [round(float(np.mean(w_t1_s)), 2), round(float(np.std(w_t1_s)), 2)],
        "winner_f1_mean_std": [round(float(np.mean(w_f1_s)), 2), round(float(np.std(w_f1_s)), 2)],
        "winner_cold_top1_mean_std": [round(float(np.mean(w_cold_t1_s)), 2), round(float(np.std(w_cold_t1_s)), 2)],
        "winner_cold_f1_mean_std": [round(float(np.mean(w_cold_f1_s)), 2), round(float(np.std(w_cold_f1_s)), 2)],
        "per_seed_deltas_top1": [round(w - b, 2) for w, b in zip(w_t1_s, b0_t1_s)],
        "per_seed_deltas_f1": [round(w - b, 2) for w, b in zip(w_f1_s, b0_f1_s)],
        "all_3_seeds_beat_b0_f1": all(w > b for w, b in zip(w_f1_s, b0_f1_s)),
        "all_3_seeds_beat_b0_top1": all(w > b for w, b in zip(w_t1_s, b0_t1_s)),
    }
    print(f"[3-Seed Summary] {json.dumps(seed_summary)}", flush=True)

    # Per-class F1 diff between winner and B0 (seed=SEED)
    b0_cf1 = b0["regimes"]["camstream"]["per_class_f1"]
    w_cf1 = winner["regimes"][w_reg]["per_class_f1"]
    class_diffs = sorted(
        [(c, round(w_cf1.get(c, 0.0) - b0_cf1.get(c, 0.0), 2), b0_cf1.get(c, 0.0), w_cf1.get(c, 0.0)) for c in b0_cf1],
        key=lambda x: x[1],
        reverse=True,
    )

    ckpt_path = OUT_DIR / "r1_v3_scene4d_dev_winner.pt"
    if dev_gate_pass and "_checkpoint" in winner:
        torch.save(winner["_checkpoint"], ckpt_path)
        print(f"[DEV GATE PASSED] Locked winner checkpoint -> {ckpt_path}", flush=True)
    else:
        print(f"[DEV GATE HELD] dev_gate_pass={dev_gate_pass} (w_ci={w_ci}, cold={w_cold['top1_pct']} vs b0={b0_top1})", flush=True)

    def _strip(r: dict[str, Any]) -> dict[str, Any]:
        out = {k: v for k, v in r.items() if not k.startswith("_")}
        out["regimes"] = {
            rk: {mk: mv for mk, mv in rv.items() if not mk.startswith("_")}
            for rk, rv in r["regimes"].items()
        }
        return out

    report = {
        "dev_gate_pass": dev_gate_pass,
        "winner_name": winner["name"],
        "winner_checkpoint": str(ckpt_path) if dev_gate_pass else None,
        "g509_baseline_vs_winner": [b0_g509, w_g509],
        "ablation": [_strip(r) for r in ablation],
        "three_seed_stability": seed_summary,
        "per_class_f1_deltas": [
            {"class": c, "delta_f1": d, "b0_f1": b, "winner_f1": w} for c, d, b, w in class_diffs
        ],
    }
    (OUT_DIR / "meva_dev_smooth4d_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Markdown summary
    md = [
        "# Approach #4 Full MEVA Dev Ablation — Smooth Bounded `4D` Scene-Zone Memory (`0` Test Touch)",
        "",
        f"- **Dev Gate Status:** `{'PASS -> LOCKED FOR ONE-SHOT TEST' if dev_gate_pass else 'HOLD'}` (`winner={winner['name']}`, `max_causality_diff={winner['max_causality_diff']:.1e}`)",
        f"- **3-Seed Stability (`{seed_summary['seeds']}`):**",
        f"  - `B0_v2e_baseline`: Top-1 **`{seed_summary['b0_top1_mean_std'][0]:.2f} ± {seed_summary['b0_top1_mean_std'][1]:.2f}%`**, Macro-F1 **`{seed_summary['b0_f1_mean_std'][0]:.2f} ± {seed_summary['b0_f1_mean_std'][1]:.2f}%`**",
        f"  - `{winner['name']}` (`{w_reg}`): Top-1 **`{seed_summary['winner_top1_mean_std'][0]:.2f} ± {seed_summary['winner_top1_mean_std'][1]:.2f}%`**, Macro-F1 **`{seed_summary['winner_f1_mean_std'][0]:.2f} ± {seed_summary['winner_f1_mean_std'][1]:.2f}%`** (per-seed ΔF1: `{seed_summary['per_seed_deltas_f1']}`)",
        f"  - `{winner['name']}` (`cold_start scene=0`): Top-1 **`{seed_summary['winner_cold_top1_mean_std'][0]:.2f} ± {seed_summary['winner_cold_top1_mean_std'][1]:.2f}%`**, Macro-F1 **`{seed_summary['winner_cold_f1_mean_std'][0]:.2f} ± {seed_summary['winner_cold_f1_mean_std'][1]:.2f}%`**",
        "",
        "## 1. Main Dev Ablation (Seed 20261202, 5 Unseen Dev Cameras / 6,006 Events)",
        "",
        "| Variant | Regime | Top-1% | Macro-F1% | ΔTop-1 (CI95) | ΔF1 (CI95) | ECE | Small Top-1/F1 | G509 | G639 |",
        "|---|---|---:|---:|---|---|---:|---|---:|---:|",
    ]
    for r in ablation:
        reg_list = ["camstream"] if r["scene_dim"] == 0 else ["cold_start", "per_video", "camstream"]
        for reg in reg_list:
            m = r["regimes"][reg]
            ci = r.get("vs_b0_ci95", {}).get(reg)
            dt = f"{ci['delta_top1_pct']:+.2f} `[{ci['top1_ci95'][0]:+.2f}, {ci['top1_ci95'][1]:+.2f}]`" if ci else "—"
            df = f"{ci['delta_macro_f1_pct']:+.2f} `[{ci['macro_f1_ci95'][0]:+.2f}, {ci['macro_f1_ci95'][1]:+.2f}]`" if ci else "—"
            sm = m["per_size"]["small"]
            md.append(
                f"| `{r['name']}` | `{reg}` | **{m['top1_pct']:.2f}** | **{m['macro_f1_pct']:.2f}** | {dt} | {df} "
                f"| {m['ece']:.4f} | {sm['top1']:.2f} / {sm['f1']:.2f} "
                f"| {m['per_camera']['G509']['top1']:.2f} | {m['per_camera']['G639']['top1']:.2f} |"
            )

    md.extend(["", "## 2. Top Per-Class Macro-F1 Gains & Regressions (Winner vs B0)", "", "| Class | B0 F1% | Winner F1% | ΔF1 |", "|---|---:|---:|---:|"])
    for c, d, b, w in class_diffs[:6] + class_diffs[-4:]:
        md.append(f"| `{c}` | {b:.2f} | {w:.2f} | **{d:+.2f}** |")

    (OUT_DIR / "MEVA_DEV_SMOOTH4D_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Full Approach 4 Dev] Saved report -> {OUT_DIR / 'MEVA_DEV_SMOOTH4D_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
