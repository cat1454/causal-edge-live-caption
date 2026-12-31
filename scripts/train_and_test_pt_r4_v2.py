r"""Phase 0.1 — Retrain strictly causal R4 v2 on R1 v3 OOF (`SAHI + ViTPose + Smooth 4D`) & Gated One-Shot Test.

Addresses peer-review Critique 1c:
  1. `R4 v1` (`output/pt_n3/r4_causal_trained.pt`) was trained on OOF probabilities of `R1 v1`, so pairing
     `R4 v1` directly with `R1 v3` introduces an input calibration/distribution shift.
  2. Phase A (`train` 14 cams -> `validation` 5 unseen cams, `0` test touch):
       - Computes strictly OOF per-step sequences `[N, 8, C]` for `R1 v3` (using exact `fold["iv_cameras"]`
         on `sahi_tight + ViTPose + sahi_traj + smooth_4d_camstream`) + OOF `R2` + OOF `R3`.
       - Trains 4-fold camera-grouped `R4 v2` strictly inside the 14 training cameras; tunes `boundary_thresh`
         and `unknown_thresh` strictly on internal OOF.
       - Benchmarks on 5 unseen dev cameras under BOTH `stitched_ep12` (`max_events_per_tl=12`, apples-to-apples
         with N3) AND `full_video_stream` (`max_events_per_tl=9999`, unchunked 5-min video timelines), including
         an explicit audit of `r4_v1_mismatched` vs `r4_v2_retrained`.
  3. Phase B (ONLY if Dev Gate passes and `TEST_RUN_DONE.txt` does not exist):
       - Runs ONE-SHOT evaluation on `D:/datasets/meva_full_sahi_pose_test` (291 videos / 5,011 events /
         5 unseen test cameras `G326, G340, G341, G420, G423`) under both timeline protocols and locks
         `output/pt_r4_v2/official_test/TEST_RUN_DONE.txt`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from online_lvc_pt.r1_model import R1Config, R1PersonActionHead, apply_temperature
from online_lvc_pt.r2_interaction import R2Config, R2ObjectInteractionHead
from online_lvc_pt.r3_attributes import R3CarryAttributeHead, R3CarryConfig
from online_lvc_pt.r4_state_model import (
    R4Config,
    R4StateBoundaryModel,
    causal_ema_hysteresis_decode,
    causal_median_filter_decode,
    decode_r4_online,
    evaluate_timeline_predictions,
    match_boundaries_1to1,
)
from online_lvc_pt.scene_memory import build_causal_smooth_4d_features
from scripts.eval_pt_n0_meva_probe import BOOTSTRAP_ITERS, SEED
from scripts.fetch_meva_kf1_subset import LABELS
from scripts.train_pt_n3_r4 import (
    _pad_batch,
    build_chronological_timelines,
    duration_frames_to_ticks,
    verify_r4_strict_causality,
)
from scripts.train_pt_r1_meva_sahi_pose_v2 import (
    _pose_kin_batched,
    causal_fill_sahi_pose_with_thresh,
)

ROOT = Path(__file__).resolve().parents[1]
TRAINVAL_DIR = Path("D:/datasets/meva_full_sahi_pose_trainval")
TEST_DIR = Path("D:/datasets/meva_full_sahi_pose_test")
R1_V3_CKPT = ROOT / "output/pt_scene_memory_full/r1_v3_scene4d_dev_winner.pt"
R2_CKPT = ROOT / "output/pt_n2/r2_late_gated_det.pt"
R3_CKPT = ROOT / "output/pt_n2/r3_causal_temporal_det.pt"
R4_V1_CKPT = ROOT / "output/pt_n3/r4_causal_trained.pt"
OUT_DIR = ROOT / "output/pt_r4_v2"


def load_sahi_pose_split_events(features_dir: Path, allowed_splits: tuple[str, ...]) -> dict[str, Any]:
    classes = sorted(LABELS)
    c2i = {c: i for i, c in enumerate(classes)}
    buckets: dict[str, list[dict[str, Any]]] = {sp: [] for sp in allowed_splits}

    for p in sorted(features_dir.glob("*.npz")):
        if ".tmp" in p.name:
            continue
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"]))
            sp = meta["split"]
            if "test_new_camera" not in allowed_splits and sp == "test_new_camera":
                raise RuntimeError(f"Zero-leakage violation: test_new_camera file {p.name} inside trainval dir!")
            if sp not in buckets:
                continue
            full_c = d["full_cls"].astype(np.float32)
            st = d["sahi_tight"].astype(np.float32)
            sp_raw = d["sahi_pose"].astype(np.float32)
            strj = d["sahi_traj"].astype(np.float32)
            sm = d["sahi_matched"].astype(bool)
            ssc = d["sahi_scores"].astype(np.float32)

            c_fill, p_fill, t_fill, eff_m = causal_fill_sahi_pose_with_thresh(
                st, full_c, sp_raw, strj, sm, ssc, 0.25
            )
            for i, ev in enumerate(meta["events"]):
                buckets[sp].append(
                    {
                        "video_id": meta["video_id"],
                        "camera": meta["camera"],
                        "lo": int(ev["lo"]),
                        "hi": int(ev["hi"]),
                        "y": c2i[ev["label"]],
                        "det_cls": c_fill[i],
                        "pose_raw": p_fill[i],
                        "det_traj": t_fill[i],
                        "det_matched": eff_m[i],
                        "det_valid": eff_m[i].astype(np.float32),
                    }
                )
    return {
        "classes": classes,
        **{sp: buckets[sp] for sp in allowed_splits},
        **{f"{sp}_cameras": sorted({r["camera"] for r in buckets[sp]}) for sp in allowed_splits},
    }


@torch.no_grad()
def extract_r1_v3_r2_r3_sequences(
    rows: list[dict[str, Any]],
    is_train_oof: bool,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal `[N, 8, C]` probabilities for R1 v3 (with Smooth 4D), R2, and R3."""
    n_ev = len(rows)
    x_c = np.stack([r["det_cls"] for r in rows], axis=0)
    x_p_raw = np.stack([r["pose_raw"] for r in rows], axis=0)
    x_t = np.stack([r["det_traj"] for r in rows], axis=0)
    x_m = np.stack([r["det_matched"] for r in rows], axis=0)
    x_v = np.stack([r["det_valid"] for r in rows], axis=0)
    x_p = _pose_kin_batched(x_p_raw)

    vids = [r["video_id"] for r in rows]
    cams = [r["camera"] for r in rows]
    starts = [r["lo"] for r in rows]
    x_sc = build_causal_smooth_4d_features(vids, cams, starts, x_t, x_m, stream_by_camera=True)

    # 1. R1 v3
    ck1 = torch.load(R1_V3_CKPT, map_location="cpu", weights_only=False)
    cfg1 = R1Config(**ck1["config"])
    t1 = float(ck1["oof_temperature"])
    if is_train_oof:
        r1_lg = np.zeros((n_ev, x_c.shape[1], cfg1.num_classes), dtype=np.float32)
        covered = np.zeros((n_ev,), dtype=bool)
        for fold in ck1["folds"]:
            iv_set = set(fold["iv_cameras"])
            iv_idx = np.array([i for i, c in enumerate(cams) if c in iv_set], dtype=np.int64)
            if len(iv_idx) == 0:
                continue
            covered[iv_idx] = True
            model = R1PersonActionHead(cfg1).to(device).eval()
            model.load_state_dict({k: v.to(device) for k, v in fold["state_dict"].items()})
            xc_n = (x_c[iv_idx] - fold["clip_mean"]) / fold["clip_std"]
            xp_n = (x_p[iv_idx] - fold["pose_mean"]) / fold["pose_std"]
            for s in range(0, len(iv_idx), 256):
                sl = slice(s, s + 256)
                lg = model.forward_sequence(
                    torch.from_numpy(xc_n[sl]).to(device),
                    torch.from_numpy(x_t[iv_idx[sl]]).to(device),
                    torch.from_numpy(xp_n[sl]).to(device),
                    scene_seq=torch.from_numpy(x_sc[iv_idx[sl]]).to(device),
                )["logits"].float().cpu().numpy()
                r1_lg[iv_idx[sl]] = lg
        if not bool(covered.all()):
            raise RuntimeError(f"OOF coverage incomplete for R1 v3: {int((~covered).sum())} events uncovered!")
    else:
        f_outs = []
        for fold in ck1["folds"]:
            model = R1PersonActionHead(cfg1).to(device).eval()
            model.load_state_dict({k: v.to(device) for k, v in fold["state_dict"].items()})
            xc_n = (x_c - fold["clip_mean"]) / fold["clip_std"]
            xp_n = (x_p - fold["pose_mean"]) / fold["pose_std"]
            buf = []
            for s in range(0, n_ev, 256):
                sl = slice(s, s + 256)
                buf.append(
                    model.forward_sequence(
                        torch.from_numpy(xc_n[sl]).to(device),
                        torch.from_numpy(x_t[sl]).to(device),
                        torch.from_numpy(xp_n[sl]).to(device),
                        scene_seq=torch.from_numpy(x_sc[sl]).to(device),
                    )["logits"].float().cpu().numpy()
                )
            f_outs.append(np.concatenate(buf, axis=0))
        r1_lg = np.mean(f_outs, axis=0)
    r1_p = apply_temperature(r1_lg.reshape(-1, cfg1.num_classes), t1).reshape(r1_lg.shape)

    # 2. R2 & R3 (using their exact camera-modulo-4 OOF fold mapping from train_pt_n2_r2_r3.py)
    uniq_cams = sorted(set(cams))
    c2f = {c: i % 4 for i, c in enumerate(uniq_cams)}
    cam_fold_arr = np.array([c2f[c] for c in cams], dtype=np.int64)

    ck2 = torch.load(R2_CKPT, map_location="cpu", weights_only=False)
    cfg2 = R2Config(**ck2["config"])
    t2 = float(ck2.get("temperature_oof", 1.0))
    if is_train_oof:
        r2_lg = np.zeros((n_ev, x_c.shape[1], cfg2.num_classes), dtype=np.float32)
        for fi, fold in enumerate(ck2["folds"]):
            iv_idx = np.where(cam_fold_arr == fi)[0]
            if len(iv_idx) == 0:
                continue
            model = R2ObjectInteractionHead(cfg2).to(device).eval()
            model.load_state_dict({k: v.to(device) for k, v in fold["state_dict"].items()})
            xc_n = (x_c[iv_idx] - np.asarray(fold["clip_mean"], dtype=np.float32)) / np.asarray(fold["clip_std"], dtype=np.float32)
            for s in range(0, len(iv_idx), 256):
                sl = slice(s, s + 256)
                r2_lg[iv_idx[sl]] = model.forward_sequence(
                    torch.from_numpy(xc_n[sl]).to(device),
                    torch.from_numpy(x_t[iv_idx[sl]]).to(device),
                    valid_mask=torch.from_numpy(x_v[iv_idx[sl]]).to(device),
                )["logits"].float().cpu().numpy()
    else:
        f_outs2 = []
        for fold in ck2["folds"]:
            model = R2ObjectInteractionHead(cfg2).to(device).eval()
            model.load_state_dict({k: v.to(device) for k, v in fold["state_dict"].items()})
            xc_n = (x_c - np.asarray(fold["clip_mean"], dtype=np.float32)) / np.asarray(fold["clip_std"], dtype=np.float32)
            buf = []
            for s in range(0, n_ev, 256):
                sl = slice(s, s + 256)
                buf.append(
                    model.forward_sequence(
                        torch.from_numpy(xc_n[sl]).to(device),
                        torch.from_numpy(x_t[sl]).to(device),
                        valid_mask=torch.from_numpy(x_v[sl]).to(device),
                    )["logits"].float().cpu().numpy()
                )
            f_outs2.append(np.concatenate(buf, axis=0))
        r2_lg = np.mean(f_outs2, axis=0)
    r2_p = apply_temperature(r2_lg.reshape(-1, cfg2.num_classes), t2).reshape(r2_lg.shape)

    ck3 = torch.load(R3_CKPT, map_location="cpu", weights_only=False)
    cfg3 = R3CarryConfig(**ck3["config"])
    if is_train_oof:
        r3_p = np.zeros((n_ev, x_c.shape[1], cfg3.num_attrs), dtype=np.float32)
        for fi, fold in enumerate(ck3["folds"]):
            iv_idx = np.where(cam_fold_arr == fi)[0]
            if len(iv_idx) == 0:
                continue
            model = R3CarryAttributeHead(cfg3).to(device).eval()
            model.load_state_dict({k: v.to(device) for k, v in fold["state_dict"].items()})
            xc_n = (x_c[iv_idx] - np.asarray(fold["clip_mean"], dtype=np.float32)) / np.asarray(fold["clip_std"], dtype=np.float32)
            for s in range(0, len(iv_idx), 256):
                sl = slice(s, s + 256)
                r3_p[iv_idx[sl]] = torch.sigmoid(model.forward_sequence(torch.from_numpy(xc_n[sl]).to(device))["logits"].float()).cpu().numpy()
    else:
        f_outs3 = []
        for fold in ck3["folds"]:
            model = R3CarryAttributeHead(cfg3).to(device).eval()
            model.load_state_dict({k: v.to(device) for k, v in fold["state_dict"].items()})
            xc_n = (x_c - np.asarray(fold["clip_mean"], dtype=np.float32)) / np.asarray(fold["clip_std"], dtype=np.float32)
            buf = []
            for s in range(0, n_ev, 256):
                sl = slice(s, s + 256)
                buf.append(torch.sigmoid(model.forward_sequence(torch.from_numpy(xc_n[sl]).to(device))["logits"].float()).cpu().numpy())
            f_outs3.append(np.concatenate(buf, axis=0))
        r3_p = np.mean(f_outs3, axis=0)

    return r1_p, r2_p, r3_p


@torch.no_grad()
def evaluate_all_methods_on_timelines(
    tls: list[dict[str, Any]],
    r4_v2_models: list[R4StateBoundaryModel],
    tb_v2: float,
    tu_v2: float,
    r4_v1_models: list[R4StateBoundaryModel],
    tb_v1: float,
    tu_v1: float,
    device: str,
) -> dict[str, Any]:
    methods: dict[str, dict[str, Any]] = {}
    preds: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}

    # 1. Non-learned causal baselines
    raw_l, raw_b = [], []
    for t in tls:
        p = t["r1_probs"].argmax(axis=1)
        b = np.zeros(len(p), dtype=bool)
        b[1:] = p[1:] != p[:-1]
        raw_l.append(p)
        raw_b.append(b)
    methods["raw_r1_argmax"] = evaluate_timeline_predictions(tls, raw_l, raw_b)
    preds["raw_r1_argmax"] = (raw_l, raw_b)

    for w in (3, 5):
        ml, mb = [], []
        for t in tls:
            p, b = causal_median_filter_decode(t["r1_probs"], window=w)
            ml.append(p)
            mb.append(b)
        k = f"causal_median_w{w}"
        methods[k] = evaluate_timeline_predictions(tls, ml, mb)
        preds[k] = (ml, mb)

    el, eb = [], []
    for t in tls:
        p, b, _ = causal_ema_hysteresis_decode(t["r1_probs"])
        el.append(p)
        eb.append(b)
    methods["causal_ema_hysteresis"] = evaluate_timeline_predictions(tls, el, eb)
    preds["causal_ema_hysteresis"] = (el, eb)

    # 2. Old R4 v1 (mismatched: trained on R1 v1 OOF, fed R1 v3 inputs)
    v1_st, v1_l, v1_b = [], [], []
    for tl in tls:
        obs_t = torch.from_numpy(tl["obs"][None]).to(device)
        sp = np.mean([F.softmax(m(obs_t)["state_logits"][0], dim=-1).cpu().numpy() for m in r4_v1_models], axis=0)
        bp = np.mean([torch.sigmoid(m(obs_t)["boundary_logits"][0]).cpu().numpy() for m in r4_v1_models], axis=0)
        pl, pb = decode_r4_online(sp, bp, boundary_thresh=tb_v1, min_dwell=4, segment_pool=True)
        v1_st.append(sp)
        v1_l.append(pl)
        v1_b.append(pb)
    methods["r4_v1_mismatched"] = evaluate_timeline_predictions(tls, v1_l, v1_b, pred_probs_list=v1_st, unknown_thresh=tu_v1)
    preds["r4_v1_mismatched"] = (v1_l, v1_b)

    # 3. Retrained R4 v2 (matched to R1 v3 OOF)
    v2_st, v2_raw_l, v2_raw_b, v2_l, v2_b = [], [], [], [], []
    for tl in tls:
        obs_t = torch.from_numpy(tl["obs"][None]).to(device)
        sp = np.mean([F.softmax(m(obs_t)["state_logits"][0], dim=-1).cpu().numpy() for m in r4_v2_models], axis=0)
        bp = np.mean([torch.sigmoid(m(obs_t)["boundary_logits"][0]).cpu().numpy() for m in r4_v2_models], axis=0)
        pl0, pb0 = decode_r4_online(sp, bp, boundary_thresh=tb_v2, min_dwell=4, segment_pool=False)
        pl, pb = decode_r4_online(sp, bp, boundary_thresh=tb_v2, min_dwell=4, segment_pool=True)
        v2_st.append(sp)
        v2_raw_l.append(pl0)
        v2_raw_b.append(pb0)
        v2_l.append(pl)
        v2_b.append(pb)
    methods["r4_v2_no_pool"] = evaluate_timeline_predictions(tls, v2_raw_l, v2_raw_b)
    preds["r4_v2_no_pool"] = (v2_raw_l, v2_raw_b)
    methods["r4_v2_retrained"] = evaluate_timeline_predictions(tls, v2_l, v2_b, pred_probs_list=v2_st, unknown_thresh=tu_v2)
    preds["r4_v2_retrained"] = (v2_l, v2_b)

    comparisons = {
        lbl: paired_video_bootstrap_r4(tls, preds[a], preds[b])
        for lbl, a, b in (
            ("r4_v2_retrained vs raw_r1_argmax", "r4_v2_retrained", "raw_r1_argmax"),
            ("r4_v2_retrained vs causal_median_w3", "r4_v2_retrained", "causal_median_w3"),
            ("r4_v2_retrained vs causal_ema_hysteresis", "r4_v2_retrained", "causal_ema_hysteresis"),
            ("r4_v2_retrained vs r4_v1_mismatched", "r4_v2_retrained", "r4_v1_mismatched"),
        )
    }
    return {"n_timelines": len(tls), "n_ticks": sum(len(t["y_step"]) for t in tls), "methods": methods, "comparisons": comparisons}


def _per_timeline_stats(
    timelines: list[dict[str, Any]],
    pred_labels_list: list[np.ndarray],
    pred_bounds_list: list[np.ndarray],
) -> np.ndarray:
    """Exact additive sufficient statistics per timeline: `[tp1, fp1, fn1, corr, tot, flips, pairs]`."""
    out = np.zeros((len(timelines), 7), dtype=np.int64)
    for idx, (tl, p_lbl, p_bnd) in enumerate(zip(timelines, pred_labels_list, pred_bounds_list, strict=True)):
        y = tl["y_step"]
        ev_id = tl["event_slot"]
        true_b = [int(t) for t in range(1, len(y)) if bool(tl["b_step"][t])]
        pred_b = [int(t) for t in range(1, len(y)) if bool(p_bnd[t])]
        tp1, fp1, fn1 = match_boundaries_1to1(true_b, pred_b, tol=1)
        corr = int(np.sum(y == p_lbl))
        tot = len(y)
        same_ev = ev_id[1:] == ev_id[:-1]
        pairs = int(np.sum(same_ev))
        flips = int(np.sum(same_ev & (p_lbl[1:] != p_lbl[:-1])))
        out[idx] = (tp1, fp1, fn1, corr, tot, flips, pairs)
    return out


def paired_video_bootstrap_r4(
    timelines: list[dict[str, Any]],
    pred_a: tuple[list[np.ndarray], list[np.ndarray]],
    pred_b: tuple[list[np.ndarray], list[np.ndarray]],
    n_iters: int = BOOTSTRAP_ITERS,
) -> dict[str, Any]:
    """Mathematically exact vectorized paired video bootstrap (identical to `train_pt_n3_r4.paired_video_bootstrap_r4`)."""
    by_vid: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(timelines):
        by_vid[t["video_id"]].append(i)
    groups = list(by_vid.values())
    sa_tl = _per_timeline_stats(timelines, pred_a[0], pred_a[1])
    sb_tl = _per_timeline_stats(timelines, pred_b[0], pred_b[1])
    sa_v = np.stack([sa_tl[g].sum(axis=0) for g in groups], axis=0).astype(np.float64)
    sb_v = np.stack([sb_tl[g].sum(axis=0) for g in groups], axis=0).astype(np.float64)

    def _metrics_from_sums(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tp, fp, fn, corr, tot, flips, pairs = [s[..., k] for k in range(7)]
        p = tp / np.maximum(1.0, tp + fp)
        r = tp / np.maximum(1.0, tp + fn)
        f1 = np.where((p + r) > 0.0, 2.0 * p * r / np.maximum(1e-12, p + r), 0.0)
        acc = corr / np.maximum(1.0, tot)
        flk = flips / np.maximum(1.0, pairs)
        return f1, acc, flk

    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(groups), size=(n_iters, len(groups)))
    fa, aa, la = _metrics_from_sums(sa_v[draws].sum(axis=1))
    fb, ab, lb = _metrics_from_sums(sb_v[draws].sum(axis=1))
    bf1_d, acc_d, flk_d = fa - fb, aa - ab, la - lb

    oa_f, oa_a, oa_l = _metrics_from_sums(sa_v.sum(axis=0))
    ob_f, ob_a, ob_l = _metrics_from_sums(sb_v.sum(axis=0))
    return {
        "boundary_f1_tol1_diff": round(float(oa_f - ob_f), 4),
        "boundary_f1_tol1_ci95": [round(float(np.percentile(bf1_d, 2.5)), 4), round(float(np.percentile(bf1_d, 97.5)), 4)],
        "step_acc_diff": round(float(oa_a - ob_a), 4),
        "step_acc_ci95": [round(float(np.percentile(acc_d, 2.5)), 4), round(float(np.percentile(acc_d, 97.5)), 4)],
        "flicker_diff": round(float(oa_l - ob_l), 4),
        "flicker_ci95": [round(float(np.percentile(flk_d, 2.5)), 4), round(float(np.percentile(flk_d, 97.5)), 4)],
    }


def _fmt_protocol_table(title: str, block: dict[str, Any]) -> list[str]:
    lines = [
        f"### {title} (`{block['n_timelines']}` timelines / `{block['n_ticks']}` ticks)",
        "",
        "| Method | Bound-F1 (±1) | Bound-F1 (±2) | Step Top-1 | Step Macro-F1 | Flicker ↓ | Seg Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in block["methods"].items():
        lines.append(
            f"| `{name}` | **{100 * m['boundary_tol1']['f1']:.2f}%** | **{100 * m['boundary_tol2']['f1']:.2f}%** "
            f"| **{100 * m['step_top1_acc']:.2f}%** | **{100 * m['step_macro_f1']:.2f}%** "
            f"| **{100 * m['intra_event_flicker']:.2f}%** | {m['seg_count_ratio']:.2f}x |"
        )
    lines.append("")
    for lbl, c in block["comparisons"].items():
        lines.append(
            f"- **{lbl}**: ΔBound-F1(±1) `{100 * c['boundary_f1_tol1_diff']:+.2f} pp` "
            f"`[{100 * c['boundary_f1_tol1_ci95'][0]:+.2f}, {100 * c['boundary_f1_tol1_ci95'][1]:+.2f}]` | "
            f"ΔStep-Acc `{100 * c['step_acc_diff']:+.2f} pp` "
            f"`[{100 * c['step_acc_ci95'][0]:+.2f}, {100 * c['step_acc_ci95'][1]:+.2f}]` | "
            f"ΔFlicker `{100 * c['flicker_diff']:+.2f} pp` "
            f"`[{100 * c['flicker_ci95'][0]:+.2f}, {100 * c['flicker_ci95'][1]:+.2f}]`"
        )
    ab = block["methods"]["r4_v2_retrained"].get("unknown_abstention")
    if ab:
        lines.append(
            f"- **OOF `unknown` Abstention (`tau={ab['threshold']:.3f}`):** Coverage `{100 * ab['coverage']:.1f}%` "
            f"→ Selective Step Top-1 **`{100 * ab['selective_step_acc']:.2f}%`**"
        )
    lines.append("")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 0.1 R4 v2 training & gated one-shot test")
    ap.add_argument("--test-only", action="store_true", help="Skip Phase A and run Phase B one-shot test from saved Dev-passed checkpoint.")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.monotonic()

    # Load R4 v1 checkpoint for distribution-mismatch audit
    ck_v1 = torch.load(R4_V1_CKPT, map_location="cpu", weights_only=False)
    cfg_v1 = R4Config(**ck_v1["config"])
    r4_v1_models = []
    for f in ck_v1["folds"]:
        m = R4StateBoundaryModel(cfg_v1).to(device).eval()
        m.load_state_dict({k: v.to(device) for k, v in f["state_dict"].items()})
        r4_v1_models.append(m)
    tb_v1 = float(ck_v1["boundary_thresh_oof"])
    tu_v1 = float(ck_v1.get("unknown_thresh_oof", 0.59))

    ckpt_out = OUT_DIR / "r4_v2_causal_trained.pt"
    if args.test_only:
        dev_rep = json.loads((OUT_DIR / "R4_V2_DEV_REPORT.json").read_text(encoding="utf-8"))
        dev_gate_pass = bool(dev_rep["dev_gate_pass"])
        seen_cams = set(dev_rep["train_cameras"]) | set(dev_rep["val_cameras"])
        ck_v2 = torch.load(ckpt_out, map_location="cpu", weights_only=False)
        cfg_v2 = R4Config(**ck_v2["config"])
        r4_v2_models = []
        for f in ck_v2["folds"]:
            m = R4StateBoundaryModel(cfg_v2).to(device).eval()
            m.load_state_dict({k: v.to(device) for k, v in f["state_dict"].items()})
            r4_v2_models.append(m)
        best_tb = float(ck_v2["boundary_thresh_oof"])
        tau_u = float(ck_v2["unknown_thresh_oof"])
        max_caus = float(dev_rep["r4_max_causality_diff"])
        print(f"[R4 v2] Loaded saved Dev-passed ckpt {ckpt_out.name} (tb={best_tb}, tu={tau_u}, gate={dev_gate_pass})", flush=True)
    else:
        print(f"[R4 v2] Phase A: Loading MEVA 927 train+val events on {device} (0 test touch)...", flush=True)
        data = load_sahi_pose_split_events(TRAINVAL_DIR, ("train", "validation"))
        print(f"[R4 v2] Loaded train={len(data['train'])} ev (14 cams), val={len(data['validation'])} ev (5 unseen cams)", flush=True)

        tr_p1, tr_p2, tr_p3 = extract_r1_v3_r2_r3_sequences(data["train"], is_train_oof=True, device=device)
        va_p1, va_p2, va_p3 = extract_r1_v3_r2_r3_sequences(data["validation"], is_train_oof=False, device=device)

        tr_tls = build_chronological_timelines(data["train"], tr_p1, tr_p2, tr_p3, max_events_per_tl=12)
        va_tls_ep12 = build_chronological_timelines(data["validation"], va_p1, va_p2, va_p3, max_events_per_tl=12)
        va_tls_full = build_chronological_timelines(data["validation"], va_p1, va_p2, va_p3, max_events_per_tl=9999)
        print(
            f"[R4 v2] Timelines built: train_ep12={len(tr_tls)}, val_ep12={len(va_tls_ep12)}, val_full_video={len(va_tls_full)}",
            flush=True,
        )

        # Train 4-fold camera-grouped R4 v2 strictly inside train cameras
        uniq_cams = sorted({t["camera"] for t in tr_tls})
        c2f = {c: i % 4 for i, c in enumerate(uniq_cams)}
        cfg = R4Config()
        oof_st_probs: list[np.ndarray | None] = [None] * len(tr_tls)
        oof_bn_probs: list[np.ndarray | None] = [None] * len(tr_tls)
        r4_v2_models = []
        saved_folds: list[dict[str, Any]] = []
        deltas: list[float] = []
        max_caus = 0.0
        epochs, batch_size, lr = 25, 32, 8e-4

        for f in range(4):
            iv_idx = [i for i, t in enumerate(tr_tls) if c2f[t["camera"]] == f]
            tr_idx = [i for i, t in enumerate(tr_tls) if c2f[t["camera"]] != f]
            torch.manual_seed(SEED + f)
            np.random.seed(SEED + f)
            model = R4StateBoundaryModel(cfg).to(device)
            init_w = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            ce = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.05)
            pos_w = torch.tensor([6.5], device=device)
            bce = nn.BCEWithLogitsLoss(pos_weight=pos_w, reduction="none")

            best_sc, best_ep, best_st = -1.0, 1, None
            rng = np.random.default_rng(SEED + f)
            for ep in range(1, epochs + 1):
                model.train()
                order = rng.permutation(tr_idx)
                for s in range(0, len(order), batch_size):
                    batch_tls = [tr_tls[i] for i in order[s : s + batch_size]]
                    obs, y, b, m = _pad_batch(batch_tls, device)
                    out = model(obs)
                    slg, blg = out["state_logits"], out["boundary_logits"]
                    loss_ce = ce(slg.reshape(-1, cfg.num_actions), y.reshape(-1))
                    bm = m.clone()
                    bm[:, 0] = 0.0
                    loss_b = (bce(blg, b) * bm).sum() / bm.sum().clamp(min=1.0)
                    sp_prob = F.softmax(slg, dim=-1)
                    non_b = (1.0 - b[:, 1:]) * m[:, 1:] * m[:, :-1]
                    diff_p = (sp_prob[:, 1:] - sp_prob[:, :-1]).abs().sum(dim=-1)
                    loss_smooth = (diff_p * non_b).sum() / non_b.sum().clamp(min=1.0)
                    loss = loss_ce + 1.2 * loss_b + 0.35 * loss_smooth
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()

                model.eval()
                iv_tls = [tr_tls[i] for i in iv_idx]
                iv_pl, iv_pb = [], []
                with torch.no_grad():
                    for tl in iv_tls:
                        o = model(torch.from_numpy(tl["obs"][None]).to(device))
                        sp_p = F.softmax(o["state_logits"][0], dim=-1).cpu().numpy()
                        bp_p = torch.sigmoid(o["boundary_logits"][0]).cpu().numpy()
                        pl, pb = decode_r4_online(sp_p, bp_p, boundary_thresh=0.50, min_dwell=4)
                        iv_pl.append(pl)
                        iv_pb.append(pb)
                m_iv = evaluate_timeline_predictions(iv_tls, iv_pl, iv_pb)
                sc = 0.55 * m_iv["boundary_tol1"]["f1"] + 0.35 * m_iv["step_top1_acc"] - 0.10 * m_iv["intra_event_flicker"]
                if sc > best_sc:
                    best_sc, best_ep = sc, ep
                    best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            assert best_st is not None
            model.load_state_dict({k: v.to(device) for k, v in best_st.items()})
            model.eval()
            deltas.append(sum(float((v.detach().float() - init_w[k].float()).norm().item()) for k, v in model.state_dict().items() if k in init_w))
            max_caus = max(max_caus, verify_r4_strict_causality(model))
            with torch.no_grad():
                for i in iv_idx:
                    o = model(torch.from_numpy(tr_tls[i]["obs"][None]).to(device))
                    oof_st_probs[i] = F.softmax(o["state_logits"][0], dim=-1).cpu().numpy()
                    oof_bn_probs[i] = torch.sigmoid(o["boundary_logits"][0]).cpu().numpy()
            r4_v2_models.append(model)
            saved_folds.append({"state_dict": best_st, "best_epoch": best_ep})

        # Tune boundary_thresh and unknown_thresh strictly on internal OOF
        best_tb, best_oof_bf1 = 0.50, -1.0
        for tb in np.linspace(0.30, 0.75, 19):
            pl_o, pb_o = [], []
            for i in range(len(tr_tls)):
                sp_i, bp_i = oof_st_probs[i], oof_bn_probs[i]
                assert sp_i is not None and bp_i is not None
                pl, pb = decode_r4_online(sp_i, bp_i, boundary_thresh=float(tb), min_dwell=4)
                pl_o.append(pl)
                pb_o.append(pb)
            f1_o = evaluate_timeline_predictions(tr_tls, pl_o, pb_o)["boundary_tol1"]["f1"]
            if f1_o > best_oof_bf1:
                best_oof_bf1, best_tb = f1_o, float(tb)

        oof_conf = np.concatenate([p.max(axis=1) for p in oof_st_probs if p is not None])
        oof_corr = np.concatenate([(p.argmax(axis=1) == tr_tls[i]["y_step"]).astype(np.float64) for i, p in enumerate(oof_st_probs) if p is not None])
        tau_u = 0.50
        for cand in np.linspace(0.25, 0.85, 61):
            keep = oof_conf >= cand
            if keep.mean() >= 0.25 and oof_corr[keep].mean() >= 0.65:
                tau_u = round(float(cand), 3)
                break

        dev_ep12 = evaluate_all_methods_on_timelines(va_tls_ep12, r4_v2_models, best_tb, tau_u, r4_v1_models, tb_v1, tu_v1, device)
        dev_full = evaluate_all_methods_on_timelines(va_tls_full, r4_v2_models, best_tb, tau_u, r4_v1_models, tb_v1, tu_v1, device)

        c_med = dev_ep12["comparisons"]["r4_v2_retrained vs causal_median_w3"]
        c_ema = dev_ep12["comparisons"]["r4_v2_retrained vs causal_ema_hysteresis"]
        dev_gate_pass = bool(
            max_caus < 1e-5
            and float(np.mean(deltas)) > 0.0
            and c_med["boundary_f1_tol1_ci95"][0] > 0.0
            and c_med["flicker_ci95"][1] < 0.0
            and c_ema["boundary_f1_tol1_ci95"][0] > 0.0
        )

        torch.save(
            {
                "name": "r4_v2_causal_trained_on_r1v3_oof",
                "config": cfg.to_dict(),
                "boundary_thresh_oof": round(best_tb, 3),
                "unknown_thresh_oof": tau_u,
                "min_dwell": 4,
                "r1_source": str(R1_V3_CKPT.name),
                "folds": saved_folds,
            },
            ckpt_out,
        )

        all_durs = [duration_frames_to_ticks(r["lo"], r["hi"]) for r in data["validation"]]
        dev_report = {
            "dev_gate_pass": dev_gate_pass,
            "n_train_timelines": len(tr_tls),
            "n_train_ticks": sum(len(t["y_step"]) for t in tr_tls),
            "train_cameras": data["train_cameras"],
            "val_cameras": data["validation_cameras"],
            "dur_ticks_mean": round(float(np.mean(all_durs)), 2),
            "dur_ticks_std": round(float(np.std(all_durs)), 2),
            "boundary_thresh_oof": round(best_tb, 3),
            "unknown_thresh_oof": tau_u,
            "r4_mean_weight_delta": round(float(np.mean(deltas)), 2),
            "r4_max_causality_diff": max_caus,
            "stitched_ep12": dev_ep12,
            "full_video_stream": dev_full,
        }
        (OUT_DIR / "R4_V2_DEV_REPORT.json").write_text(json.dumps(dev_report, indent=2), encoding="utf-8")

        dev_md = [
            "# Phase 0.1 — `R4 v2` Retrained on `R1 v3` OOF (`SAHI + ViTPose + Smooth 4D`) — MEVA Dev Report",
            "",
            f"- **Dev Gate:** `{'PASS' if dev_gate_pass else 'HOLD'}` | `max_causality_diff = {max_caus:.1e}` | `‖ΔW‖₂ = {np.mean(deltas):.1f}`",
            f"- **OOF Thresholds:** `boundary_thresh = {best_tb:.3f}` | `unknown_thresh = {tau_u:.3f}`",
            "",
            *_fmt_protocol_table("1. Protocol A: Stitched Variable-Duration Episodes (`max_events=12`, N3 Reference)", dev_ep12),
            *_fmt_protocol_table("2. Protocol B: Full Unchunked Video Streams (`max_events=all`, 0 Internal Resets)", dev_full),
        ]
        (OUT_DIR / "R4_V2_DEV_REPORT.md").write_text("\n".join(dev_md), encoding="utf-8")
        print(f"[R4 v2] Saved Dev Report -> {OUT_DIR / 'R4_V2_DEV_REPORT.md'} (dev_gate_pass={dev_gate_pass})", flush=True)
        seen_cams = set(data["train_cameras"]) | set(data["validation_cameras"])

    # ── Phase B: Gated ONE-SHOT Test on `test_new_camera` ──
    test_out_dir = OUT_DIR / "official_test"
    test_out_dir.mkdir(parents=True, exist_ok=True)
    sentinel = test_out_dir / "TEST_RUN_DONE.txt"
    if sentinel.exists():
        raise RuntimeError(f"One-shot test guard: {sentinel} already exists! Refusing to re-run.")
    if not dev_gate_pass:
        print("[R4 v2] Dev gate HELD -> skipping test_new_camera.", flush=True)
        return

    print("[R4 v2] Phase B: Running ONE-SHOT evaluation on MEVA `test_new_camera` (291 videos / 5,011 events)...", flush=True)
    te_data = load_sahi_pose_split_events(TEST_DIR, ("test_new_camera",))
    overlap = seen_cams & set(te_data["test_new_camera_cameras"])
    if overlap:
        raise RuntimeError(f"Zero-leakage violation: camera overlap {sorted(overlap)}")

    te_p1, te_p2, te_p3 = extract_r1_v3_r2_r3_sequences(te_data["test_new_camera"], is_train_oof=False, device=device)
    te_tls_ep12 = build_chronological_timelines(te_data["test_new_camera"], te_p1, te_p2, te_p3, max_events_per_tl=12)
    te_tls_full = build_chronological_timelines(te_data["test_new_camera"], te_p1, te_p2, te_p3, max_events_per_tl=9999)

    te_ep12 = evaluate_all_methods_on_timelines(te_tls_ep12, r4_v2_models, best_tb, tau_u, r4_v1_models, tb_v1, tu_v1, device)
    te_full = evaluate_all_methods_on_timelines(te_tls_full, r4_v2_models, best_tb, tau_u, r4_v1_models, tb_v1, tu_v1, device)

    te_report = {
        "test_cameras": te_data["test_new_camera_cameras"],
        "n_test_events": len(te_data["test_new_camera"]),
        "boundary_thresh_oof": round(best_tb, 3),
        "unknown_thresh_oof": tau_u,
        "r4_max_causality_diff": max_caus,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "stitched_ep12": te_ep12,
        "full_video_stream": te_full,
    }
    (test_out_dir / "R4_V2_TEST_NEW_CAMERA_REPORT.json").write_text(json.dumps(te_report, indent=2), encoding="utf-8")

    te_md = [
        "# Official ONE-SHOT Test (`test_new_camera`) — `R4 v2` (`R1 v3 + R2 + R3` Matched Causal State & Boundary Model)",
        "",
        f"- **Test Split:** `5,011` events across 5 unseen test cameras `{te_data['test_new_camera_cameras']}` (`0` camera overlap)",
        f"- **Strict Causality:** `max_causality_diff = {max_caus:.1e}` | **OOF-Locked Thresholds:** `tau_b = {best_tb:.3f}`, `tau_u = {tau_u:.3f}`",
        "- **Protocol Disclosure:** Reports BOTH `stitched_ep12` (apples-to-apples with N3 dev protocol) and `full_video_stream` (unchunked 5-minute video timelines with zero internal resets), plus explicit audit of `r4_v1_mismatched` vs `r4_v2_retrained`.",
        "",
        *_fmt_protocol_table("1. Protocol A: Stitched Variable-Duration Episodes (`max_events=12`)", te_ep12),
        *_fmt_protocol_table("2. Protocol B: Full Unchunked Video Streams (`max_events=all`)", te_full),
    ]
    (test_out_dir / "R4_V2_TEST_NEW_CAMERA_REPORT.md").write_text("\n".join(te_md), encoding="utf-8")
    sentinel.write_text(f"ONE-SHOT R4 V2 TEST COMPLETED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\nckpt={ckpt_out}\n", encoding="utf-8")
    print(f"[R4 v2 ONE-SHOT TEST DONE] Saved -> {test_out_dir / 'R4_V2_TEST_NEW_CAMERA_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
