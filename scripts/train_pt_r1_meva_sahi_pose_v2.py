"""Full MEVA split-v3 R1 v2 Dev Training & Ablation Suite (`SAHI 2x2 tight + Apache-2.0 ViTPose+ Small`).

Zero-leakage protocol:
  - Loads ONLY `train` (14 cameras) and `validation` (5 held-out unseen cameras G300/G421/G509/G638/G639)
    from `D:/datasets/meva_full_sahi_pose_trainval`. Refuses to run if any `test_new_camera` file is present.
  - Trains 4-fold camera-grouped ensembles strictly inside the 14 training cameras (best epoch selected
    ONLY on held-out train cameras, zero peeks at `validation`).
  - Fits OOF temperature scaling strictly on the 4-fold out-of-fold train predictions (zero peeks at val).
  - Ablates on full `validation`:
      1. V2_A_sahi025_nopose   (SAHI tight @0.25, no pose — measures exact full-scale ViTPose lift)
      2. V2_B_sahi025_pose     (SAHI tight @0.25 + ViTPose+ Small, d=256)
      3. V2_C_sahi030_pose     (SAHI tight @0.30 + ViTPose+ Small, d=256)
      4. V2_D_sahi035_pose     (SAHI tight @0.35 + ViTPose+ Small, d=256)
      5. V2_E_sahi025_pose_d384 (SAHI tight @0.25 + ViTPose+ Small, d=384)
  - Locks the single best dev winner (by `0.5 * Top-1 + 0.5 * Macro-F1` on `validation`) into
    `output/pt_r1_v2_sahi_pose/r1_v2_dev_winner.pt` ready for ONE-SHOT `test_new_camera` evaluation.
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
from online_lvc_pt.meva_crops import merge_recall_counts, size_bucket
from online_lvc_pt.r1_model import (
    R1Config,
    R1PersonActionHead,
    apply_temperature,
    causal_forward_fill_det,
    compute_ece,
    fit_temperature_oof,
    risk_coverage_summary,
)
from scripts.eval_pt_ch2_meva_pilot import (
    make_camera_folds,
    verify_r1_causality_with_pose,
)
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
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "output/pt_r1_v2_sahi_pose"


def causal_fill_sahi_pose_with_thresh(
    sahi_tight: np.ndarray,
    full_cls: np.ndarray,
    sahi_pose: np.ndarray,
    sahi_traj: np.ndarray,
    sahi_matched: np.ndarray,
    sahi_scores: np.ndarray,
    score_thresh: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal forward-fill (`s <= t` only) filtered by `sahi_scores >= score_thresh`."""
    eff_matched = sahi_matched & (sahi_scores.astype(np.float32) >= score_thresh)
    out_tight, out_traj = causal_forward_fill_det(sahi_tight, full_cls, sahi_traj, eff_matched)
    n_ev, t_len, _ = sahi_pose.shape
    out_pose = np.zeros_like(sahi_pose)
    for i in range(n_ev):
        last_s = -1
        for t in range(t_len):
            if bool(eff_matched[i, t]):
                last_s = t
                out_pose[i, t] = sahi_pose[i, t]
            elif last_s >= 0:
                out_pose[i, t] = sahi_pose[i, last_s]
    return out_tight, out_pose, out_traj, eff_matched


def load_full_trainval_raw(features_dir: Path) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    rec_std_va: list[dict[str, int]] = []
    rec_sahi_va: list[dict[str, int]] = []

    for p in sorted(features_dir.glob("*.npz")):
        if ".tmp" in p.name:
            continue
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"]))
            sp = meta["split"]
            if sp == "test_new_camera":
                raise RuntimeError(f"Zero-leakage violation: test_new_camera file {p.name} inside trainval dir!")
            if sp not in buckets:
                continue
            if sp == "validation":
                if meta.get("recall_std"):
                    rec_std_va.append(meta["recall_std"])
                if meta.get("recall_sahi"):
                    rec_sahi_va.append(meta["recall_sahi"])

            full_c = d["full_cls"].astype(np.float32)
            st = d["sahi_tight"].astype(np.float32)
            sp_raw = d["sahi_pose"].astype(np.float32)
            strj = d["sahi_traj"].astype(np.float32)
            sm = d["sahi_matched"].astype(bool)
            ssc = d["sahi_scores"].astype(np.float32)
            for i, ev in enumerate(meta["events"]):
                heights = [float(b[3]) - float(b[1]) for b in ev["gt_frame_boxes"]]
                med_h = float(np.median(heights)) if heights else 0.0
                buckets[sp].append(
                    {
                        "video_id": meta["video_id"],
                        "camera": meta["camera"],
                        "label": ev["label"],
                        "size_bucket": size_bucket([0.0, 0.0, med_h, med_h]),
                        "full_cls": full_c[i],
                        "sahi_tight": st[i],
                        "sahi_pose": sp_raw[i],
                        "sahi_traj": strj[i],
                        "sahi_matched": sm[i],
                        "sahi_scores": ssc[i],
                    }
                )

    tr_cams = {r["camera"] for r in buckets["train"]}
    va_cams = {r["camera"] for r in buckets["validation"]}
    if tr_cams & va_cams:
        raise ValueError(f"Camera overlap between train and val: {sorted(tr_cams & va_cams)}")

    classes = sorted(LABELS)
    c2i = {c: i for i, c in enumerate(classes)}

    def _pack(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "full_cls": np.stack([r["full_cls"] for r in rows], axis=0),
            "sahi_tight": np.stack([r["sahi_tight"] for r in rows], axis=0),
            "sahi_pose": np.stack([r["sahi_pose"] for r in rows], axis=0),
            "sahi_traj": np.stack([r["sahi_traj"] for r in rows], axis=0),
            "sahi_matched": np.stack([r["sahi_matched"] for r in rows], axis=0),
            "sahi_scores": np.stack([r["sahi_scores"] for r in rows], axis=0),
            "y": np.array([c2i[r["label"]] for r in rows], dtype=np.int64),
            "cameras": [r["camera"] for r in rows],
            "video_ids": [r["video_id"] for r in rows],
            "size_buckets": [r["size_bucket"] for r in rows],
        }

    return {
        "classes": classes,
        "train": _pack(buckets["train"]),
        "validation": _pack(buckets["validation"]),
        "train_cameras": sorted(tr_cams),
        "val_cameras": sorted(va_cams),
        "val_recall_std": merge_recall_counts(rec_std_va) if rec_std_va else {},
        "val_recall_sahi": merge_recall_counts(rec_sahi_va) if rec_sahi_va else {},
    }


def _pose_kin_batched(pose_raw: np.ndarray, chunk: int = 2048) -> np.ndarray:
    outs = []
    with torch.no_grad():
        for i in range(0, len(pose_raw), chunk):
            t = torch.from_numpy(pose_raw[i : i + chunk].astype(np.float32))
            outs.append(camera_invariant_pose_features(t).numpy().astype(np.float32))
    return np.concatenate(outs, axis=0)


def train_r1_v2_ensemble(
    name: str,
    raw: dict[str, Any],
    score_thresh: float,
    use_pose: bool,
    d_model: int,
    device: str,
    epochs: int = 26,
    batch_size: int = 128,
    lr: float = 5e-4,
    weight_decay: float = 2e-2,
    class_weight_power: float = 0.25,
) -> dict[str, Any]:
    tr_raw, va_raw = raw["train"], raw["validation"]
    tr_c, tr_p_raw, tr_t, _tr_m = causal_fill_sahi_pose_with_thresh(
        tr_raw["sahi_tight"], tr_raw["full_cls"], tr_raw["sahi_pose"],
        tr_raw["sahi_traj"], tr_raw["sahi_matched"], tr_raw["sahi_scores"], score_thresh,
    )
    va_c, va_p_raw, va_t, va_m = causal_fill_sahi_pose_with_thresh(
        va_raw["sahi_tight"], va_raw["full_cls"], va_raw["sahi_pose"],
        va_raw["sahi_traj"], va_raw["sahi_matched"], va_raw["sahi_scores"], score_thresh,
    )
    tr_p = _pose_kin_batched(tr_p_raw) if use_pose else None
    va_p = _pose_kin_batched(va_p_raw) if use_pose else None

    y_tr = tr_raw["y"]
    y_va = va_raw["y"]
    tr_cams = tr_raw["cameras"]
    classes = raw["classes"]
    n_classes = len(classes)
    folds = make_camera_folds(tr_cams, n_folds=4)

    cfg = R1Config(
        num_classes=n_classes,
        clip_dim=1024,
        pose_dim=POSE_KIN_DIM if use_pose else 0,
        d_model=d_model,
        num_heads=4 if d_model == 256 else 6,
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
    va_logits_folds = []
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

        if tr_p is not None and va_p is not None:
            p_mean = tr_p[tr_idx].mean(axis=(0, 1), keepdims=True)
            p_std = np.where(tr_p[tr_idx].std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, tr_p[tr_idx].std(axis=(0, 1), keepdims=True))
            xp_tr = (tr_p[tr_idx] - p_mean) / p_std
            xp_iv = (tr_p[iv_idx] - p_mean) / p_std
            xp_va = (va_p - p_mean) / p_std
        else:
            p_mean = p_std = None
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
        xt_tr_t = torch.from_numpy(tr_t[tr_idx]).to(device)
        xp_tr_t = torch.from_numpy(xp_tr).to(device) if xp_tr is not None else None
        y_tr_t = torch.from_numpy(y_tr[tr_idx]).to(device)

        xc_iv_t = torch.from_numpy(xc_iv).to(device)
        xt_iv_t = torch.from_numpy(tr_t[iv_idx]).to(device)
        xp_iv_t = torch.from_numpy(xp_iv).to(device) if xp_iv is not None else None

        xc_va_t = torch.from_numpy(xc_va).to(device)
        xt_va_t = torch.from_numpy(va_t).to(device)
        xp_va_t = torch.from_numpy(xp_va).to(device) if xp_va is not None else None

        best_score = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        rng = np.random.default_rng(SEED + 200 + fi)

        for _ep in range(epochs):
            model.train()
            perm = rng.permutation(len(tr_idx))
            for s in range(0, len(tr_idx), batch_size):
                b = perm[s : s + batch_size]
                opt.zero_grad(set_to_none=True)
                pb = xp_tr_t[b] if xp_tr_t is not None else None
                out = model.forward_sequence(xc_tr_t[b], xt_tr_t[b], pb)["logits"]
                loss = 0.75 * F.cross_entropy(out[:, -1], y_tr_t[b], weight=cw, label_smoothing=0.05) + \
                    0.25 * F.cross_entropy(out[:, -2], y_tr_t[b], weight=cw, label_smoothing=0.05)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                iv_lg = model.forward_sequence(xc_iv_t, xt_iv_t, xp_iv_t)["logits"][:, -1]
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
        max_causal = max(max_causal, verify_r1_causality_with_pose(model))

        with torch.no_grad():
            oof_logits[iv_idx] = model.forward_sequence(xc_iv_t, xt_iv_t, xp_iv_t)["logits"][:, -1].cpu().numpy()
            va_lg = model.forward_sequence(xc_va_t, xt_va_t, xp_va_t)["logits"][:, -1].cpu().numpy()
            va_logits_folds.append(va_lg)

        fold_bundles.append(
            {
                "fold": fi,
                "iv_cameras": sorted(iv_cams),
                "state_dict": best_state,
                "clip_mean": c_mean.astype(np.float32),
                "clip_std": c_std.astype(np.float32),
                "pose_mean": p_mean.astype(np.float32) if p_mean is not None else None,
                "pose_std": p_std.astype(np.float32) if p_std is not None else None,
            }
        )

    # Fit OOF temperature scaling strictly on OOF train logits
    temp = fit_temperature_oof(oof_logits, y_tr)
    va_logits_mean = np.mean(va_logits_folds, axis=0)
    va_probs = apply_temperature(va_logits_mean, temp)
    va_pred = va_probs.argmax(axis=-1)
    m = evaluate_predictions(y_va, va_probs, n_classes)
    ece = compute_ece(y_va, va_probs)
    rc = risk_coverage_summary(y_va, va_probs)

    sb = va_raw["size_buckets"]
    size_acc = {}
    for bkt in ("small", "medium", "large"):
        idxs = [i for i, b in enumerate(sb) if b == bkt]
        size_acc[bkt] = {"n": len(idxs), "top1_pct": round(100.0 * float((va_pred[idxs] == y_va[idxs]).mean()), 2) if idxs else 0.0}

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
        "name": name,
        "score_thresh": score_thresh,
        "use_pose": use_pose,
        "d_model": d_model,
        "val_frame_match_pct": round(100.0 * float(va_m.mean()), 2),
        "top1_pct": round(100.0 * m["top1_acc"], 2),
        "top3_pct": round(100.0 * m["top3_acc"], 2),
        "macro_f1_pct": round(100.0 * m["macro_f1"], 2),
        "combined_score_pct": round(50.0 * (m["top1_acc"] + m["macro_f1"]), 2),
        "reversed_pair_acc_pct": round(100.0 * rh / max(1, rt), 2),
        "ece": round(float(ece), 4),
        "aurc": round(float(rc["aurc"]), 4),
        "oof_temperature": round(float(temp), 4),
        "size_top1": size_acc,
        "min_delta_w_l2": round(min(delta_norms), 3),
        "max_causality_diff": max_causal,
        "va_pred": va_pred,
        "checkpoint": {
            "name": name,
            "config": cfg.to_dict(),
            "classes": classes,
            "score_thresh": score_thresh,
            "use_pose": use_pose,
            "oof_temperature": float(temp),
            "train_cameras": raw["train_cameras"],
            "val_cameras": raw["val_cameras"],
            "folds": fold_bundles,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=26)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    raw = load_full_trainval_raw(args.features_dir)
    print(
        f"[R1-V2-DEV] Loaded train={len(raw['train']['y'])} ({len(raw['train_cameras'])} cams) "
        f"val={len(raw['validation']['y'])} ({len(raw['val_cameras'])} cams) device={device}",
        flush=True,
    )

    specs = [
        ("V2_A_sahi025_nopose", 0.25, False, 256),
        ("V2_B_sahi025_pose", 0.25, True, 256),
        ("V2_C_sahi030_pose", 0.30, True, 256),
        ("V2_D_sahi035_pose", 0.35, True, 256),
        ("V2_E_sahi025_pose_d384", 0.25, True, 384),
    ]

    results: dict[str, dict[str, Any]] = {}
    for name, th, up, dm in specs:
        print(f"[R1-V2-DEV] Training {name} (thresh={th}, pose={up}, d={dm}) ...", flush=True)
        r = train_r1_v2_ensemble(name, raw, th, up, dm, device=device, epochs=args.epochs)
        results[name] = r
        print(
            f"  -> {name}: Top1={r['top1_pct']:.2f}% MacroF1={r['macro_f1_pct']:.2f}% "
            f"Top3={r['top3_pct']:.2f}% Small={r['size_top1']['small']['top1_pct']:.2f}% "
            f"RevPair={r['reversed_pair_acc_pct']:.2f}% ECE={r['ece']:.4f} causal={r['max_causality_diff']:.1e}",
            flush=True,
        )

    winner_name = max(results, key=lambda k: results[k]["combined_score_pct"])
    winner = results[winner_name]
    ckpt_path = args.out_dir / "r1_v2_dev_winner.pt"
    torch.save(winner["checkpoint"], ckpt_path)

    y_va = raw["validation"]["y"]
    vids_va = raw["validation"]["video_ids"]
    n_cls = len(raw["classes"])
    boots = {}
    for k in results:
        if k == "V2_A_sahi025_nopose":
            continue
        b = paired_video_bootstrap(
            y_va, results[k]["va_pred"], results["V2_A_sahi025_nopose"]["va_pred"], vids_va, n_cls, n_iters=BOOTSTRAP_ITERS
        )
        boots[f"{k}_vs_nopose"] = {
            "delta_top1_pct": round(100.0 * b["acc_diff"], 2),
            "ci95_top1_pct": [round(100.0 * b["acc_ci95"][0], 2), round(100.0 * b["acc_ci95"][1], 2)],
            "delta_macro_f1_pct": round(100.0 * b["macro_f1_diff"], 2),
            "ci95_macro_f1_pct": [round(100.0 * b["macro_f1_ci95"][0], 2), round(100.0 * b["macro_f1_ci95"][1], 2)],
        }

    clean_res = {k: {rk: rv for rk, rv in v.items() if rk not in ("va_pred", "checkpoint")} for k, v in results.items()}
    summary = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "train_events": len(raw["train"]["y"]),
        "val_events": len(raw["validation"]["y"]),
        "train_cameras": raw["train_cameras"],
        "val_cameras": raw["val_cameras"],
        "val_recall_std": raw["val_recall_std"],
        "val_recall_sahi": raw["val_recall_sahi"],
        "winner": winner_name,
        "winner_ckpt": str(ckpt_path),
        "results": clean_res,
        "bootstrap_vs_nopose": boots,
    }
    (args.out_dir / "R1_V2_DEV_REPORT.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# MEVA Full R1 v2 — Dev Ablation Report (`SAHI 2×2 tight + Apache-2.0 ViTPose+ Small`)",
        "",
        f"- **Train:** `{summary['train_events']}` sự kiện (`{len(summary['train_cameras'])}` camera) | **Val:** `{summary['val_events']}` sự kiện (`5` camera chưa thấy: `{', '.join(summary['val_cameras'])}`).",
        f"- **Dev Winner khóa cho 1-shot Test:** **`{winner_name}`** (`Top-1 = {winner['top1_pct']}%`, `Macro-F1 = {winner['macro_f1_pct']}%`, `ECE = {winner['ece']}`, `T_oof = {winner['oof_temperature']}`).",
        "",
        "| Cấu hình | Thresh | Pose | Top-1 | Macro-F1 | Top-3 | Small Top-1 | Rev-Pair | ECE | Causal Diff |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, r in clean_res.items():
        lines.append(
            f"| `{k}` | {r['score_thresh']:.2f} | {'Yes' if r['use_pose'] else 'No'} | "
            f"**{r['top1_pct']:.2f}%** | **{r['macro_f1_pct']:.2f}%** | {r['top3_pct']:.2f}% | "
            f"{r['size_top1']['small']['top1_pct']:.2f}% | {r['reversed_pair_acc_pct']:.2f}% | "
            f"{r['ece']:.4f} | `{r['max_causality_diff']:.1e}` |"
        )
    (args.out_dir / "R1_V2_DEV_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[R1-V2-DEV] Winner={winner_name} -> {ckpt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
