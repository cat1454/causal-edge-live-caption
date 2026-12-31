r"""Part 2 Falsification Ablation (Approach #4 Mức 2 — MEVA split_v3 DEV ONLY, 0 Test Touch).

Tests strictly causally whether adding Approach #4 features to `R1 v2` (`V2_E_sahi025_pose_d384`)
improves action recognition on the 5 unseen dev cameras (`G300, G421, G509, G638, G639`):
  1. `B0_v2e_baseline`: exact `R1 v2` (`CLIP + Traj + ViTPose`, `d=384`)
  2. `S1_4C_persp_video`: `+ 8ch` causal online Perspective Scale kinematics (`h/h_exp`, `dcx/h_exp`, ...) per video
  3. `S2_4C4D_video`: `+ 12ch` causal online Perspective (`4C`) + Birth/Death/Dwell Heatmap (`4D`) per video
  4. `S3_4C4D_camstream`: `+ 12ch` causal online `4C+4D` accumulated across continuous camera stream

Zero-leakage guarantees:
  - Loads ONLY `D:/datasets/meva_full_sahi_pose_trainval` (`train` 14 cams + `validation` 5 unseen cams).
  - Refuses to run if any `test_new_camera` file is present.
  - 4-fold camera-grouped CV strictly inside 14 train cameras; `validation` evaluated once per variant.
  - Applies `map_dropout=0.25` during training so model degrades gracefully under cold-start.
  - Verifies strict causality (`max_causality_diff < 1e-5`) on every variant.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from online_lvc_pt.infra.pose_vitpose import (
    POSE_KIN_DIM,
)
from online_lvc_pt.meva_crops import size_bucket
from online_lvc_pt.r1_model import (
    R1Config,
    R1PersonActionHead,
    apply_temperature,
    compute_ece,
    fit_temperature_oof,
)
from online_lvc_pt.scene_memory import (
    PERSP_FEAT_DIM,
    build_causal_meva_scene_features,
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
from scripts.train_pt_r1_meva import _class_weights
from scripts.train_pt_r1_meva_sahi_pose_v2 import (
    _pose_kin_batched,
    causal_fill_sahi_pose_with_thresh,
)

ROOT = Path(__file__).resolve().parents[1]
FEATURES_DIR = Path("D:/datasets/meva_full_sahi_pose_trainval")
OUT_DIR = ROOT / "output" / "pt_scene_memory_pilot"


def load_trainval_with_timestamps(features_dir: Path) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    for p in sorted(features_dir.glob("*.npz")):
        if ".tmp" in p.name:
            continue
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"]))
            sp = meta["split"]
            if sp == "test_new_camera":
                raise RuntimeError(f"Zero-leakage violation: {p.name} is test_new_camera!")
            if sp not in buckets:
                continue
            full_c = d["full_cls"].astype(np.float32)
            st = d["sahi_tight"].astype(np.float32)
            sp_raw = d["sahi_pose"].astype(np.float32)
            strj = d["sahi_traj"].astype(np.float32)
            sm = d["sahi_matched"].astype(bool)
            ssc = d["sahi_scores"].astype(np.float32)
            iw = int(meta.get("width", 1920))
            ih = int(meta.get("height", 1080))
            for i, ev in enumerate(meta["events"]):
                heights = [float(b[3]) - float(b[1]) for b in ev["gt_frame_boxes"]]
                med_h = float(np.median(heights)) if heights else 0.0
                buckets[sp].append(
                    {
                        "video_id": meta["video_id"],
                        "camera": meta["camera"],
                        "start_frame": int(ev.get("lo", 0)),
                        "width": iw,
                        "height": ih,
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
            "start_frames": [r["start_frame"] for r in rows],
            "widths": [r["width"] for r in rows],
            "heights": [r["height"] for r in rows],
            "size_buckets": [r["size_bucket"] for r in rows],
        }

    return {"classes": classes, "train": _pack(buckets["train"]), "validation": _pack(buckets["validation"])}


def run_variant(
    name: str,
    tr_c: np.ndarray,
    va_c: np.ndarray,
    tr_t: np.ndarray,
    va_t: np.ndarray,
    tr_p_ext: np.ndarray,
    va_p_ext: np.ndarray,
    scene_slice_start: int | None,
    y_tr: np.ndarray,
    y_va: np.ndarray,
    tr_cams: list[str],
    va_cams: list[str],
    va_vids: list[str],
    va_bkts: list[str],
    classes: list[str],
    device: str,
    map_dropout: float = 0.25,
    epochs: int = 26,
    batch_size: int = 128,
    lr: float = 5e-4,
    weight_decay: float = 2e-2,
    class_weight_power: float = 0.25,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    n_classes = len(classes)
    folds = make_camera_folds(tr_cams, n_folds=4)
    pose_dim = tr_p_ext.shape[-1]

    cfg = R1Config(
        num_classes=n_classes,
        clip_dim=1024,
        pose_dim=pose_dim,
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
    va_logits_folds: list[np.ndarray] = []
    max_causal = 0.0

    for fi, iv_cams in enumerate(folds):
        tr_idx = np.array([i for i, c in enumerate(tr_cams) if c not in iv_cams], dtype=np.int64)
        iv_idx = np.array([i for i, c in enumerate(tr_cams) if c in iv_cams], dtype=np.int64)

        c_mean = tr_c[tr_idx].mean(axis=(0, 1), keepdims=True)
        c_std = np.where(tr_c[tr_idx].std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, tr_c[tr_idx].std(axis=(0, 1), keepdims=True))
        xc_tr = (tr_c[tr_idx] - c_mean) / c_std
        xc_iv = (tr_c[iv_idx] - c_mean) / c_std
        xc_va = (va_c - c_mean) / c_std

        p_mean = tr_p_ext[tr_idx].mean(axis=(0, 1), keepdims=True)
        p_std = np.where(tr_p_ext[tr_idx].std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, tr_p_ext[tr_idx].std(axis=(0, 1), keepdims=True))
        xp_tr = (tr_p_ext[tr_idx] - p_mean) / p_std
        xp_iv = (tr_p_ext[iv_idx] - p_mean) / p_std
        xp_va = (va_p_ext - p_mean) / p_std

        torch.manual_seed(SEED + fi)
        np.random.seed(SEED + fi)
        model = R1PersonActionHead(cfg).to(device)
        cw = _class_weights(y_tr[tr_idx], n_classes, class_weight_power)
        if cw is not None:
            cw = cw.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_score = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        rng = np.random.default_rng(SEED + 200 + fi)

        xc_tr_t = torch.from_numpy(xc_tr).to(device)
        xt_tr_t = torch.from_numpy(tr_t[tr_idx]).to(device)
        xp_tr_t = torch.from_numpy(xp_tr).to(device)
        y_tr_t = torch.from_numpy(y_tr[tr_idx]).to(device)

        xc_iv_t = torch.from_numpy(xc_iv).to(device)
        xt_iv_t = torch.from_numpy(tr_t[iv_idx]).to(device)
        xp_iv_t = torch.from_numpy(xp_iv).to(device)

        n_tr = len(tr_idx)
        for _ep in range(epochs):
            model.train()
            perm = rng.permutation(n_tr)
            for s in range(0, n_tr, batch_size):
                bi = perm[s : s + batch_size]
                bc = xc_tr_t[bi]
                bt = xt_tr_t[bi]
                bp = xp_tr_t[bi]
                if scene_slice_start is not None and map_dropout > 0.0:
                    drop_m = torch.rand((len(bi), 1, 1), device=device) < map_dropout
                    bp = bp.clone()
                    bp[:, :, scene_slice_start:] = torch.where(
                        drop_m,
                        torch.zeros_like(bp[:, :, scene_slice_start:]),
                        bp[:, :, scene_slice_start:],
                    )
                by = y_tr_t[bi]
                opt.zero_grad(set_to_none=True)
                logits = model.forward_sequence(bc, bt, bp)["logits"]
                loss = 0.75 * F.cross_entropy(logits[:, -1], by, weight=cw, label_smoothing=0.05) + 0.25 * F.cross_entropy(
                    logits[:, -2], by, weight=cw, label_smoothing=0.05
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                iv_lg = model.forward_sequence(xc_iv_t, xt_iv_t, xp_iv_t)["logits"][:, -1]
                iv_m = evaluate_predictions(y_tr[iv_idx], F.softmax(iv_lg, dim=-1).cpu().numpy(), n_classes)
                score = 0.5 * iv_m["top1_acc"] + 0.5 * iv_m["macro_f1"]
                if score > best_score:
                    best_score = score
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        max_causal = max(max_causal, verify_r1_causality_with_pose(model))

        xc_va_t = torch.from_numpy(xc_va).to(device)
        xt_va_t = torch.from_numpy(va_t).to(device)
        xp_va_t = torch.from_numpy(xp_va).to(device)
        with torch.no_grad():
            oof_logits[iv_idx] = model.forward_sequence(xc_iv_t, xt_iv_t, xp_iv_t)["logits"][:, -1].cpu().numpy()
            va_lg = model.forward_sequence(xc_va_t, xt_va_t, xp_va_t)["logits"][:, -1].cpu().numpy()
            va_logits_folds.append(va_lg)

    va_logits = np.mean(va_logits_folds, axis=0)
    t_oof = fit_temperature_oof(oof_logits, y_tr)
    va_probs = apply_temperature(va_logits, t_oof)
    preds = va_probs.argmax(axis=-1)
    ev = evaluate_predictions(y_va, va_probs, n_classes)
    ece = compute_ece(y_va, va_probs)

    per_cam: dict[str, dict[str, float]] = {}
    for cam in sorted(set(va_cams)):
        idx = np.array([i for i, c in enumerate(va_cams) if c == cam], dtype=np.int64)
        cev = evaluate_predictions(y_va[idx], va_probs[idx], n_classes)
        per_cam[cam] = {
            "n": len(idx),
            "top1": round(100.0 * cev["top1_acc"], 2),
            "f1": round(100.0 * cev["macro_f1"], 2),
        }

    per_size: dict[str, dict[str, float]] = {}
    for bkt in ("small", "medium", "large"):
        idx = np.array([i for i, b in enumerate(va_bkts) if b == bkt], dtype=np.int64)
        if len(idx) > 0:
            sev = evaluate_predictions(y_va[idx], va_probs[idx], n_classes)
            per_size[bkt] = {
                "n": len(idx),
                "top1": round(100.0 * sev["top1_acc"], 2),
                "f1": round(100.0 * sev["macro_f1"], 2),
            }

    top1_pct = round(100.0 * ev["top1_acc"], 2)
    f1_pct = round(100.0 * ev["macro_f1"], 2)
    elapsed = round(time.perf_counter() - t0, 1)
    print(
        f"[{name}] Val Top1={top1_pct:.2f}% | MacroF1={f1_pct:.2f}% | "
        f"ECE={ece:.4f} | Causal={max_causal:.1e} | {elapsed}s",
        flush=True,
    )
    return {
        "name": name,
        "pose_ext_dim": pose_dim,
        "top1_pct": top1_pct,
        "macro_f1_pct": f1_pct,
        "ece": round(float(ece), 4),
        "t_oof": round(float(t_oof), 4),
        "max_causality_diff": float(max_causal),
        "elapsed_sec": elapsed,
        "per_camera": per_cam,
        "per_size": per_size,
        "_va_preds": preds,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Pilot Part 2] Loading MEVA trainval features on {device} (DEV ONLY, 0 test touch)...")
    raw = load_trainval_with_timestamps(FEATURES_DIR)
    tr_raw, va_raw = raw["train"], raw["validation"]
    classes = raw["classes"]
    print(f"Loaded train={len(tr_raw['y'])} events ({len(set(tr_raw['cameras']))} cams), val={len(va_raw['y'])} events ({len(set(va_raw['cameras']))} unseen cams)")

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

    print("[Pilot Part 2] Building strictly causal Approach #4 scene features (per-video & per-camera stream)...")
    tr_sc_vid = build_causal_meva_scene_features(
        tr_raw["video_ids"], tr_raw["cameras"], tr_raw["start_frames"],
        tr_t, tr_m, tr_raw["sahi_scores"], tr_raw["heights"], tr_raw["widths"], stream_by_camera=False,
    )
    va_sc_vid = build_causal_meva_scene_features(
        va_raw["video_ids"], va_raw["cameras"], va_raw["start_frames"],
        va_t, va_m, va_raw["sahi_scores"], va_raw["heights"], va_raw["widths"], stream_by_camera=False,
    )
    tr_sc_cam = build_causal_meva_scene_features(
        tr_raw["video_ids"], tr_raw["cameras"], tr_raw["start_frames"],
        tr_t, tr_m, tr_raw["sahi_scores"], tr_raw["heights"], tr_raw["widths"], stream_by_camera=True,
    )
    va_sc_cam = build_causal_meva_scene_features(
        va_raw["video_ids"], va_raw["cameras"], va_raw["start_frames"],
        va_t, va_m, va_raw["sahi_scores"], va_raw["heights"], va_raw["widths"], stream_by_camera=True,
    )
    print(
        f"Mean persp calib conf: val_per_video={va_sc_vid[..., 7].mean():.3f}, "
        f"val_cam_stream={va_sc_cam[..., 7].mean():.3f}"
    )

    variants = [
        ("B0_v2e_baseline", tr_pose, va_pose, None),
        ("S1_4C_persp_video", np.concatenate([tr_pose, tr_sc_vid[..., :PERSP_FEAT_DIM]], axis=-1), np.concatenate([va_pose, va_sc_vid[..., :PERSP_FEAT_DIM]], axis=-1), POSE_KIN_DIM),
        ("S2_4C4D_video", np.concatenate([tr_pose, tr_sc_vid], axis=-1), np.concatenate([va_pose, va_sc_vid], axis=-1), POSE_KIN_DIM),
        ("S3_4C4D_camstream", np.concatenate([tr_pose, tr_sc_cam], axis=-1), np.concatenate([va_pose, va_sc_cam], axis=-1), POSE_KIN_DIM),
    ]

    results: list[dict[str, Any]] = []
    for name, tp, vp, sl in variants:
        r = run_variant(
            name=name,
            tr_c=tr_c, va_c=va_c, tr_t=tr_t, va_t=va_t,
            tr_p_ext=tp, va_p_ext=vp, scene_slice_start=sl,
            y_tr=tr_raw["y"], y_va=va_raw["y"],
            tr_cams=tr_raw["cameras"], va_cams=va_raw["cameras"],
            va_vids=va_raw["video_ids"], va_bkts=va_raw["size_buckets"],
            classes=classes, device=device,
        )
        results.append(r)

    base_preds = results[0]["_va_preds"]
    n_cls = len(classes)
    for r in results[1:]:
        b = paired_video_bootstrap(
            va_raw["y"], r["_va_preds"], base_preds, va_raw["video_ids"], n_cls, n_iters=BOOTSTRAP_ITERS
        )
        bt = {
            "delta_top1_pct": round(100.0 * b["acc_diff"], 2),
            "top1_ci95": [round(100.0 * b["acc_ci95"][0], 2), round(100.0 * b["acc_ci95"][1], 2)],
            "delta_macro_f1_pct": round(100.0 * b["macro_f1_diff"], 2),
            "macro_f1_ci95": [round(100.0 * b["macro_f1_ci95"][0], 2), round(100.0 * b["macro_f1_ci95"][1], 2)],
        }
        r["vs_baseline_ci95"] = bt
        print(
            f"  {r['name']} vs B0: dTop1={bt['delta_top1_pct']:+.2f}pp {bt['top1_ci95']} | "
            f"dMacroF1={bt['delta_macro_f1_pct']:+.2f}pp {bt['macro_f1_ci95']}",
            flush=True,
        )

    # Strip numpy preds before saving json
    clean_results = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    out_json = OUT_DIR / "part2_meva_dev_scene_memory.json"
    out_json.write_text(
        json.dumps(
            {
                "val_calib_conf_per_video": round(float(va_sc_vid[..., 7].mean()), 4),
                "val_calib_conf_cam_stream": round(float(va_sc_cam[..., 7].mean()), 4),
                "results": clean_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    md = [
        "# Approach #4 Pilot Part 2 — Causal Perspective (`4C`) + Scene-Zone Memory (`4D`) on MEVA Dev (5 Unseen Cams)",
        "",
        f"- **Split:** `train` 14 cams (`{len(tr_raw['y'])}` ev) → `validation` 5 unseen cams (`{len(va_raw['y'])}` ev). **`test_new_camera` untouched (`0` leaks).**",
        f"- **Calibration conf mean on Val:** per-video `{va_sc_vid[..., 7].mean():.3f}` | camera-stream `{va_sc_cam[..., 7].mean():.3f}`",
        "",
        "| Variant | Top-1% | Macro-F1% | ΔTop-1 (CI95) | ΔF1 (CI95) | ECE | Small Top-1 | G300 | G421 | G509 | G638 | G639 |",
        "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in clean_results:
        bt = r.get("vs_baseline_ci95")
        dt = f"{bt['delta_top1_pct']:+.2f} `[{bt['top1_ci95'][0]:+.2f}, {bt['top1_ci95'][1]:+.2f}]`" if bt else "—"
        df = f"{bt['delta_macro_f1_pct']:+.2f} `[{bt['macro_f1_ci95'][0]:+.2f}, {bt['macro_f1_ci95'][1]:+.2f}]`" if bt else "—"
        pc = r["per_camera"]
        md.append(
            f"| `{r['name']}` | **{r['top1_pct']:.2f}** | **{r['macro_f1_pct']:.2f}** | {dt} | {df} | {r['ece']:.4f} "
            f"| {r['per_size'].get('small', {}).get('top1', '—')} "
            f"| {pc.get('G300', {}).get('top1', '—')} | {pc.get('G421', {}).get('top1', '—')} "
            f"| {pc.get('G509', {}).get('top1', '—')} | {pc.get('G638', {}).get('top1', '—')} | {pc.get('G639', {}).get('top1', '—')} |"
        )
    out_md = OUT_DIR / "PART2_MEVA_DEV_SCENE_MEMORY_REPORT.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Pilot Part 2] Saved -> {out_md}")


if __name__ == "__main__":
    main()
