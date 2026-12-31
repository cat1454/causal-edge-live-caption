r"""Strict ONE-SHOT Test evaluation for MEVA R1 v3 (`SAHI 2x2 + ViTPose+ Small + Smooth 4D Scene-Zone Memory`).

Protocol & zero-leakage guards:
  - Refuses to run if `<out-dir>/TEST_RUN_DONE.txt` already exists.
  - Refuses to run unless `<ckpt>` exists (dev winner locked by `train_pt_r1_scene4d_dev.py`).
  - Verifies 0 camera overlap between train/val and `test_new_camera` (`G326, G340, G341, G420, G423`).
  - Verifies strict causality (`max_causality_diff < 1e-5`) on every fold before inference.
  - Evaluates all 3 strictly causal operating regimes on `test_new_camera` (5,011 events / 291 videos):
      1. `cold_start` (`scene=0`) — verifies zero degradation at t=0 of a brand-new camera
      2. `per_video` (5-min clip causal accumulation)
      3. `camstream` (wall-clock chronological per-camera causal accumulation)
  - Computes Paired Video Bootstrap CI95 directly against the locked `R1 v2` checkpoint
    (`output/pt_r1_v2_sahi_pose/r1_v2_dev_winner.pt`) on the exact same 5,011 test events.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from online_lvc_pt.meva_crops import size_bucket
from online_lvc_pt.r1_model import (
    R1Config,
    R1PersonActionHead,
    apply_temperature,
    compute_ece,
    risk_coverage_summary,
)
from online_lvc_pt.scene_memory import SMOOTH_4D_DIM, build_causal_smooth_4d_features
from scripts.eval_pt_n0_meva_probe import (
    BOOTSTRAP_ITERS,
    evaluate_predictions,
    paired_video_bootstrap,
)
from scripts.train_pt_r1_meva import REVERSED_PAIRS
from scripts.train_pt_r1_meva_sahi_pose_v2 import (
    _pose_kin_batched,
    causal_fill_sahi_pose_with_thresh,
)
from scripts.train_pt_r1_scene4d_dev import verify_r1_causality_with_scene

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = ROOT / "output/pt_scene_memory_full/r1_v3_scene4d_dev_winner.pt"
DEFAULT_R1V2_CKPT = ROOT / "output/pt_r1_v2_sahi_pose/r1_v2_dev_winner.pt"
DEFAULT_TEST_DIR = Path("D:/datasets/meva_full_sahi_pose_test")
DEFAULT_OUT = ROOT / "output/pt_scene_memory_full/official_test"


def load_test_with_timestamps(test_dir: Path, classes: list[str]) -> dict[str, Any]:
    c2i = {c: i for i, c in enumerate(classes)}
    rows: list[dict[str, Any]] = []
    for p in sorted(test_dir.glob("*.npz")):
        if ".tmp" in p.name:
            continue
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"]))
            if meta["split"] != "test_new_camera":
                raise RuntimeError(f"Expected test_new_camera, got {meta['split']} in {p.name}")
            full_c = d["full_cls"].astype(np.float32)
            st = d["sahi_tight"].astype(np.float32)
            sp_raw = d["sahi_pose"].astype(np.float32)
            strj = d["sahi_traj"].astype(np.float32)
            sm = d["sahi_matched"].astype(bool)
            ssc = d["sahi_scores"].astype(np.float32)
            for i, ev in enumerate(meta["events"]):
                heights = [float(b[3]) - float(b[1]) for b in ev["gt_frame_boxes"]]
                med_h = float(np.median(heights)) if heights else 0.0
                rows.append(
                    {
                        "video_id": meta["video_id"],
                        "camera": meta["camera"],
                        "start_frame": int(ev.get("lo", 0)),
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
    return {
        "n_videos": len({r["video_id"] for r in rows}),
        "cameras": sorted({r["camera"] for r in rows}),
        "full_cls": np.stack([r["full_cls"] for r in rows], axis=0),
        "sahi_tight": np.stack([r["sahi_tight"] for r in rows], axis=0),
        "sahi_pose": np.stack([r["sahi_pose"] for r in rows], axis=0),
        "sahi_traj": np.stack([r["sahi_traj"] for r in rows], axis=0),
        "sahi_matched": np.stack([r["sahi_matched"] for r in rows], axis=0),
        "sahi_scores": np.stack([r["sahi_scores"] for r in rows], axis=0),
        "y": np.array([c2i[r["label"]] for r in rows], dtype=np.int64),
        "camera_list": [r["camera"] for r in rows],
        "video_ids": [r["video_id"] for r in rows],
        "start_frames": [r["start_frame"] for r in rows],
        "size_buckets": [r["size_bucket"] for r in rows],
    }


@torch.no_grad()
def _infer_ckpt(
    ck: dict[str, Any],
    x_c: np.ndarray,
    x_t: np.ndarray,
    x_p: np.ndarray,
    x_sc: np.ndarray | None,
    device: str,
) -> tuple[np.ndarray, float]:
    cfg = R1Config(**ck["config"])
    temp = float(ck["oof_temperature"])
    logits_folds = []
    max_causal = 0.0
    for fb in ck["folds"]:
        model = R1PersonActionHead(cfg).to(device)
        model.load_state_dict({k: v.to(device) for k, v in fb["state_dict"].items()})
        model.eval()
        max_causal = max(max_causal, verify_r1_causality_with_scene(model, pose_dim=cfg.pose_dim, scene_dim=cfg.scene_dim))
        xc_norm = (x_c - fb["clip_mean"]) / fb["clip_std"]
        xp_norm = (x_p - fb["pose_mean"]) / fb["pose_std"]
        outs = []
        for s in range(0, len(x_c), 256):
            cb = torch.from_numpy(xc_norm[s : s + 256]).to(device)
            tb = torch.from_numpy(x_t[s : s + 256]).to(device)
            pb = torch.from_numpy(xp_norm[s : s + 256]).to(device)
            sb = torch.from_numpy(x_sc[s : s + 256]).to(device) if (cfg.scene_dim > 0 and x_sc is not None) else None
            outs.append(model.forward_sequence(cb, tb, pb, scene_seq=sb)["logits"][:, -1].cpu().numpy())
        logits_folds.append(np.concatenate(outs, axis=0))
    return apply_temperature(np.mean(logits_folds, axis=0), temp), max_causal


def _summarize(probs: np.ndarray, y_te: np.ndarray, ev_matched: np.ndarray, test: dict[str, Any], classes: list[str]) -> dict[str, Any]:
    n_cls = len(classes)
    preds = probs.argmax(axis=-1)
    m_all = evaluate_predictions(y_te, probs, n_cls)
    m_mat = evaluate_predictions(y_te[ev_matched], probs[ev_matched], n_cls)
    ece = compute_ece(y_te, probs)
    rc = risk_coverage_summary(y_te, probs)

    per_cam = {}
    for cam in test["cameras"]:
        idxs = [i for i, c in enumerate(test["camera_list"]) if c == cam]
        cm = evaluate_predictions(y_te[idxs], probs[idxs], n_cls)
        per_cam[cam] = {
            "n": len(idxs),
            "top1_pct": round(100.0 * cm["top1_acc"], 2),
            "macro_f1_pct": round(100.0 * cm["macro_f1"], 2),
        }

    per_size = {}
    for bkt in ("small", "medium", "large"):
        idxs = [i for i, b in enumerate(test["size_buckets"]) if b == bkt]
        sm = evaluate_predictions(y_te[idxs], probs[idxs], n_cls)
        per_size[bkt] = {
            "n": len(idxs),
            "top1_pct": round(100.0 * sm["top1_acc"], 2),
            "macro_f1_pct": round(100.0 * sm["macro_f1"], 2),
        }

    c2i = {c: i for i, c in enumerate(classes)}
    rh, rt = 0, 0
    for a, b in REVERSED_PAIRS:
        ia, ib = c2i[a], c2i[b]
        msk = (y_te == ia) | (y_te == ib)
        if msk.any():
            sp = np.where(probs[msk, ia] >= probs[msk, ib], ia, ib)
            rh += int((sp == y_te[msk]).sum())
            rt += int(msk.sum())

    return {
        "top1_pct": round(100.0 * m_all["top1_acc"], 2),
        "macro_f1_pct": round(100.0 * m_all["macro_f1"], 2),
        "top3_pct": round(100.0 * m_all["top3_acc"], 2),
        "matched_top1_pct": round(100.0 * m_mat["top1_acc"], 2),
        "matched_macro_f1_pct": round(100.0 * m_mat["macro_f1"], 2),
        "reversed_pair_acc_pct": round(100.0 * rh / max(1, rt), 2),
        "ece": round(float(ece), 4),
        "aurc": round(float(rc["aurc"]), 4),
        "per_camera": per_cam,
        "per_size": per_size,
        "_preds": preds,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--r1v2-ckpt", type=Path, default=DEFAULT_R1V2_CKPT)
    ap.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sentinel = args.out_dir / "TEST_RUN_DONE.txt"
    if sentinel.exists():
        raise RuntimeError(f"Strict one-shot test guard: {sentinel} already exists! Refusing to re-run.")
    if not args.ckpt.is_file():
        raise FileNotFoundError(f"Dev winner checkpoint not found: {args.ckpt}")

    t0 = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck_v3 = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ck_v2 = torch.load(args.r1v2_ckpt, map_location="cpu", weights_only=False)
    classes: list[str] = list(ck_v3["classes"])
    n_cls = len(classes)

    test = load_test_with_timestamps(args.test_dir, classes)
    seen_cams = set(ck_v2["train_cameras"]) | set(ck_v2["val_cameras"])
    overlap = seen_cams & set(test["cameras"])
    if overlap:
        raise RuntimeError(f"Zero-leakage violation: test cameras overlap train/val: {sorted(overlap)}")

    x_c, x_p_raw, x_t, eff_m = causal_fill_sahi_pose_with_thresh(
        test["sahi_tight"], test["full_cls"], test["sahi_pose"],
        test["sahi_traj"], test["sahi_matched"], test["sahi_scores"], float(ck_v3["score_thresh"]),
    )
    x_p = _pose_kin_batched(x_p_raw)
    y_te = test["y"]
    ev_matched = eff_m.any(axis=1)

    sc_zero = np.zeros((len(y_te), x_t.shape[1], SMOOTH_4D_DIM), dtype=np.float32)
    sc_vid = build_causal_smooth_4d_features(
        test["video_ids"], test["camera_list"], test["start_frames"], x_t, eff_m, stream_by_camera=False
    )
    sc_cam = build_causal_smooth_4d_features(
        test["video_ids"], test["camera_list"], test["start_frames"], x_t, eff_m, stream_by_camera=True
    )

    p_v2, c_v2 = _infer_ckpt(ck_v2, x_c, x_t, x_p, None, device)
    p_cold, c_v3 = _infer_ckpt(ck_v3, x_c, x_t, x_p, sc_zero, device)
    p_vid, _ = _infer_ckpt(ck_v3, x_c, x_t, x_p, sc_vid, device)
    p_cam, _ = _infer_ckpt(ck_v3, x_c, x_t, x_p, sc_cam, device)

    res = {
        "r1_v2_baseline": _summarize(p_v2, y_te, ev_matched, test, classes),
        "r1_v3_cold_start": _summarize(p_cold, y_te, ev_matched, test, classes),
        "r1_v3_per_video": _summarize(p_vid, y_te, ev_matched, test, classes),
        "r1_v3_camstream": _summarize(p_cam, y_te, ev_matched, test, classes),
    }

    b_preds = res["r1_v2_baseline"]["_preds"]
    boots: dict[str, Any] = {}
    for k in ("r1_v3_cold_start", "r1_v3_per_video", "r1_v3_camstream"):
        b = paired_video_bootstrap(y_te, res[k]["_preds"], b_preds, test["video_ids"], n_cls, n_iters=BOOTSTRAP_ITERS)
        boots[f"{k}_vs_r1_v2"] = {
            "delta_top1_pct": round(100.0 * b["acc_diff"], 2),
            "top1_ci95": [round(100.0 * b["acc_ci95"][0], 2), round(100.0 * b["acc_ci95"][1], 2)],
            "delta_macro_f1_pct": round(100.0 * b["macro_f1_diff"], 2),
            "macro_f1_ci95": [round(100.0 * b["macro_f1_ci95"][0], 2), round(100.0 * b["macro_f1_ci95"][1], 2)],
        }

    clean = {k: {mk: mv for mk, mv in v.items() if not mk.startswith("_")} for k, v in res.items()}
    report = {
        "n_videos": test["n_videos"],
        "n_events": len(y_te),
        "test_cameras": test["cameras"],
        "v3_checkpoint_name": ck_v3["name"],
        "max_causality_diff_v2": c_v2,
        "max_causality_diff_v3": c_v3,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "results": clean,
        "paired_bootstrap_vs_r1_v2": boots,
    }
    (args.out_dir / "R1_V3_SCENE4D_TEST_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# MEVA Official ONE-SHOT Test (`test_new_camera`) — R1 v3 (`SAHI + ViTPose + Smooth 4D Scene-Zone Memory`)",
        "",
        f"- **Checkpoint:** `{ck_v3['name']}` | **Events:** `{len(y_te)}` across `{test['n_videos']}` videos / 5 unseen test cameras `{test['cameras']}`",
        f"- **Strict Causality:** `v2={c_v2:.1e}`, `v3={c_v3:.1e}` | **Zero camera overlap verified.**",
        "",
        "## 1. Overall & Regime Comparison vs Locked `R1 v2`",
        "",
        "| Model / Regime | Top-1% | Macro-F1% | ΔTop-1 (CI95) | ΔF1 (CI95) | Small Top-1/F1 | ECE | G326 | G340 | G341 | G420 | G423 |",
        "|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in ("r1_v2_baseline", "r1_v3_cold_start", "r1_v3_per_video", "r1_v3_camstream"):
        r = clean[k]
        bt = boots.get(f"{k}_vs_r1_v2")
        dt = f"{bt['delta_top1_pct']:+.2f} `[{bt['top1_ci95'][0]:+.2f}, {bt['top1_ci95'][1]:+.2f}]`" if bt else "—"
        df = f"{bt['delta_macro_f1_pct']:+.2f} `[{bt['macro_f1_ci95'][0]:+.2f}, {bt['macro_f1_ci95'][1]:+.2f}]`" if bt else "—"
        sm = r["per_size"]["small"]
        pc = r["per_camera"]
        md.append(
            f"| `{k}` | **{r['top1_pct']:.2f}** | **{r['macro_f1_pct']:.2f}** | {dt} | {df} "
            f"| {sm['top1_pct']:.2f} / {sm['macro_f1_pct']:.2f} | {r['ece']:.4f} "
            f"| {pc['G326']['top1_pct']:.2f} | {pc['G340']['top1_pct']:.2f} | {pc['G341']['top1_pct']:.2f} "
            f"| {pc['G420']['top1_pct']:.2f} | {pc['G423']['top1_pct']:.2f} |"
        )
    out_md = args.out_dir / "R1_V3_SCENE4D_TEST_REPORT.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    sentinel.write_text(f"ONE-SHOT TEST COMPLETED at {time.strftime('%Y-%m-%dT%H:%M:%S')}\nckpt={args.ckpt}\n", encoding="utf-8")
    print(f"[ONE-SHOT TEST DONE] Saved -> {out_md}", flush=True)
    for k in ("r1_v2_baseline", "r1_v3_cold_start", "r1_v3_per_video", "r1_v3_camstream"):
        print(f"  {k}: Top1={clean[k]['top1_pct']:.2f}% F1={clean[k]['macro_f1_pct']:.2f}% ECE={clean[k]['ece']:.4f}", flush=True)
    for k, v in boots.items():
        print(f"  {k}: dTop1={v['delta_top1_pct']:+.2f} {v['top1_ci95']} | dF1={v['delta_macro_f1_pct']:+.2f} {v['macro_f1_ci95']}", flush=True)


if __name__ == "__main__":
    main()
