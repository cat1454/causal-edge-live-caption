"""Strict ONE-SHOT Test evaluation for MEVA R1 v2 (`SAHI 2x2 tight + Apache-2.0 ViTPose+ Small`).

Protocol & zero-leakage guards:
  - Refuses to run if `<out-dir>/TEST_RUN_DONE.txt` already exists (strict one-shot test discipline).
  - Asserts 0 camera overlap between checkpoint's `train_cameras`/`val_cameras` and `test_new_camera`.
  - Applies strict `causal_fill_sahi_pose_with_thresh` (`s <= t` only) with dev-locked `score_thresh`.
  - Applies dev-locked OOF temperature `oof_temperature` (never tuned on test).
  - Verifies strict FP32 causality (`< 1e-5`) on every fold before inference.
  - Reports actor-event recall (`std` vs `sahi`), Top-1, Macro-F1, Top-3, Small/Medium/Large Top-1,
    reversed-pair accuracy, ECE, AURC, per-camera breakdown across the 5 test cameras, and writes
    `R1_V2_FINAL_TEST_NEW_CAMERA_REPORT.{md,json}` + `TEST_RUN_DONE.txt`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from online_lvc_pt.meva_crops import merge_recall_counts, size_bucket
from online_lvc_pt.r1_model import (
    R1Config,
    R1PersonActionHead,
    apply_temperature,
    compute_ece,
    risk_coverage_summary,
)
from scripts.eval_pt_ch2_meva_pilot import verify_r1_causality_with_pose
from scripts.eval_pt_n0_meva_probe import evaluate_predictions
from scripts.train_pt_r1_meva import REVERSED_PAIRS
from scripts.train_pt_r1_meva_sahi_pose_v2 import (
    _pose_kin_batched,
    causal_fill_sahi_pose_with_thresh,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = ROOT / "output/pt_r1_v2_sahi_pose/r1_v2_dev_winner.pt"
DEFAULT_OUT = ROOT / "output/pt_r1_v2_sahi_pose/official_test"


def load_test_sahi_pose(test_dir: Path, classes: list[str]) -> dict[str, Any]:
    c2i = {c: i for i, c in enumerate(classes)}
    rows: list[dict[str, Any]] = []
    rec_std: list[dict[str, int]] = []
    rec_sahi: list[dict[str, int]] = []

    for p in sorted(test_dir.glob("*.npz")):
        if ".tmp" in p.name:
            continue
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"]))
            if meta["split"] != "test_new_camera":
                raise RuntimeError(f"Expected test_new_camera, got {meta['split']} in {p.name}")
            if meta.get("recall_std"):
                rec_std.append(meta["recall_std"])
            if meta.get("recall_sahi"):
                rec_sahi.append(meta["recall_sahi"])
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
    if not rows:
        raise ValueError(f"No test_new_camera .npz files found in {test_dir}")
    return {
        "n_videos": len({r["video_id"] for r in rows}),
        "cameras": sorted({r["camera"] for r in rows}),
        "recall_std": merge_recall_counts(rec_std) if rec_std else {},
        "recall_sahi": merge_recall_counts(rec_sahi) if rec_sahi else {},
        "full_cls": np.stack([r["full_cls"] for r in rows], axis=0),
        "sahi_tight": np.stack([r["sahi_tight"] for r in rows], axis=0),
        "sahi_pose": np.stack([r["sahi_pose"] for r in rows], axis=0),
        "sahi_traj": np.stack([r["sahi_traj"] for r in rows], axis=0),
        "sahi_matched": np.stack([r["sahi_matched"] for r in rows], axis=0),
        "sahi_scores": np.stack([r["sahi_scores"] for r in rows], axis=0),
        "y": np.array([c2i[r["label"]] for r in rows], dtype=np.int64),
        "camera_list": [r["camera"] for r in rows],
        "video_ids": [r["video_id"] for r in rows],
        "size_buckets": [r["size_bucket"] for r in rows],
    }


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test-dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sentinel = args.out_dir / "TEST_RUN_DONE.txt"
    if sentinel.exists():
        raise RuntimeError(f"Strict one-shot test guard: {sentinel} already exists! Refusing to re-run.")

    t0 = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    classes: list[str] = list(ck["classes"])
    n_classes = len(classes)
    cfg = R1Config(**ck["config"])
    score_thresh = float(ck["score_thresh"])
    use_pose = bool(ck["use_pose"])
    temp = float(ck["oof_temperature"])

    test = load_test_sahi_pose(args.test_dir, classes)
    seen_cams = set(ck["train_cameras"]) | set(ck["val_cameras"])
    overlap = seen_cams & set(test["cameras"])
    if overlap:
        raise RuntimeError(f"Zero-leakage violation: test cameras overlap train/val: {sorted(overlap)}")

    x_c, x_p_raw, x_t, eff_m = causal_fill_sahi_pose_with_thresh(
        test["sahi_tight"], test["full_cls"], test["sahi_pose"],
        test["sahi_traj"], test["sahi_matched"], test["sahi_scores"], score_thresh,
    )
    x_p = _pose_kin_batched(x_p_raw) if use_pose else None
    y_te = test["y"]
    ev_matched = eff_m.any(axis=1)

    logits_folds = []
    max_causal = 0.0
    for fb in ck["folds"]:
        model = R1PersonActionHead(cfg).to(device)
        model.load_state_dict({k: v.to(device) for k, v in fb["state_dict"].items()})
        model.eval()
        max_causal = max(max_causal, verify_r1_causality_with_pose(model))

        xc_norm = (x_c - fb["clip_mean"]) / fb["clip_std"]
        xp_norm = (x_p - fb["pose_mean"]) / fb["pose_std"] if (x_p is not None and fb["pose_mean"] is not None) else None

        outs = []
        for s in range(0, len(y_te), 256):
            cb = torch.from_numpy(xc_norm[s : s + 256]).to(device)
            tb = torch.from_numpy(x_t[s : s + 256]).to(device)
            pb = torch.from_numpy(xp_norm[s : s + 256]).to(device) if xp_norm is not None else None
            outs.append(model.forward_sequence(cb, tb, pb)["logits"][:, -1].cpu().numpy())
        logits_folds.append(np.concatenate(outs, axis=0))

    logits_mean = np.mean(logits_folds, axis=0)
    probs = apply_temperature(logits_mean, temp)
    preds = probs.argmax(axis=-1)

    m_all = evaluate_predictions(y_te, probs, n_classes)
    m_mat = evaluate_predictions(y_te[ev_matched], probs[ev_matched], n_classes)
    ece = compute_ece(y_te, probs)
    rc = risk_coverage_summary(y_te, probs)

    size_acc = {}
    for bkt in ("small", "medium", "large"):
        idxs = [i for i, b in enumerate(test["size_buckets"]) if b == bkt]
        size_acc[bkt] = {"n": len(idxs), "top1_pct": round(100.0 * float((preds[idxs] == y_te[idxs]).mean()), 2) if idxs else 0.0}

    per_cam = {}
    for cam in test["cameras"]:
        idxs = [i for i, c in enumerate(test["camera_list"]) if c == cam]
        cm = evaluate_predictions(y_te[idxs], probs[idxs], n_classes)
        per_cam[cam] = {
            "n": len(idxs),
            "top1_pct": round(100.0 * cm["top1_acc"], 2),
            "macro_f1_pct": round(100.0 * cm["macro_f1"], 2),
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

    report = {
        "model": ck["name"],
        "split": "test_new_camera",
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "n_videos": test["n_videos"],
        "n_events": len(y_te),
        "test_cameras": test["cameras"],
        "score_thresh": score_thresh,
        "use_pose": use_pose,
        "oof_temperature": round(temp, 4),
        "max_causality_diff": max_causal,
        "frame_match_pct": round(100.0 * float(eff_m.mean()), 2),
        "event_match_pct": round(100.0 * float(ev_matched.mean()), 2),
        "recall_std": test["recall_std"],
        "recall_sahi": test["recall_sahi"],
        "top1_pct": round(100.0 * m_all["top1_acc"], 2),
        "top3_pct": round(100.0 * m_all["top3_acc"], 2),
        "macro_f1_pct": round(100.0 * m_all["macro_f1"], 2),
        "matched_only_top1_pct": round(100.0 * m_mat["top1_acc"], 2),
        "matched_only_macro_f1_pct": round(100.0 * m_mat["macro_f1"], 2),
        "reversed_pair_acc_pct": round(100.0 * rh / max(1, rt), 2),
        "ece": round(float(ece), 4),
        "aurc": round(float(rc["aurc"]), 4),
        "size_top1": size_acc,
        "per_camera": per_cam,
    }
    (args.out_dir / "R1_V2_FINAL_TEST_NEW_CAMERA_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# MEVA Official ONE-SHOT Test (`test_new_camera`) — R1 v2 (`SAHI 2×2 tight + Apache-2.0 ViTPose+ Small`)",
        "",
        f"- **Model khóa trên Dev:** `{report['model']}` (`thresh={score_thresh}`, `use_pose={use_pose}`, `T_oof={report['oof_temperature']}`, `max_causality_diff={max_causal:.1e}`).",
        f"- **Tập Test độc lập (`0` trùng camera với train/val):** `{report['n_videos']}` video, `{report['n_events']}` sự kiện trên 5 camera mới (`{', '.join(report['test_cameras'])}`).",
        f"- **Tỉ lệ khớp khung hình / sự kiện:** `{report['frame_match_pct']}%` / `{report['event_match_pct']}%`.",
        "",
        "## 1. Kết quả tổng hợp (`test_new_camera`)",
        f"- **Top-1:** **`{report['top1_pct']}%`** | **Macro-F1:** **`{report['macro_f1_pct']}%`** | **Top-3:** `{report['top3_pct']}%`",
        f"- **Matched-only Top-1 / Macro-F1:** `{report['matched_only_top1_pct']}%` / `{report['matched_only_macro_f1_pct']}%`",
        f"- **Small / Medium / Large Top-1:** `{size_acc['small']['top1_pct']}%` (`n={size_acc['small']['n']}`) / `{size_acc['medium']['top1_pct']}%` (`n={size_acc['medium']['n']}`) / `{size_acc['large']['top1_pct']}%` (`n={size_acc['large']['n']}`)",
        f"- **Reversed-pair accuracy:** `{report['reversed_pair_acc_pct']}%` | **ECE:** `{report['ece']}` | **AURC:** `{report['aurc']}`",
        "",
        "## 2. Phân rã theo 5 camera Test mới",
        "| Camera | Events | Top-1 | Macro-F1 |",
        "|---|---:|---:|---:|",
    ]
    for cam, v in per_cam.items():
        lines.append(f"| `{cam}` | {v['n']} | **{v['top1_pct']:.2f}%** | **{v['macro_f1_pct']:.2f}%** |")
    (args.out_dir / "R1_V2_FINAL_TEST_NEW_CAMERA_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    sentinel.write_text(
        f"ONE_SHOT_TEST_DONE model={report['model']} top1={report['top1_pct']} macro_f1={report['macro_f1_pct']}\n",
        encoding="utf-8",
    )
    print(f"[R1-V2-TEST] LOCKED: Top1={report['top1_pct']}% MacroF1={report['macro_f1_pct']}% -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
