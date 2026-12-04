"""One-shot Stage 2 N1 test evaluation on MEVA split-v3 `test_new_camera` (5 completely unseen cameras).

Protocol & zero-leakage guard:
  - Refuses to run if `<out-dir>/TEST_RUN_DONE.txt` already exists (strict one-shot test discipline).
  - Asserts 0 camera overlap between `train`/`validation` and `test_new_camera`.
  - Applies strict `causal_forward_fill_det` so every frame `t` uses ONLY detections from `s <= t`.
  - Evaluates the single dev-locked R1 winner (plus comparators: majority, CLIP zero-shot, N0 linear probes
    with dev-selected weight decay, static MLP baseline, and GT-box ceiling) ONCE on `test_new_camera`.
  - Reports D-FINE-M detector recall (R@0.5 by size bucket, R@0.3, event/frame match), Top-1, Matched-only,
    Macro-F1, Top-3, reversed-pair accuracy & error, OOF-calibrated ECE/AURC/`unknown` abstention, per-camera
    breakdown, and 1,000-resample paired video bootstrap CI95.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from online_lvc_pt.meva_crops import merge_recall_counts
from online_lvc_pt.r1_model import (
    R1Config,
    R1PersonActionHead,
    apply_temperature,
    causal_forward_fill_det,
    compute_ece,
    risk_coverage_summary,
)
from scripts.eval_pt_n0_meva_probe import (
    BOOTSTRAP_ITERS,
    _feature_matrix,
    clip_text_embeddings,
    evaluate_predictions,
    fit_l2_linear_probe,
    load_n0_dataset,
    paired_video_bootstrap,
    zero_shot_probs,
)
from scripts.fetch_meva_kf1_subset import LABELS
from scripts.train_pt_r1_meva import reversed_pair_diagnostics
from scripts.train_pt_r1_part_a import verify_r1_strict_causality


def load_test_new_camera(features_dir: Path) -> dict[str, Any]:
    """Load `test_new_camera` `.npz` files with strict causal forward-fill and detector recall counts."""
    rows: list[dict[str, Any]] = []
    recall_items: list[dict[str, int]] = []
    for p in sorted(features_dir.glob("*.npz")):
        if ".tmp" in p.name:
            continue
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"]))
            if meta["split"] != "test_new_camera":
                continue
            if "recall" in meta and "counts" in meta["recall"]:
                recall_items.append(meta["recall"]["counts"])
            full_cls = d["full_cls"].astype(np.float32)
            det_cls_raw = d["det_cls"].astype(np.float32)
            gt_cls = d["gt_cls"].astype(np.float32)
            det_traj_raw = d["det_traj"].astype(np.float32)
            gt_traj = d["gt_traj"].astype(np.float32)
            matched_ev = d["event_matched"].astype(bool)
            matched_fr = d["det_matched_frames"].astype(bool)
            det_cls, det_traj = causal_forward_fill_det(det_cls_raw, full_cls, det_traj_raw, matched_fr)
            full_proj = d["full_proj"].astype(np.float32)
            det_proj = d["det_proj"].astype(np.float32)
            gt_proj = d["gt_proj"].astype(np.float32)
            for i, ev in enumerate(meta["events"]):
                rows.append({
                    "video_id": meta["video_id"],
                    "camera": meta["camera"],
                    "label": ev["label"],
                    "event_matched": bool(matched_ev[i]),
                    "det_valid": matched_fr[i].astype(np.float32),
                    "gt_valid": np.ones(matched_fr.shape[1], dtype=np.float32),
                    "full_cls_mean": full_cls[i].mean(axis=0),
                    "det_cls_mean": det_cls[i].mean(axis=0),
                    "gt_cls_mean": gt_cls[i].mean(axis=0),
                    "full_proj": full_proj[i],
                    "det_proj": det_proj[i],
                    "gt_proj": gt_proj[i],
                    "det_cls": det_cls[i],
                    "gt_cls": gt_cls[i],
                    "det_traj": det_traj[i],
                    "gt_traj": gt_traj[i],
                })
    if not rows:
        raise ValueError(f"No test_new_camera events found in {features_dir}")
    classes = sorted(LABELS)
    c2i = {c: i for i, c in enumerate(classes)}
    return {
        "classes": classes,
        "cameras": sorted({r["camera"] for r in rows}),
        "n_videos": len({r["video_id"] for r in rows}),
        "recall": merge_recall_counts(recall_items),
        "full_cls_mean": np.stack([r["full_cls_mean"] for r in rows], axis=0),
        "det_cls_mean": np.stack([r["det_cls_mean"] for r in rows], axis=0),
        "gt_cls_mean": np.stack([r["gt_cls_mean"] for r in rows], axis=0),
        "full_proj": np.stack([r["full_proj"] for r in rows], axis=0),
        "det_proj": np.stack([r["det_proj"] for r in rows], axis=0),
        "gt_proj": np.stack([r["gt_proj"] for r in rows], axis=0),
        "det_cls": np.stack([r["det_cls"] for r in rows], axis=0),
        "gt_cls": np.stack([r["gt_cls"] for r in rows], axis=0),
        "det_traj": np.stack([r["det_traj"] for r in rows], axis=0),
        "gt_traj": np.stack([r["gt_traj"] for r in rows], axis=0),
        "det_valid": np.stack([r["det_valid"] for r in rows], axis=0),
        "gt_valid": np.stack([r["gt_valid"] for r in rows], axis=0),
        "y": np.array([c2i[r["label"]] for r in rows], dtype=np.int64),
        "matched": np.array([r["event_matched"] for r in rows], dtype=bool),
        "camera_list": [r["camera"] for r in rows],
        "video_ids": [r["video_id"] for r in rows],
    }


@torch.no_grad()
def predict_r1_ckpt_logits(
    ckpt_path: Path,
    test_data: dict[str, Any],
    device: str,
    view_override: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run all 4 camera-CV fold models from `ckpt_path` on `test_data` and return mean ensemble logits."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = R1Config(**ckpt["config"])
    view = view_override or ckpt["view"]
    x_c = test_data[f"{view}_cls"]
    x_t = test_data[f"{view}_traj"]
    x_v = test_data[f"{view}_valid"]

    fold_logits: list[np.ndarray] = []
    max_caus_diff = 0.0
    for fold in ckpt["folds"]:
        model = R1PersonActionHead(cfg).to(device)
        model.load_state_dict({k: v.to(device) for k, v in fold["state_dict"].items()})
        model.eval()
        max_caus_diff = max(max_caus_diff, verify_r1_strict_causality(model))
        mean = np.asarray(fold["clip_mean"], dtype=np.float32)
        std = np.asarray(fold["clip_std"], dtype=np.float32)
        xc_s = (x_c - mean) / std

        preds_f: list[np.ndarray] = []
        bs = 256
        for i in range(0, len(x_c), bs):
            cb = torch.from_numpy(xc_s[i:i + bs]).to(device) if cfg.use_appearance else None
            tb = torch.from_numpy(x_t[i:i + bs]).to(device) if cfg.use_trajectory else None
            vb = torch.from_numpy(x_v[i:i + bs]).to(device)
            lg = model(cb, tb, valid_mask=vb)["logits"].float().cpu().numpy()
            preds_f.append(lg)
        fold_logits.append(np.concatenate(preds_f, axis=0))

    ens_logits = np.mean(fold_logits, axis=0)
    return ens_logits, {
        "ckpt": str(ckpt_path),
        "name": ckpt["name"],
        "view": view,
        "temperature_oof": float(ckpt.get("temperature_oof", 1.0)),
        "abstention_oof_selected": ckpt.get("abstention_oof_selected", {}),
        "max_causality_diff": max_caus_diff,
    }


def summarize_method(
    logits_or_probs: np.ndarray,
    y_true: np.ndarray,
    matched: np.ndarray,
    classes: list[str],
    cameras: list[str],
    is_logits: bool = True,
    temperature: float = 1.0,
    abstention_spec: dict[str, Any] | None = None,
    include_matched: bool = True,
) -> tuple[dict[str, Any], np.ndarray]:
    n_cls = len(classes)
    if is_logits:
        raw_probs = apply_temperature(logits_or_probs, 1.0)
        probs = apply_temperature(logits_or_probs, temperature)
        ece_raw = compute_ece(y_true, raw_probs)
    else:
        probs = logits_or_probs.astype(np.float32)
        ece_raw = compute_ece(y_true, probs)

    m = evaluate_predictions(y_true, probs, n_cls)
    if include_matched and bool(matched.any()):
        m["matched_only_top1_acc"] = evaluate_predictions(y_true[matched], probs[matched], n_cls)["top1_acc"]
    pred = probs.argmax(axis=1)
    rev = reversed_pair_diagnostics(y_true, pred, classes)
    rc = risk_coverage_summary(y_true, probs)

    per_cam: dict[str, dict[str, Any]] = {}
    cam_arr = np.array(cameras)
    for c in sorted(set(cameras)):
        cm = cam_arr == c
        cm_m = evaluate_predictions(y_true[cm], probs[cm], n_cls)
        per_cam[c] = {"n": int(cm.sum()), "top1_acc": cm_m["top1_acc"], "macro_f1": cm_m["macro_f1"]}

    out: dict[str, Any] = {
        **m,
        "temperature": round(temperature, 4),
        "ece_raw": ece_raw,
        "ece_calibrated": rc["ece"],
        "aurc": rc["aurc"],
        "risk_coverage": rc["by_threshold"],
        "reversed_pairs": rev,
        "per_camera": per_cam,
    }
    if abstention_spec:
        conf = probs.max(axis=1)
        corr = (pred == y_true).astype(np.float64)
        ops: dict[str, Any] = {}
        for k, spec in abstention_spec.items():
            tau = float(spec["threshold"])
            keep = conf >= tau
            ops[k] = {
                "threshold_oof": tau,
                "test_coverage": round(float(keep.mean()), 4),
                "test_unknown_rate": round(float(1.0 - keep.mean()), 4),
                "test_selective_acc": round(float(corr[keep].mean()), 4) if keep.any() else 0.0,
                "test_n_emitted": int(keep.sum()),
            }
        out["abstention_at_oof_thresholds"] = ops
    return out, pred


def format_markdown(report: dict[str, Any]) -> str:
    r = report["detector_recall"]["rates"]
    lines = [
        "# Stage 2 — N1 ONE-SHOT TEST REPORT: MEVA `test_new_camera` (5 Unseen Test Cameras)",
        "",
        f"- **Test split:** `{report['n_test']}` events across `{report['n_test_videos']}` videos and `{len(report['test_cameras'])}` completely unseen cameras (`{', '.join(report['test_cameras'])}`).",
        f"- **Camera disjointness verified:** `0` cameras shared with train (`{len(report['train_cameras'])}`) or validation (`{len(report['val_cameras'])}`).",
        f"- **Locked R1 candidate:** `{report['locked_r1_name']}` (strict causal forward-fill; `max_causality_diff = {report['locked_max_causality_diff']:.1e}`).",
        "",
        "## 1. Frozen D-FINE-M (Apache-2.0) Detector Recall on `test_new_camera` GT Boxes",
        "",
        f"- **R@0.5 overall:** `{100 * r['recall_05']:.1f}%` (small `<64px`: `{100 * r['small_recall_05']:.1f}%`, medium `64–128px`: `{100 * r['medium_recall_05']:.1f}%`, large `>=128px`: `{100 * r['large_recall_05']:.1f}%`)",
        f"- **R@0.3 overall:** `{100 * r['recall_03']:.1f}%` | **Event match rate:** `{100 * report['event_match_rate']:.1f}%` | **Frame match rate:** `{100 * report['frame_match_rate']:.1f}%`",
        "",
        "## 2. One-Shot `test_new_camera` Results (22 MEVA person actions)",
        "",
        "| Method | Top-1 Acc | Matched-only | Macro-F1 | Top-3 | RevAcc | RevErr | ECE (cal) | AURC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in report["methods"].items():
        ms = f"{100 * m['matched_only_top1_acc']:.2f}%" if "matched_only_top1_acc" in m else "—"
        rv = m["reversed_pairs"]
        lines.append(
            f"| `{name}` | **{100 * m['top1_acc']:.2f}%** | {ms} | **{100 * m['macro_f1']:.2f}%** | "
            f"{100 * m['top3_acc']:.2f}% | {100 * rv['overall_acc']:.2f}% | {100 * rv['reversed_err_rate']:.2f}% | "
            f"{m['ece_calibrated']:.3f} | {m['aurc']:.3f} |"
        )
    lines.extend(["", "## 3. Paired Video Bootstrap CI95 (1000 resamples)", ""])
    for label, cmp in report["comparisons"].items():
        lines.append(
            f"- **{label}**: ΔAcc = `{100 * cmp['acc_diff']:+.2f} pp` "
            f"CI95 `[{100 * cmp['acc_ci95'][0]:+.2f}, {100 * cmp['acc_ci95'][1]:+.2f}]` | "
            f"ΔMacro-F1 = `{100 * cmp['macro_f1_diff']:+.2f} pp` "
            f"CI95 `[{100 * cmp['macro_f1_ci95'][0]:+.2f}, {100 * cmp['macro_f1_ci95'][1]:+.2f}]`"
        )
    locked = report["methods"]["r1_locked_det"]
    if "abstention_at_oof_thresholds" in locked:
        lines.extend(["", "## 4. `unknown` Abstention on `test_new_camera` (OOF-Selected Thresholds, RULES §3)", ""])
        for k, op in locked["abstention_at_oof_thresholds"].items():
            lines.append(
                f"- `{k}` (`tau={op['threshold_oof']:.3f}`): Coverage = `{100 * op['test_coverage']:.1f}%` "
                f"(`unknown` `{100 * op['test_unknown_rate']:.1f}%`) | Selective Top-1 = **`{100 * op['test_selective_acc']:.2f}%`** (`n={op['test_n_emitted']}`)"
            )
    lines.extend(["", "## 5. Per-Camera Breakdown (`r1_locked_det`)", ""])
    for cam, cm in locked["per_camera"].items():
        lines.append(f"- `{cam}` (`n={cm['n']}`): Top-1 = `{100 * cm['top1_acc']:.2f}%`, Macro-F1 = `{100 * cm['macro_f1']:.2f}%`")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train-features-dir", type=Path, required=True)
    ap.add_argument("--test-features-dir", type=Path, required=True)
    ap.add_argument("--r1-ckpt", type=Path, required=True, help="Dev-locked R1 checkpoint (or primary app ckpt for dual blend)")
    ap.add_argument("--dual-traj-ckpt", type=Path, default=None, help="Optional trajectory ckpt when locked winner is dual_oof_blend")
    ap.add_argument("--dual-meta-json", type=Path, default=None, help="N1_PART_A_REPORT.json to read OOF blend weight/temps")
    ap.add_argument("--static-ckpt", type=Path, default=Path("output/pt_n1/r1_app_static_det.pt"))
    ap.add_argument("--gt-ckpt", type=Path, default=Path("output/pt_n1_part_a/r1a_late_gated_gt.pt"))
    ap.add_argument("--n0-report", type=Path, default=Path("output/pt_n0/N0_REPORT.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("output/pt_n1/test_new_camera"))
    ap.add_argument("--skip-zeroshot", action="store_true")
    args = ap.parse_args(argv)

    marker = args.out_dir / "TEST_RUN_DONE.txt"
    if marker.exists():
        raise RuntimeError(f"One-shot test guard: {marker} already exists! Refusing second test evaluation.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tr_val = load_n0_dataset(args.train_features_dir)
    test = load_test_new_camera(args.test_features_dir)
    tr_cams = set(tr_val["train_cameras"])
    va_cams = set(tr_val["val_cameras"])
    te_cams = set(test["cameras"])
    if (tr_cams | va_cams) & te_cams:
        raise ValueError(f"Camera leakage detected between train/val and test_new_camera: {sorted((tr_cams | va_cams) & te_cams)}")

    classes = test["classes"]
    c2i = {c: i for i, c in enumerate(classes)}
    n_cls = len(classes)
    tr_rows = tr_val["train"]
    y_tr = np.array([c2i[r["label"]] for r in tr_rows], dtype=np.int64)
    y_te = test["y"]
    te_matched = test["matched"]
    te_cams_list = test["camera_list"]
    te_vids = test["video_ids"]

    n0_rep = json.loads(args.n0_report.read_text(encoding="utf-8")) if args.n0_report.is_file() else {}
    methods: dict[str, dict[str, Any]] = {}
    preds: dict[str, np.ndarray] = {}

    # 1. Majority baseline (from train split only)
    maj_cls = int(np.bincount(y_tr, minlength=n_cls).argmax())
    maj_probs = np.zeros((len(y_te), n_cls), dtype=np.float32)
    maj_probs[:, maj_cls] = 1.0
    methods["majority_baseline"], preds["majority_baseline"] = summarize_method(
        maj_probs, y_te, te_matched, classes, te_cams_list, is_logits=False,
    )

    # 2. Frozen CLIP zero-shot on det crops
    if not args.skip_zeroshot:
        text_proto = clip_text_embeddings(classes, device=device)
        zs_probs = zero_shot_probs(test["det_proj"], text_proto)
        methods["zeroshot_det_crop"], preds["zeroshot_det_crop"] = summarize_method(
            zs_probs, y_te, te_matched, classes, te_cams_list, is_logits=False,
        )

    # 3. N0 linear probes (fit on train ONLY with dev-chosen weight_decay from N0_REPORT)
    for key, tr_key, te_arr, inc_m in (
        ("probe_full_frame", "full_cls", test["full_cls_mean"], False),
        ("probe_det_crop", "det_cls", test["det_cls_mean"], True),
    ):
        wd = float(n0_rep.get("methods", {}).get(key, {}).get("weight_decay", 0.01))
        tr_arr = _feature_matrix(tr_rows, (tr_key,))
        probs, _ = fit_l2_linear_probe(tr_arr, y_tr, te_arr, n_cls, weight_decay=wd, device=device)
        methods[key], preds[key] = summarize_method(
            probs, y_te, te_matched, classes, te_cams_list, is_logits=False, include_matched=inc_m,
        )

    # 4. Static MLP baseline
    if args.static_ckpt.is_file():
        st_logits, st_meta = predict_r1_ckpt_logits(args.static_ckpt, test, device=device)
        methods["r1_app_static_det"], preds["r1_app_static_det"] = summarize_method(
            st_logits, y_te, te_matched, classes, te_cams_list, is_logits=True, temperature=st_meta["temperature_oof"],
        )

    # 5. Dev-locked R1 winner (single ckpt OR dual OOF calibrated blend)
    if args.dual_traj_ckpt is not None:
        assert args.dual_meta_json is not None and args.dual_meta_json.is_file()
        part_a = json.loads(args.dual_meta_json.read_text(encoding="utf-8"))
        b_info = part_a["variants"]["r1a_dual_oof_blend_det"]
        app_l, app_meta = predict_r1_ckpt_logits(args.r1_ckpt, test, device=device)
        tr_l, tr_meta = predict_r1_ckpt_logits(args.dual_traj_ckpt, test, device=device)
        vrate = test["det_valid"].mean(axis=1)[:, None]
        w = float(b_info["blend_weight_oof"])
        t_app = float(b_info["app_temp_oof"])
        t_tr = float(b_info["traj_temp_oof"])
        locked_logits = (app_l / t_app) + w * vrate * (tr_l / t_tr)
        locked_name = "r1a_dual_oof_blend_det"
        locked_temp = float(b_info["temperature_oof"])
        locked_abst = b_info.get("abstention_oof_selected", {})
        locked_caus = max(app_meta["max_causality_diff"], tr_meta["max_causality_diff"])
    else:
        locked_logits, l_meta = predict_r1_ckpt_logits(args.r1_ckpt, test, device=device)
        locked_name = l_meta["name"]
        locked_temp = l_meta["temperature_oof"]
        locked_abst = l_meta["abstention_oof_selected"]
        locked_caus = l_meta["max_causality_diff"]

    methods["r1_locked_det"], preds["r1_locked_det"] = summarize_method(
        locked_logits, y_te, te_matched, classes, te_cams_list,
        is_logits=True, temperature=locked_temp, abstention_spec=locked_abst,
    )

    # 6. GT-box ceiling on test_new_camera
    if args.gt_ckpt.is_file():
        gt_logits, gt_meta = predict_r1_ckpt_logits(args.gt_ckpt, test, device=device, view_override="gt")
        methods["r1_gt_ceiling"], preds["r1_gt_ceiling"] = summarize_method(
            gt_logits, y_te, te_matched, classes, te_cams_list,
            is_logits=True, temperature=gt_meta["temperature_oof"], include_matched=False,
        )

    cmp_pairs = [
        ("r1_locked_det vs probe_det_crop", "r1_locked_det", "probe_det_crop"),
        ("r1_locked_det vs probe_full_frame", "r1_locked_det", "probe_full_frame"),
    ]
    if "zeroshot_det_crop" in preds:
        cmp_pairs.insert(0, ("r1_locked_det vs zeroshot_det_crop", "r1_locked_det", "zeroshot_det_crop"))
    if "r1_app_static_det" in preds:
        cmp_pairs.append(("r1_locked_det vs r1_app_static_det", "r1_locked_det", "r1_app_static_det"))
    if "r1_gt_ceiling" in preds:
        cmp_pairs.append(("r1_gt_ceiling vs r1_locked_det", "r1_gt_ceiling", "r1_locked_det"))

    comparisons = {
        label: paired_video_bootstrap(y_te, preds[a], preds[b], te_vids, n_cls, n_iters=BOOTSTRAP_ITERS)
        for label, a, b in cmp_pairs
    }

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+07:00"),
        "protocol": "meva_split_v3_test_new_camera_one_shot",
        "locked_r1_name": locked_name,
        "locked_max_causality_diff": locked_caus,
        "n_test": len(y_te),
        "n_test_videos": test["n_videos"],
        "train_cameras": sorted(tr_cams),
        "val_cameras": sorted(va_cams),
        "test_cameras": sorted(te_cams),
        "detector_recall": test["recall"],
        "event_match_rate": round(float(te_matched.mean()), 4),
        "frame_match_rate": round(float(test["det_valid"].mean()), 4),
        "methods": methods,
        "comparisons": comparisons,
    }
    (args.out_dir / "TEST_REPORT.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (args.out_dir / "TEST_REPORT.md").write_text(format_markdown(report), encoding="utf-8")
    marker.write_text(
        f"DONE {report['timestamp']} locked={locked_name} n_test={report['n_test']} "
        f"top1={methods['r1_locked_det']['top1_acc']} macro_f1={methods['r1_locked_det']['macro_f1']}\n",
        encoding="utf-8",
    )
    print(format_markdown(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
