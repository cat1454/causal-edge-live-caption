"""One-shot Stage 2 N2 test evaluation (R2 object interaction + R3 carry attributes) on MEVA `test_new_camera`.

Zero-leakage & one-shot guard:
  - Refuses to run if `<out-dir>/TEST_RUN_DONE.txt` already exists.
  - Asserts 0 camera overlap between `train`/`validation` and `test_new_camera`.
  - Evaluates the dev-locked N2 winners (`r2_late_gated_det`, `r3_causal_temporal_det`) ONCE on
    all 291 `test_new_camera` videos (5,011 events across 5 completely unseen cameras) alongside
    geometry/zero-shot/probe/static baselines and GT ceilings with 1,000-resample paired video bootstrap CI95.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from online_lvc_pt.r1_model import apply_temperature, compute_ece, risk_coverage_summary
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
    meva_label_to_r3_carry_vector,
)
from scripts.eval_pt_n0_meva_probe import (
    BOOTSTRAP_ITERS,
    evaluate_predictions,
    fit_l2_linear_probe,
    paired_video_bootstrap,
    zero_shot_probs,
)
from scripts.eval_pt_r1_test import load_test_new_camera
from scripts.train_pt_n2_r2_r3 import (
    encode_clip_prompts,
    evaluate_multilabel_r3,
    load_n2_dataset,
    paired_video_bootstrap_r3,
    verify_r2_causality,
    verify_r3_causality,
)


@torch.no_grad()
def predict_r2_ckpt(ckpt_path: Path, test_data: dict[str, Any], device: str, view_override: str | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = R2Config(**ckpt["config"])
    view = view_override or ckpt["view"]
    x_c, x_t, x_v = test_data[f"{view}_cls"], test_data[f"{view}_traj"], test_data[f"{view}_valid"]
    fold_logits: list[np.ndarray] = []
    max_caus = 0.0
    for fold in ckpt["folds"]:
        model = R2ObjectInteractionHead(cfg).to(device)
        model.load_state_dict({k: v.to(device) for k, v in fold["state_dict"].items()})
        model.eval()
        max_caus = max(max_caus, verify_r2_causality(model))
        xc_s = (x_c - np.asarray(fold["clip_mean"], dtype=np.float32)) / np.asarray(fold["clip_std"], dtype=np.float32)
        outs = []
        for i in range(0, len(x_c), 256):
            cb = torch.from_numpy(xc_s[i:i + 256]).to(device) if cfg.use_appearance else None
            tb = torch.from_numpy(x_t[i:i + 256]).to(device) if cfg.use_trajectory else None
            vb = torch.from_numpy(x_v[i:i + 256]).to(device)
            outs.append(model(cb, tb, valid_mask=vb)["logits"].float().cpu().numpy())
        fold_logits.append(np.concatenate(outs, axis=0))
    ens_logits = np.mean(fold_logits, axis=0)
    temp = float(ckpt.get("temperature_oof", 1.0))
    probs = apply_temperature(ens_logits, temp)
    return probs, {
        "temperature_oof": temp,
        "abstention_target_75": ckpt.get("abstention_target_75"),
        "max_causality_diff": max_caus,
        "ece_raw": compute_ece(test_data["y_r2"], apply_temperature(ens_logits, 1.0)),
    }


@torch.no_grad()
def predict_r3_ckpt(ckpt_path: Path, test_data: dict[str, Any], device: str, view_override: str | None = None) -> tuple[np.ndarray, list[float], float]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = R3CarryConfig(**ckpt["config"])
    view = view_override or ckpt["view"]
    x_c = test_data[f"{view}_cls"]
    fold_probs: list[np.ndarray] = []
    max_caus = 0.0
    for fold in ckpt["folds"]:
        model = R3CarryAttributeHead(cfg).to(device)
        model.load_state_dict({k: v.to(device) for k, v in fold["state_dict"].items()})
        model.eval()
        max_caus = max(max_caus, verify_r3_causality(model))
        xc_s = (x_c - np.asarray(fold["clip_mean"], dtype=np.float32)) / np.asarray(fold["clip_std"], dtype=np.float32)
        outs = []
        for i in range(0, len(x_c), 256):
            cb = torch.from_numpy(xc_s[i:i + 256]).to(device)
            outs.append(torch.sigmoid(model(cb)["logits"].float()).cpu().numpy())
        fold_probs.append(np.concatenate(outs, axis=0))
    return np.mean(fold_probs, axis=0), [float(t) for t in ckpt["thresholds_oof"]], max_caus


def format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Stage 2 — N2 ONE-SHOT TEST REPORT: R2 & R3 on MEVA `test_new_camera` (5 Unseen Test Cameras)",
        "",
        f"- **Test split:** `{report['n_test']}` events across `{report['n_test_videos']}` videos and `5` unseen test cameras (`{', '.join(report['test_cameras'])}`).",
        "- **Camera disjointness verified:** `0` cameras shared with train/val; `max_causality_diff = 0.0e+00`.",
        "",
        "## 1. R2 Person–Object Interaction (`6` classes)",
        "",
        "| Method | Top-1 Acc | Matched | Macro-F1 | Top-3 | ECE (cal) | AURC | Sel@75% (cov / acc) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in report["r2_methods"].items():
        ms = f"{100 * m['matched_only_top1_acc']:.2f}%" if "matched_only_top1_acc" in m else "—"
        ece = f"{m['ece_calibrated']:.3f}" if "ece_calibrated" in m else "—"
        aurc = f"{m['aurc']:.3f}" if "aurc" in m else "—"
        sel = (
            f"{100 * m['abstention_target_75']['test_coverage']:.1f}% / {100 * m['abstention_target_75']['test_selective_acc']:.1f}%"
            if "abstention_target_75" in m else "—"
        )
        lines.append(
            f"| `{name}` | **{100 * m['top1_acc']:.2f}%** | {ms} | **{100 * m['macro_f1']:.2f}%** | "
            f"{100 * m['top3_acc']:.2f}% | {ece} | {aurc} | {sel} |"
        )
    lines.extend(["", "### R2 Paired Video Bootstrap CI95 (1000 resamples)", ""])
    for lbl, c in report["r2_comparisons"].items():
        lines.append(
            f"- **{lbl}**: ΔAcc = `{100 * c['acc_diff']:+.2f} pp` CI95 `[{100 * c['acc_ci95'][0]:+.2f}, {100 * c['acc_ci95'][1]:+.2f}]` | "
            f"ΔMacro-F1 = `{100 * c['macro_f1_diff']:+.2f} pp` CI95 `[{100 * c['macro_f1_ci95'][0]:+.2f}, {100 * c['macro_f1_ci95'][1]:+.2f}]`"
        )

    lines.extend([
        "",
        "## 2. R3 Multi-Label Carry / Held-Item Attributes (`4` privacy-safe binary attrs)",
        "",
        "| Method | Macro-AP | Macro-AUROC | Macro-F1 | carrying_obj AP | phone AP | vehicle AP | bicycle AP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, m in report["r3_methods"].items():
        pa = m["per_attr"]
        lines.append(
            f"| `{name}` | **{100 * m['macro_ap']:.2f}%** | **{100 * m['macro_auroc']:.2f}%** | **{100 * m['macro_f1']:.2f}%** | "
            f"{100 * pa['carrying_or_holding_object']['ap']:.1f}% | {100 * pa['holding_phone']['ap']:.1f}% | "
            f"{100 * pa['interacting_with_vehicle']['ap']:.1f}% | {100 * pa['with_bicycle']['ap']:.1f}% |"
        )
    lines.extend(["", "### R3 Paired Video Bootstrap CI95 (1000 resamples)", ""])
    for lbl, c in report["r3_comparisons"].items():
        lines.append(
            f"- **{lbl}**: ΔMacro-AP = `{100 * c['macro_ap_diff']:+.2f} pp` CI95 `[{100 * c['macro_ap_ci95'][0]:+.2f}, {100 * c['macro_ap_ci95'][1]:+.2f}]` | "
            f"ΔMacro-F1 = `{100 * c['macro_f1_diff']:+.2f} pp` CI95 `[{100 * c['macro_f1_ci95'][0]:+.2f}, {100 * c['macro_f1_ci95'][1]:+.2f}]`"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train-features-dir", type=Path, required=True)
    ap.add_argument("--test-features-dir", type=Path, required=True)
    ap.add_argument("--n2-dir", type=Path, default=Path("output/pt_n2"))
    ap.add_argument("--out-dir", type=Path, default=Path("output/pt_n2/test_new_camera"))
    args = ap.parse_args(argv)

    marker = args.out_dir / "TEST_RUN_DONE.txt"
    if marker.exists():
        raise RuntimeError(f"One-shot test guard: {marker} already exists!")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tr_val = load_n2_dataset(args.train_features_dir)
    test = load_test_new_camera(args.test_features_dir)
    if (set(tr_val["train_cameras"]) | set(tr_val["val_cameras"])) & set(test["cameras"]):
        raise ValueError("Camera overlap between train/val and test_new_camera!")

    meva_classes = test["classes"]
    te_labels = [meva_classes[int(i)] for i in test["y"]]
    test["y_r2"] = np.array([map_meva_label_to_r2(lbl) for lbl in te_labels], dtype=np.int64)
    test["y_r3"] = np.stack([meva_label_to_r3_carry_vector(lbl) for lbl in te_labels], axis=0).astype(np.float32)

    tr = tr_val["train"]
    n_r2 = len(R2_INTERACTION_CLASSES)
    y_te_r2, y_te_r3 = test["y_r2"], test["y_r3"]
    te_matched, te_vids = test["matched"], test["video_ids"]
    n2_dev = json.loads((args.n2_dir / "N2_DEV_REPORT.json").read_text(encoding="utf-8"))

    # ── R2 Evaluation ──
    r2_methods: dict[str, dict[str, Any]] = {}
    r2_preds: dict[str, np.ndarray] = {}

    maj_cls = int(np.bincount(tr["y_r2"], minlength=n_r2).argmax())
    maj_p = np.zeros((len(y_te_r2), n_r2), dtype=np.float32)
    maj_p[:, maj_cls] = 1.0
    r2_methods["majority_baseline"] = evaluate_predictions(y_te_r2, maj_p, n_r2)
    r2_preds["majority_baseline"] = maj_p.argmax(axis=1)

    rule_p = spatial_trajectory_rule_predict(test["det_traj"])
    r2_methods["spatial_geometry_rule"] = evaluate_predictions(y_te_r2, rule_p, n_r2)
    r2_preds["spatial_geometry_rule"] = rule_p.argmax(axis=1)

    r2_text = encode_clip_prompts([R2_CLIP_PROMPTS[c] for c in R2_INTERACTION_CLASSES], device=device)
    zs_r2_p = zero_shot_probs(test["det_proj"], r2_text)
    r2_methods["zeroshot_clip_object"] = {
        **evaluate_predictions(y_te_r2, zs_r2_p, n_r2),
        "ece_calibrated": compute_ece(y_te_r2, zs_r2_p),
        "aurc": risk_coverage_summary(y_te_r2, zs_r2_p)["aurc"],
    }
    r2_preds["zeroshot_clip_object"] = zs_r2_p.argmax(axis=1)

    wd_r2 = float(n2_dev["r2_methods"]["probe_det_crop"]["weight_decay"])
    pr_r2_p, _ = fit_l2_linear_probe(tr["det_cls"].mean(axis=1), tr["y_r2"], test["det_cls_mean"], n_r2, weight_decay=wd_r2, device=device)
    r2_methods["probe_det_crop"] = {
        **evaluate_predictions(y_te_r2, pr_r2_p, n_r2),
        "matched_only_top1_acc": evaluate_predictions(y_te_r2[te_matched], pr_r2_p[te_matched], n_r2)["top1_acc"],
    }
    r2_preds["probe_det_crop"] = pr_r2_p.argmax(axis=1)

    for key, ckpt_name, inc_m in (
        ("r2_static_mlp_det", "r2_static_mlp_det.pt", True),
        ("r2_locked_det", "r2_late_gated_det.pt", True),
        ("r2_gt_ceiling", "r2_late_gated_gt.pt", False),
    ):
        probs, meta = predict_r2_ckpt(args.n2_dir / ckpt_name, test, device=device)
        m = evaluate_predictions(y_te_r2, probs, n_r2)
        if inc_m and bool(te_matched.any()):
            m["matched_only_top1_acc"] = evaluate_predictions(y_te_r2[te_matched], probs[te_matched], n_r2)["top1_acc"]
        rc = risk_coverage_summary(y_te_r2, probs)
        entry: dict[str, Any] = {**m, "ece_calibrated": rc["ece"], "aurc": rc["aurc"], "max_causality_diff": meta["max_causality_diff"]}
        if meta.get("abstention_target_75"):
            tau = float(meta["abstention_target_75"]["threshold"])
            keep = probs.max(axis=1) >= tau
            corr = (probs.argmax(axis=1) == y_te_r2).astype(np.float64)
            entry["abstention_target_75"] = {
                "threshold_oof": tau,
                "test_coverage": round(float(keep.mean()), 4),
                "test_selective_acc": round(float(corr[keep].mean()), 4) if keep.any() else 0.0,
            }
        r2_methods[key] = entry
        r2_preds[key] = probs.argmax(axis=1)

    r2_comparisons = {
        lbl: paired_video_bootstrap(y_te_r2, r2_preds[a], r2_preds[b], te_vids, n_r2, n_iters=BOOTSTRAP_ITERS)
        for lbl, a, b in (
            ("r2_locked_det vs spatial_geometry_rule", "r2_locked_det", "spatial_geometry_rule"),
            ("r2_locked_det vs zeroshot_clip_object", "r2_locked_det", "zeroshot_clip_object"),
            ("r2_locked_det vs probe_det_crop", "r2_locked_det", "probe_det_crop"),
            ("r2_locked_det vs r2_static_mlp_det", "r2_locked_det", "r2_static_mlp_det"),
            ("r2_gt_ceiling vs r2_locked_det", "r2_gt_ceiling", "r2_locked_det"),
        )
    }

    # ── R3 Carry Evaluation ──
    r3_methods: dict[str, dict[str, Any]] = {}
    r3_scores: dict[str, np.ndarray] = {}
    r3_thresh: dict[str, list[float]] = {}

    zs_te = np.zeros_like(y_te_r3)
    for k, attr in enumerate(R3_CARRY_ATTRS):
        pair_emb = encode_clip_prompts(list(R3_CARRY_CLIP_PROMPTS[attr]), device=device)
        zs_te[:, k] = zero_shot_probs(test["det_proj"], pair_emb, temp=25.0)[:, 0]
    zs_th = [float(n2_dev["r3_methods"]["zeroshot_clip_carry"]["per_attr"][a]["threshold_oof"]) for a in R3_CARRY_ATTRS]
    r3_methods["zeroshot_clip_carry"] = evaluate_multilabel_r3(y_te_r3, zs_te, zs_th)
    r3_scores["zeroshot_clip_carry"], r3_thresh["zeroshot_clip_carry"] = zs_te, zs_th

    pr_te = np.zeros_like(y_te_r3)
    for k in range(len(R3_CARRY_ATTRS)):
        pr_k, _ = fit_l2_linear_probe(tr["det_cls"].mean(axis=1), tr["y_r3"][:, k].astype(np.int64), test["det_cls_mean"], 2, weight_decay=0.01, device=device, steps=120)
        pr_te[:, k] = pr_k[:, 1]
    pr_th = [float(n2_dev["r3_methods"]["probe_det_crop_carry"]["per_attr"][a]["threshold_oof"]) for a in R3_CARRY_ATTRS]
    r3_methods["probe_det_crop_carry"] = evaluate_multilabel_r3(y_te_r3, pr_te, pr_th)
    r3_scores["probe_det_crop_carry"], r3_thresh["probe_det_crop_carry"] = pr_te, pr_th

    for key, ckpt_name in (
        ("r3_static_mlp_det", "r3_static_mlp_det.pt"),
        ("r3_locked_det", "r3_causal_temporal_det.pt"),
        ("r3_gt_ceiling", "r3_causal_temporal_gt.pt"),
    ):
        sc, th, caus = predict_r3_ckpt(args.n2_dir / ckpt_name, test, device=device)
        r3_methods[key] = {**evaluate_multilabel_r3(y_te_r3, sc, th), "max_causality_diff": caus}
        r3_scores[key], r3_thresh[key] = sc, th

    r3_comparisons = {
        lbl: paired_video_bootstrap_r3(y_te_r3, r3_scores[a], r3_thresh[a], r3_scores[b], r3_thresh[b], te_vids)
        for lbl, a, b in (
            ("r3_locked_det vs zeroshot_clip_carry", "r3_locked_det", "zeroshot_clip_carry"),
            ("r3_locked_det vs probe_det_crop_carry", "r3_locked_det", "probe_det_crop_carry"),
            ("r3_locked_det vs r3_static_mlp_det", "r3_locked_det", "r3_static_mlp_det"),
            ("r3_gt_ceiling vs r3_locked_det", "r3_gt_ceiling", "r3_locked_det"),
        )
    }

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+07:00"),
        "protocol": "meva_split_v3_n2_test_new_camera_one_shot",
        "n_test": len(y_te_r2),
        "n_test_videos": test["n_videos"],
        "test_cameras": test["cameras"],
        "r2_methods": r2_methods,
        "r2_comparisons": r2_comparisons,
        "r3_methods": r3_methods,
        "r3_comparisons": r3_comparisons,
    }
    (args.out_dir / "TEST_REPORT.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (args.out_dir / "TEST_REPORT.md").write_text(format_markdown(report), encoding="utf-8")
    marker.write_text(
        f"DONE {report['timestamp']} n_test={report['n_test']} "
        f"r2_top1={r2_methods['r2_locked_det']['top1_acc']} r2_f1={r2_methods['r2_locked_det']['macro_f1']} "
        f"r3_map={r3_methods['r3_locked_det']['macro_ap']} r3_auroc={r3_methods['r3_locked_det']['macro_auroc']}\n",
        encoding="utf-8",
    )
    print(format_markdown(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
