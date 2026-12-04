"""Stage 2 N0 evaluation: compare CLIP zero-shot and L2 linear probes on MEVA split-v3 unseen cameras.

Evaluates on `validation` (5 held-out cameras: G300, G421, G509, G638, G639) trained strictly on
`train` (14 cameras), NEVER touching `test_new_camera`. Compares:
  - Majority-class baseline
  - CLIP ViT-L/14 zero-shot (`full_proj`, `gt_proj`, `det_proj`)
  - L2 linear probe (regularization C tuned via camera-grouped CV inside `train` only) on:
    `full_cls`, `gt_cls`, `det_cls`, `gt_cls+full_cls`, `det_cls+full_cls`, `det_cls+full_cls+det_traj`
  - Reports paired bootstrap CI95 (resampled by video) and full D-FINE-M person recall on MEVA GT boxes.

  python -m scripts.eval_pt_n0_meva_probe --features-dir D:/datasets/meva_n0_clip_dfine --out-dir output/pt_n0
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from online_lvc_pt.infra.clip_encoder import CLIP_L14
from online_lvc_pt.meva_crops import merge_recall_counts
from scripts.fetch_meva_kf1_subset import LABELS

DEFAULT_OUT = Path("output/pt_n0")
WEIGHT_DECAYS = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
BOOTSTRAP_ITERS = 1000
SEED = 20261202


def load_n0_dataset(features_dir: Path) -> dict[str, Any]:
    """Load all `.npz` video feature files and enforce strict train/validation camera disjointness."""
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    recall_by_split: dict[str, list[dict[str, int]]] = {"train": [], "validation": []}
    for p in sorted(features_dir.glob("*.npz")):
        if ".tmp" in p.name:
            continue
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"]))
            sp = meta["split"]
            if sp not in splits:
                continue  # never touch test_new_camera in N0
            recall_by_split[sp].append(meta["recall"]["counts"])
            full_cls = d["full_cls"].astype(np.float32)  # [E, T, 1024]
            gt_cls = d["gt_cls"].astype(np.float32)
            det_cls = d["det_cls"].astype(np.float32)
            full_proj = d["full_proj"].astype(np.float32)  # [E, 768]
            gt_proj = d["gt_proj"].astype(np.float32)
            det_proj = d["det_proj"].astype(np.float32)
            gt_traj = d["gt_traj"].astype(np.float32)  # [E, T, 8]
            det_traj = d["det_traj"].astype(np.float32)
            matched = d["event_matched"].astype(bool)
            for i, ev in enumerate(meta["events"]):
                splits[sp].append({
                    "video_id": meta["video_id"],
                    "camera": meta["camera"],
                    "label": ev["label"],
                    "event_matched": bool(matched[i]),
                    "full_cls": full_cls[i].mean(axis=0),
                    "gt_cls": gt_cls[i].mean(axis=0),
                    "det_cls": det_cls[i].mean(axis=0),
                    "full_proj": full_proj[i],
                    "gt_proj": gt_proj[i],
                    "det_proj": det_proj[i],
                    "gt_traj": np.concatenate([gt_traj[i].mean(axis=0), gt_traj[i].std(axis=0)]),
                    "det_traj": np.concatenate([det_traj[i].mean(axis=0), det_traj[i].std(axis=0)]),
                })
    train_cams = {r["camera"] for r in splits["train"]}
    val_cams = {r["camera"] for r in splits["validation"]}
    overlap = train_cams & val_cams
    if overlap:
        raise ValueError(f"train and validation share cameras: {sorted(overlap)}")
    return {
        "train": splits["train"],
        "validation": splits["validation"],
        "train_cameras": sorted(train_cams),
        "val_cameras": sorted(val_cams),
        "recall": {sp: merge_recall_counts(rows) for sp, rows in recall_by_split.items()},
    }


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    f1s: list[float] = []
    for c in range(n_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        if tp + fn == 0:
            continue  # only average over classes present in y_true
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> dict[str, float]:
    pred = probs.argmax(axis=1)
    acc = float((pred == y_true).mean())
    top3 = np.argsort(-probs, axis=1)[:, : min(3, n_classes)]
    acc3 = float(np.any(top3 == y_true[:, None], axis=1).mean())
    mf1 = _macro_f1(y_true, pred, n_classes)
    return {"top1_acc": round(acc, 4), "top3_acc": round(acc3, 4), "macro_f1": round(mf1, 4)}


def paired_video_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    video_ids: list[str],
    n_classes: int,
    n_iters: int = BOOTSTRAP_ITERS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Paired bootstrap CI95 (resampled by video) for `acc(A) - acc(B)` and `macro_f1(A) - macro_f1(B)`."""
    by_vid: dict[str, list[int]] = {}
    for i, v in enumerate(video_ids):
        by_vid.setdefault(v, []).append(i)
    groups = [np.array(idxs, dtype=np.int64) for idxs in by_vid.values()]
    n_g = len(groups)
    rng = np.random.default_rng(seed)
    acc_diffs = np.empty(n_iters, dtype=np.float64)
    f1_diffs = np.empty(n_iters, dtype=np.float64)
    for k in range(n_iters):
        pick = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([groups[g] for g in pick])
        yt = y_true[idx]
        pa, pb = pred_a[idx], pred_b[idx]
        acc_diffs[k] = float((pa == yt).mean() - (pb == yt).mean())
        f1_diffs[k] = _macro_f1(yt, pa, n_classes) - _macro_f1(yt, pb, n_classes)
    obs_acc = float((pred_a == y_true).mean() - (pred_b == y_true).mean())
    obs_f1 = _macro_f1(y_true, pred_a, n_classes) - _macro_f1(y_true, pred_b, n_classes)
    return {
        "acc_diff": round(obs_acc, 4),
        "acc_ci95": [round(float(np.percentile(acc_diffs, 2.5)), 4), round(float(np.percentile(acc_diffs, 97.5)), 4)],
        "macro_f1_diff": round(obs_f1, 4),
        "macro_f1_ci95": [round(float(np.percentile(f1_diffs, 2.5)), 4), round(float(np.percentile(f1_diffs, 97.5)), 4)],
    }


def _standardize(x_tr: np.ndarray, x_va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x_tr.mean(axis=0, keepdims=True)
    std = x_tr.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (x_tr - mean) / std, (x_va - mean) / std


def fit_l2_linear_probe(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    n_classes: int,
    weight_decay: float,
    device: str,
    steps: int = 200,
    seed: int = SEED,
) -> tuple[np.ndarray, float]:
    """Fit L2-regularized multinomial logistic regression with L-BFGS; returns `(val_probs, weight_delta)`."""
    torch.manual_seed(seed)
    x_tr_s, x_va_s = _standardize(x_tr, x_va)
    xt = torch.from_numpy(x_tr_s.astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    xv = torch.from_numpy(x_va_s.astype(np.float32)).to(device)

    head = nn.Linear(xt.shape[1], n_classes).to(device)
    init_w = head.weight.detach().clone()
    opt = torch.optim.LBFGS(head.parameters(), lr=1.0, max_iter=steps, line_search_fn="strong_wolfe")
    ce = nn.CrossEntropyLoss()

    def closure() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        loss = ce(head(xt), yt) + 0.5 * weight_decay * (head.weight.pow(2).sum() / max(1, len(yt)))
        loss.backward()
        return loss

    opt.step(closure)
    delta = float((head.weight.detach() - init_w).norm().item())
    with torch.no_grad():
        probs = torch.softmax(head(xv), dim=-1).cpu().numpy()
    return probs, delta


def tune_weight_decay_camera_cv(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    cameras: list[str],
    n_classes: int,
    device: str,
    n_folds: int = 4,
) -> float:
    """Select L2 weight_decay strictly inside `train` using camera-grouped folds (zero dev leakage)."""
    uniq_cams = sorted(set(cameras))
    cam_fold = {c: i % n_folds for i, c in enumerate(uniq_cams)}
    folds = np.array([cam_fold[c] for c in cameras], dtype=np.int64)
    best_wd, best_score = WEIGHT_DECAYS[0], -1.0
    for wd in WEIGHT_DECAYS:
        preds = np.zeros_like(y_tr)
        for f in range(n_folds):
            va_m = folds == f
            tr_m = ~va_m
            if not bool(va_m.any()) or not bool(tr_m.any()):
                continue
            probs, _ = fit_l2_linear_probe(x_tr[tr_m], y_tr[tr_m], x_tr[va_m], n_classes, wd, device, steps=80)
            preds[va_m] = probs.argmax(axis=1)
        score = 0.5 * float((preds == y_tr).mean()) + 0.5 * _macro_f1(y_tr, preds, n_classes)
        if score > best_score:
            best_score, best_wd = score, wd
    return best_wd


@torch.no_grad()
def clip_text_embeddings(class_names: list[str], device: str) -> np.ndarray:
    """Encode MEVA action prompts using the pinned frozen CLIP ViT-L/14 text tower."""
    from transformers import CLIPModel, CLIPTokenizer

    tok = CLIPTokenizer.from_pretrained(CLIP_L14.name, revision=CLIP_L14.revision)
    model = CLIPModel.from_pretrained(CLIP_L14.name, revision=CLIP_L14.revision).to(device).eval()
    prompts = [f"A surveillance camera video of {LABELS[c].lower()}" for c in class_names]
    inputs = tok(prompts, padding=True, truncation=True, return_tensors="pt").to(device)
    text_out = model.text_model(**inputs).pooler_output
    feats = model.text_projection(text_out).float()
    feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    return feats.cpu().numpy()


def zero_shot_probs(proj: np.ndarray, text_emb: np.ndarray, temp: float = 100.0) -> np.ndarray:
    norms = np.linalg.norm(proj, axis=-1, keepdims=True)
    unit = proj / np.maximum(norms, 1e-8)
    logits = (unit @ text_emb.T) * temp
    logits = logits - logits.max(axis=1, keepdims=True)
    ex = np.exp(logits)
    return ex / ex.sum(axis=1, keepdims=True)


def _feature_matrix(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> np.ndarray:
    return np.concatenate([np.stack([r[k] for r in rows], axis=0) for k in keys], axis=1)


def format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Stage 2 — N0: MEVA Full-Res Person Crop vs Full-Frame CLIP Probe (Dev Unseen Cameras)",
        "",
        f"- Train: `{report['n_train']}` events across `{len(report['train_cameras'])}` cameras (`{', '.join(report['train_cameras'])}`)",
        f"- Validation (unseen cameras): `{report['n_val']}` events across `{len(report['val_cameras'])}` cameras (`{', '.join(report['val_cameras'])}`)",
        "- `test_new_camera` untouched (`0` test evaluations).",
        "",
        "## 1. D-FINE-M (Apache-2.0) Person Recall on MEVA Validation GT Boxes",
        "",
    ]
    rv = report["detector_recall"]["validation"]
    lines.append(
        f"- Overall: **Recall@0.5 = {100 * rv['rates']['recall_05']:.1f}%**, "
        f"**Recall@0.3 = {100 * rv['rates']['recall_03']:.1f}%** "
        f"(event match rate: **{100 * report['val_event_match_rate']:.1f}%**)"
    )
    lines.append(
        f"- By GT height (@0.5): small (<64px) `{100 * rv['rates']['small_recall_05']:.1f}%` | "
        f"medium (64–128px) `{100 * rv['rates']['medium_recall_05']:.1f}%` | "
        f"large (>=128px) `{100 * rv['rates']['large_recall_05']:.1f}%`"
    )
    lines.extend([
        "",
        "## 2. Action Recognition on Unseen MEVA Cameras (Validation, 22 classes)",
        "",
        "| Method | Top-1 Acc | Macro-F1 | Top-3 Acc | Notes |",
        "|---|---:|---:|---:|---|",
    ])
    for name, res in report["methods"].items():
        note = f"wd={res['weight_decay']}, dW={res['weight_delta']:.2f}" if "weight_decay" in res else res.get("note", "")
        lines.append(
            f"| `{name}` | {100 * res['top1_acc']:.2f}% | {100 * res['macro_f1']:.2f}% | "
            f"{100 * res['top3_acc']:.2f}% | {note} |"
        )
    lines.extend(["", "## 3. Paired Bootstrap Comparisons (by video, 1000 resamples)", ""])
    for name, cmp in report["comparisons"].items():
        lines.append(
            f"- **{name}**: ΔAcc = `{100 * cmp['acc_diff']:+.2f} pp` "
            f"CI95 `[{100 * cmp['acc_ci95'][0]:+.2f}, {100 * cmp['acc_ci95'][1]:+.2f}]` | "
            f"ΔMacro-F1 = `{100 * cmp['macro_f1_diff']:+.2f} pp` "
            f"CI95 `[{100 * cmp['macro_f1_ci95'][0]:+.2f}, {100 * cmp['macro_f1_ci95'][1]:+.2f}]`"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--skip-zero-shot", action="store_true")
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = load_n0_dataset(args.features_dir)
    tr_rows, va_rows = data["train"], data["validation"]
    if not tr_rows or not va_rows:
        raise RuntimeError(f"empty split: train={len(tr_rows)}, val={len(va_rows)}")

    classes = sorted(LABELS)
    c2i = {c: i for i, c in enumerate(classes)}
    y_tr = np.array([c2i[r["label"]] for r in tr_rows], dtype=np.int64)
    y_va = np.array([c2i[r["label"]] for r in va_rows], dtype=np.int64)
    tr_cams = [r["camera"] for r in tr_rows]
    va_vids = [r["video_id"] for r in va_rows]
    va_matched = np.array([r["event_matched"] for r in va_rows], dtype=bool)
    n_cls = len(classes)

    methods: dict[str, dict[str, Any]] = {}
    preds_map: dict[str, np.ndarray] = {}

    # 1. Majority-class baseline
    maj_c = Counter(y_tr.tolist()).most_common(1)[0][0]
    maj_probs = np.zeros((len(y_va), n_cls), dtype=np.float32)
    maj_probs[:, maj_c] = 1.0
    methods["majority_baseline"] = {**evaluate_predictions(y_va, maj_probs, n_cls), "note": classes[maj_c]}
    preds_map["majority_baseline"] = maj_probs.argmax(axis=1)

    # 2. CLIP zero-shot across all 3 views
    if not args.skip_zero_shot:
        text_emb = clip_text_embeddings(classes, device)
        for tag, key in (("zeroshot_full", "full_proj"), ("zeroshot_gt_crop", "gt_proj"), ("zeroshot_det_crop", "det_proj")):
            probs = zero_shot_probs(_feature_matrix(va_rows, (key,)), text_emb)
            methods[tag] = {**evaluate_predictions(y_va, probs, n_cls), "note": "frozen CLIP-L/14 text prompt"}
            preds_map[tag] = probs.argmax(axis=1)

    # 3. L2 Linear probes (weight_decay tuned strictly via camera-grouped CV inside train)
    probe_specs = (
        ("probe_full_frame", ("full_cls",)),
        ("probe_gt_crop", ("gt_cls",)),
        ("probe_det_crop", ("det_cls",)),
        ("probe_gt_crop_plus_full", ("gt_cls", "full_cls")),
        ("probe_det_crop_plus_full", ("det_cls", "full_cls")),
        ("probe_det_crop_full_traj", ("det_cls", "full_cls", "det_traj")),
    )
    for name, keys in probe_specs:
        x_tr = _feature_matrix(tr_rows, keys)
        x_va = _feature_matrix(va_rows, keys)
        wd = tune_weight_decay_camera_cv(x_tr, y_tr, tr_cams, n_cls, device)
        probs, delta = fit_l2_linear_probe(x_tr, y_tr, x_va, n_cls, wd, device)
        res = evaluate_predictions(y_va, probs, n_cls)
        if "det_" in name and bool(va_matched.any()):
            res["matched_only_top1_acc"] = evaluate_predictions(y_va[va_matched], probs[va_matched], n_cls)["top1_acc"]
        methods[name] = {**res, "weight_decay": wd, "weight_delta": round(delta, 4)}
        preds_map[name] = probs.argmax(axis=1)

    pairs = [
        ("probe_gt_crop vs probe_full_frame", "probe_gt_crop", "probe_full_frame"),
        ("probe_det_crop vs probe_full_frame", "probe_det_crop", "probe_full_frame"),
        ("probe_det_crop_plus_full vs probe_full_frame", "probe_det_crop_plus_full", "probe_full_frame"),
        ("probe_det_crop_full_traj vs probe_full_frame", "probe_det_crop_full_traj", "probe_full_frame"),
        ("probe_det_crop vs majority_baseline", "probe_det_crop", "majority_baseline"),
    ]
    if "zeroshot_det_crop" in preds_map:
        pairs.append(("probe_det_crop vs zeroshot_det_crop", "probe_det_crop", "zeroshot_det_crop"))
    comparisons = {
        label: paired_video_bootstrap(y_va, preds_map[a], preds_map[b], va_vids, n_cls)
        for label, a, b in pairs
    }

    report = {
        "n_train": len(tr_rows),
        "n_val": len(va_rows),
        "train_cameras": data["train_cameras"],
        "val_cameras": data["val_cameras"],
        "val_event_match_rate": round(float(va_matched.mean()), 4),
        "detector_recall": data["recall"],
        "methods": methods,
        "comparisons": comparisons,
    }
    (args.out_dir / "N0_REPORT.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (args.out_dir / "N0_REPORT.md").write_text(format_markdown(report), encoding="utf-8")
    print(format_markdown(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
