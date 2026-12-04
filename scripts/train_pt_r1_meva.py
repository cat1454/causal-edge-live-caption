"""Stage 2 N1: Train and ablate causal R1 person-action heads on MEVA split-v3 unseen cameras (dev only).

Zero-leakage protocol:
  - Uses ONLY `train` (14 cameras) and `validation` (5 held-out cameras); `test_new_camera` is NEVER touched.
  - Every model is trained as a 4-fold camera-grouped ensemble strictly inside the 14 training cameras:
    each fold selects its own best epoch ONLY on its held-out training cameras (zero peeks at `validation`).
  - Evaluates the ensemble on `validation` alongside N0 static baselines (`probe_det_crop`, `zeroshot_det_crop`,
    `majority_baseline`), computes paired video bootstrap CI95 (1000 resamples), reversed-action-pair accuracy,
    `||ΔW||_2 > 0`, and strict FP32 causality verification (`< 1e-5`).

  python -m scripts.train_pt_r1_meva --features-dir D:/datasets/meva_n0_clip_dfine --out-dir output/pt_n1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from online_lvc_pt.r1_model import R1Config, R1PersonActionHead
from scripts.eval_pt_n0_meva_probe import (
    BOOTSTRAP_ITERS,
    SEED,
    evaluate_predictions,
    paired_video_bootstrap,
)
from scripts.fetch_meva_kf1_subset import LABELS

DEFAULT_OUT = Path("output/pt_n1")
REVERSED_PAIRS = (
    ("person_sits_down", "person_stands_up"),
    ("person_enters_scene_through_structure", "person_exits_scene_through_structure"),
    ("person_enters_vehicle", "person_exits_vehicle"),
    ("person_opens_vehicle_door", "person_closes_vehicle_door"),
    ("person_opens_facility_door", "person_closes_facility_door"),
    ("person_picks_up_object", "person_puts_down_object"),
)


def load_r1_sequences(features_dir: Path) -> dict[str, Any]:
    """Load temporal `[N, T, 1024]` CLIP and `[N, T, 8]` trajectory tensors for train + validation."""
    buckets: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    for p in sorted(features_dir.glob("*.npz")):
        if ".tmp" in p.name:
            continue
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"]))
            sp = meta["split"]
            if sp not in buckets:
                continue  # never touch test_new_camera in N1 dev ablations
            det_cls = d["det_cls"].astype(np.float32)
            gt_cls = d["gt_cls"].astype(np.float32)
            det_traj = d["det_traj"].astype(np.float32)
            gt_traj = d["gt_traj"].astype(np.float32)
            matched = d["event_matched"].astype(bool)
            for i, ev in enumerate(meta["events"]):
                buckets[sp].append({
                    "video_id": meta["video_id"],
                    "camera": meta["camera"],
                    "label": ev["label"],
                    "event_matched": bool(matched[i]),
                    "det_cls": det_cls[i],
                    "gt_cls": gt_cls[i],
                    "det_traj": det_traj[i],
                    "gt_traj": gt_traj[i],
                })
    tr_cams = {r["camera"] for r in buckets["train"]}
    va_cams = {r["camera"] for r in buckets["validation"]}
    if tr_cams & va_cams:
        raise ValueError(f"train and validation share cameras: {sorted(tr_cams & va_cams)}")

    classes = sorted(LABELS)
    c2i = {c: i for i, c in enumerate(classes)}

    def _pack(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "det_cls": np.stack([r["det_cls"] for r in rows], axis=0),
            "gt_cls": np.stack([r["gt_cls"] for r in rows], axis=0),
            "det_traj": np.stack([r["det_traj"] for r in rows], axis=0),
            "gt_traj": np.stack([r["gt_traj"] for r in rows], axis=0),
            "y": np.array([c2i[r["label"]] for r in rows], dtype=np.int64),
            "matched": np.array([r["event_matched"] for r in rows], dtype=bool),
            "cameras": [r["camera"] for r in rows],
            "video_ids": [r["video_id"] for r in rows],
        }

    return {
        "classes": classes,
        "train": _pack(buckets["train"]),
        "validation": _pack(buckets["validation"]),
        "train_cameras": sorted(tr_cams),
        "val_cameras": sorted(va_cams),
    }


def _standardize_clip_seq(tr: np.ndarray, va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel standardization fit strictly on `tr` `[N, T, D]`."""
    mean = tr.mean(axis=(0, 1), keepdims=True)
    std = tr.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (tr - mean) / std, (va - mean) / std


def verify_model_causality(model: R1PersonActionHead, t_len: int = 8) -> float:
    """Verify FP32 strict causality: mutating steps `t+1..T-1` must alter step `t` by < 1e-5."""
    was_training = model.training
    model_cpu = model.eval()
    device = next(model_cpu.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(0)
    c1 = torch.randn(2, t_len, model.cfg.clip_dim, generator=g).to(device)
    t1 = torch.rand(2, t_len, 8, generator=g).to(device) * 0.4 + 0.1
    t1[..., 2:4] = t1[..., 2:4].clamp(min=0.05)
    c2, t2 = c1.clone(), t1.clone()
    cut = t_len // 2
    c2[:, cut:] = torch.randn(2, t_len - cut, model.cfg.clip_dim, generator=g).to(device) * 5.0
    t2[:, cut:] = torch.rand(2, t_len - cut, 8, generator=g).to(device) * 0.8 + 0.05
    with torch.no_grad():
        o1 = model_cpu.forward_sequence(c1, t1)["logits"]
        o2 = model_cpu.forward_sequence(c2, t2)["logits"]
        diff = float((o1[:, :cut] - o2[:, :cut]).abs().max().item())
    model.train(was_training)
    if diff >= 1e-5:
        raise RuntimeError(f"R1 causality violation: max_diff={diff:.3e} >= 1e-5")
    return diff


def _class_weights(y: np.ndarray, n_classes: int, power: float) -> torch.Tensor | None:
    if power <= 0.0:
        return None
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    w = np.where(counts > 0, (counts.max() / np.maximum(counts, 1.0)) ** power, 0.0)
    w = w / np.maximum(w[counts > 0].mean(), 1e-8)
    return torch.tensor(w, dtype=torch.float32)


def train_one_fold(
    cfg: R1Config,
    x_tr_c: np.ndarray,
    x_tr_t: np.ndarray,
    y_tr: np.ndarray,
    cam_tr: np.ndarray,
    x_iv_c: np.ndarray,
    x_iv_t: np.ndarray,
    y_iv: np.ndarray,
    x_va_c: np.ndarray,
    x_va_t: np.ndarray,
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    class_weight_power: float,
    grl_weight: float,
    seed: int,
) -> dict[str, Any]:
    """Train one camera-CV fold, select best epoch ONLY on internal held-out train cameras, predict validation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    c_tr_s, c_iv_s = _standardize_clip_seq(x_tr_c, x_iv_c)
    _, c_va_s = _standardize_clip_seq(x_tr_c, x_va_c)

    model = R1PersonActionHead(cfg).to(device)
    init_w = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    cw = _class_weights(y_tr, cfg.num_classes, class_weight_power)
    ce = nn.CrossEntropyLoss(weight=cw.to(device) if cw is not None else None, label_smoothing=0.1)
    cam_ce = nn.CrossEntropyLoss()

    tc_tr = torch.from_numpy(c_tr_s).to(device)
    tt_tr = torch.from_numpy(x_tr_t).to(device)
    ty_tr = torch.from_numpy(y_tr).to(device)
    tcam_tr = torch.from_numpy(cam_tr).to(device)

    tc_iv = torch.from_numpy(c_iv_s).to(device)
    tt_iv = torch.from_numpy(x_iv_t).to(device)
    tc_va = torch.from_numpy(c_va_s).to(device)
    tt_va = torch.from_numpy(x_va_t).to(device)

    best_score = -1.0
    best_ep = 1
    best_state: dict[str, torch.Tensor] | None = None
    n_tr = len(y_tr)
    gen = torch.Generator(device=device).manual_seed(seed)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        grl_lam = grl_weight * min(1.0, ep / max(1.0, epochs * 0.5)) if cfg.num_cameras_adv > 0 else 0.0
        for s in range(0, n_tr, batch_size):
            idx = perm[s:s + batch_size]
            cb = tc_tr[idx]
            tb = tt_tr[idx]
            yb = ty_tr[idx]
            # Mild feature noise + causal frame-dropout regularization to resist camera memorization.
            if cfg.use_appearance:
                cb = cb + 0.05 * torch.randn_like(cb)
                if cb.shape[1] > 2:
                    keep_f = (torch.rand((cb.shape[0], cb.shape[1], 1), device=device) > 0.15).to(cb.dtype)
                    keep_f[:, -1:] = 1.0
                    cb = cb * keep_f
            out = model(cb if cfg.use_appearance else None, tb if cfg.use_trajectory else None, grl_lambda=grl_lam)
            loss_main = ce(out["logits"].float(), yb)
            # Auxiliary supervision on the second half of the causal sequence stabilizes temporal gradients.
            if cfg.use_temporal and out["seq_logits"].shape[1] >= 4:
                half = out["seq_logits"].shape[1] // 2
                aux_logits = out["seq_logits"][:, half:-1].float()
                aux_y = yb.unsqueeze(1).expand(-1, aux_logits.shape[1]).reshape(-1)
                loss_aux = ce(aux_logits.reshape(-1, cfg.num_classes), aux_y)
                loss = loss_main + 0.3 * loss_aux
            else:
                loss = loss_main
            if "cam_logits" in out and grl_lam > 0.0:
                loss = loss + 0.15 * cam_ce(out["cam_logits"].float(), tcam_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            iv_logits = model(
                tc_iv if cfg.use_appearance else None, tt_iv if cfg.use_trajectory else None
            )["logits"].float()
            iv_probs = F.softmax(iv_logits, dim=-1).cpu().numpy()
        iv_m = evaluate_predictions(y_iv, iv_probs, cfg.num_classes)
        score = 0.5 * iv_m["top1_acc"] + 0.5 * iv_m["macro_f1"]
        if score > best_score:
            best_score = score
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    delta = sum(
        float((v.detach().float() - init_w[k].float()).norm().item())
        for k, v in model.state_dict().items()
        if k in init_w
    )
    causality_diff = verify_model_causality(model)
    with torch.no_grad():
        va_logits = model(
            tc_va if cfg.use_appearance else None, tt_va if cfg.use_trajectory else None
        )["logits"].float()
        va_probs = F.softmax(va_logits, dim=-1).cpu().numpy()
    return {
        "best_epoch": best_ep,
        "internal_cv_score": round(best_score, 4),
        "weight_delta": round(delta, 4),
        "causality_diff": causality_diff,
        "val_probs": va_probs,
        "state_dict": best_state,
        "clip_mean": x_tr_c.mean(axis=(0, 1), keepdims=True).astype(np.float32),
        "clip_std": np.where(
            x_tr_c.std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, x_tr_c.std(axis=(0, 1), keepdims=True)
        ).astype(np.float32),
    }


def reversed_pair_diagnostics(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> dict[str, Any]:
    """Measure accuracy and reversal-confusion rate specifically on opposite-direction action pairs."""
    c2i = {c: i for i, c in enumerate(classes)}
    total_n, total_correct, total_reversed = 0, 0, 0
    per_pair: dict[str, dict[str, Any]] = {}
    for a, b in REVERSED_PAIRS:
        ia, ib = c2i[a], c2i[b]
        mask_a = y_true == ia
        mask_b = y_true == ib
        n_ab = int(mask_a.sum() + mask_b.sum())
        if n_ab == 0:
            continue
        corr = int((y_pred[mask_a] == ia).sum() + (y_pred[mask_b] == ib).sum())
        rev = int((y_pred[mask_a] == ib).sum() + (y_pred[mask_b] == ia).sum())
        total_n += n_ab
        total_correct += corr
        total_reversed += rev
        per_pair[f"{a} <-> {b}"] = {
            "n": n_ab,
            "acc": round(corr / n_ab, 4),
            "reversed_err_rate": round(rev / n_ab, 4),
        }
    return {
        "n_events": total_n,
        "overall_acc": round(total_correct / max(1, total_n), 4),
        "reversed_err_rate": round(total_reversed / max(1, total_n), 4),
        "pairs": per_pair,
    }


def run_variant(
    name: str,
    cfg: R1Config,
    data: dict[str, Any],
    view: str,
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    class_weight_power: float,
    grl_weight: float,
    n_folds: int,
    out_dir: Path,
) -> tuple[dict[str, Any], np.ndarray]:
    tr, va = data["train"], data["validation"]
    tr_cams = tr["cameras"]
    uniq_cams = sorted(set(tr_cams))
    cam_to_idx = {c: i for i, c in enumerate(uniq_cams)}
    cam_ids = np.array([cam_to_idx[c] for c in tr_cams], dtype=np.int64)
    cam_fold = {c: i % n_folds for i, c in enumerate(uniq_cams)}
    folds = np.array([cam_fold[c] for c in tr_cams], dtype=np.int64)

    x_tr_c = tr[f"{view}_cls"]
    x_tr_t = tr[f"{view}_traj"]
    x_va_c = va[f"{view}_cls"]
    x_va_t = va[f"{view}_traj"]
    y_tr, y_va = tr["y"], va["y"]

    fold_probs: list[np.ndarray] = []
    fold_meta: list[dict[str, Any]] = []
    saved_folds: list[dict[str, Any]] = []
    t0 = time.monotonic()
    for f in range(n_folds):
        iv_m = folds == f
        tr_m = ~iv_m
        res = train_one_fold(
            cfg,
            x_tr_c[tr_m], x_tr_t[tr_m], y_tr[tr_m], cam_ids[tr_m],
            x_tr_c[iv_m], x_tr_t[iv_m], y_tr[iv_m],
            x_va_c, x_va_t,
            device=device, epochs=epochs, batch_size=batch_size, lr=lr,
            weight_decay=weight_decay, class_weight_power=class_weight_power,
            grl_weight=grl_weight, seed=SEED + f,
        )
        fold_probs.append(res["val_probs"])
        fold_meta.append({
            "fold": f,
            "best_epoch": res["best_epoch"],
            "internal_cv_score": res["internal_cv_score"],
            "weight_delta": res["weight_delta"],
            "causality_diff": res["causality_diff"],
        })
        saved_folds.append({
            "state_dict": res["state_dict"],
            "clip_mean": res["clip_mean"],
            "clip_std": res["clip_std"],
            "best_epoch": res["best_epoch"],
        })

    ens_probs = np.mean(fold_probs, axis=0)
    metrics = evaluate_predictions(y_va, ens_probs, cfg.num_classes)
    if view == "det" and bool(va["matched"].any()):
        metrics["matched_only_top1_acc"] = evaluate_predictions(
            y_va[va["matched"]], ens_probs[va["matched"]], cfg.num_classes
        )["top1_acc"]
    rev = reversed_pair_diagnostics(y_va, ens_probs.argmax(axis=1), data["classes"])

    n_params = sum(p.numel() for p in R1PersonActionHead(cfg).parameters())
    ckpt_path = out_dir / f"{name}.pt"
    torch.save({"name": name, "view": view, "config": cfg.to_dict(), "classes": data["classes"], "folds": saved_folds}, ckpt_path)

    summary = {
        **metrics,
        "params_m": round(n_params / 1e6, 3),
        "view": view,
        "class_weight_power": class_weight_power,
        "grl_weight": grl_weight,
        "mean_weight_delta": round(float(np.mean([m["weight_delta"] for m in fold_meta])), 2),
        "max_causality_diff": max(float(m["causality_diff"]) for m in fold_meta),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "folds": fold_meta,
        "reversed_pairs": rev,
    }
    return summary, ens_probs


def format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Stage 2 — N1: Causal R1 Person Action Head Ablations on MEVA Unseen Cameras (Dev Only)",
        "",
        f"- Train: `{report['n_train']}` events (`{len(report['train_cameras'])}` cameras, 4-fold camera-grouped CV ensemble; **zero peeks at validation during training/selection**)",
        f"- Validation (unseen cameras): `{report['n_val']}` events (`{len(report['val_cameras'])}` cameras: `{', '.join(report['val_cameras'])}`)",
        "- `test_new_camera` untouched (`0` test evaluations).",
        "",
        "## 1. Ablation Table (22 MEVA person actions, unseen cameras)",
        "",
        "| Variant | View | Top-1 Acc | Macro-F1 | Top-3 Acc | Rev-Pair Acc | Rev-Err % | Params | Max Causality Diff |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    if "n0_reference" in report:
        for ref_name, ref in report["n0_reference"].items():
            lines.append(
                f"| `{ref_name}` *(N0 ref)* | — | {100 * ref['top1_acc']:.2f}% | {100 * ref['macro_f1']:.2f}% | "
                f"{100 * ref['top3_acc']:.2f}% | — | — | — | — |"
            )
    for name, res in report["variants"].items():
        rv = res["reversed_pairs"]
        lines.append(
            f"| `{name}` | {res['view']} | {100 * res['top1_acc']:.2f}% | {100 * res['macro_f1']:.2f}% | "
            f"{100 * res['top3_acc']:.2f}% | {100 * rv['overall_acc']:.2f}% | {100 * rv['reversed_err_rate']:.2f}% | "
            f"{res['params_m']:.2f}M | {res['max_causality_diff']:.1e} |"
        )
    lines.extend(["", "## 2. Paired Bootstrap Comparisons (by video, 1000 resamples)", ""])
    for label, cmp in report["comparisons"].items():
        lines.append(
            f"- **{label}**: ΔAcc = `{100 * cmp['acc_diff']:+.2f} pp` "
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
    ap.add_argument("--n0-report", type=Path, default=Path("output/pt_n0/N0_REPORT.json"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--n-folds", type=int, default=4)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = load_r1_sequences(args.features_dir)
    n_cls = len(data["classes"])
    n_cams = len(data["train_cameras"])

    specs: list[tuple[str, R1Config, str, float, float]] = [
        ("r1_traj_only_det", R1Config(num_classes=n_cls, use_appearance=False, use_trajectory=True, use_temporal=True), "det", 0.0, 0.0),
        ("r1_app_static_det", R1Config(num_classes=n_cls, use_appearance=True, use_trajectory=False, use_temporal=False, use_clip_diff=False), "det", 0.0, 0.0),
        ("r1_app_temporal_det", R1Config(num_classes=n_cls, use_appearance=True, use_trajectory=False, use_temporal=True, use_clip_diff=True), "det", 0.0, 0.0),
        ("r1_fusion_det", R1Config(num_classes=n_cls, use_appearance=True, use_trajectory=True, use_temporal=True, use_clip_diff=True), "det", 0.0, 0.0),
        ("r1_fusion_det_cb", R1Config(num_classes=n_cls, use_appearance=True, use_trajectory=True, use_temporal=True, use_clip_diff=True), "det", 0.35, 0.0),
        ("r1_fusion_det_grl", R1Config(num_classes=n_cls, use_appearance=True, use_trajectory=True, use_temporal=True, use_clip_diff=True, num_cameras_adv=n_cams), "det", 0.0, 0.4),
        ("r1_fusion_gt", R1Config(num_classes=n_cls, use_appearance=True, use_trajectory=True, use_temporal=True, use_clip_diff=True), "gt", 0.0, 0.0),
    ]

    variants: dict[str, dict[str, Any]] = {}
    preds: dict[str, np.ndarray] = {}
    for name, cfg, view, cw_pow, grl_w in specs:
        print(f"[N1] training {name} (view={view}, cw={cw_pow}, grl={grl_w})...", flush=True)
        res, probs = run_variant(
            name, cfg, data, view, device, args.epochs, args.batch_size, args.lr,
            args.weight_decay, cw_pow, grl_w, args.n_folds, args.out_dir,
        )
        variants[name] = res
        preds[name] = probs.argmax(axis=1)
        print(
            f"[N1] {name}: Top-1={100 * res['top1_acc']:.2f}%, Macro-F1={100 * res['macro_f1']:.2f}%, "
            f"Top-3={100 * res['top3_acc']:.2f}%, RevAcc={100 * res['reversed_pairs']['overall_acc']:.2f}%, "
            f"RevErr={100 * res['reversed_pairs']['reversed_err_rate']:.2f}% ({res['elapsed_sec']}s)",
            flush=True,
        )

    y_va = data["validation"]["y"]
    va_vids = data["validation"]["video_ids"]
    pairs = [
        ("r1_app_temporal_det vs r1_app_static_det", "r1_app_temporal_det", "r1_app_static_det"),
        ("r1_fusion_det vs r1_app_static_det", "r1_fusion_det", "r1_app_static_det"),
        ("r1_fusion_det vs r1_app_temporal_det", "r1_fusion_det", "r1_app_temporal_det"),
        ("r1_fusion_det vs r1_traj_only_det", "r1_fusion_det", "r1_traj_only_det"),
        ("r1_fusion_det_cb vs r1_fusion_det", "r1_fusion_det_cb", "r1_fusion_det"),
        ("r1_fusion_det_grl vs r1_fusion_det", "r1_fusion_det_grl", "r1_fusion_det"),
        ("r1_fusion_gt vs r1_fusion_det", "r1_fusion_gt", "r1_fusion_det"),
    ]
    comparisons = {
        label: paired_video_bootstrap(y_va, preds[a], preds[b], va_vids, n_cls, n_iters=BOOTSTRAP_ITERS)
        for label, a, b in pairs
    }

    report: dict[str, Any] = {
        "n_train": len(data["train"]["y"]),
        "n_val": len(y_va),
        "train_cameras": data["train_cameras"],
        "val_cameras": data["val_cameras"],
        "variants": variants,
        "comparisons": comparisons,
    }
    if args.n0_report.is_file():
        n0 = json.loads(args.n0_report.read_text(encoding="utf-8"))
        report["n0_reference"] = {
            k: n0["methods"][k]
            for k in ("majority_baseline", "zeroshot_det_crop", "probe_full_frame", "probe_det_crop", "probe_gt_crop")
            if k in n0.get("methods", {})
        }

    (args.out_dir / "N1_DEV_REPORT.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (args.out_dir / "N1_DEV_REPORT.md").write_text(format_markdown(report), encoding="utf-8")
    print(format_markdown(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
