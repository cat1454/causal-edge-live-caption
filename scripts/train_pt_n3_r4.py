"""Stage 2 N3 — Train and benchmark strictly causal R4 (state smoothing, anti-flicker & event boundaries).

Zero-leakage & anti-shortcut protocol:
  - Uses ONLY `train` (14 cameras) and `validation` (5 unseen cameras); `test_new_camera` is untouched.
  - Per-step R1/R2/R3 observations for every `train` event are computed STRICTLY OUT-OF-FOLD (using
    only the camera-CV fold that held out that camera), preventing confidence shift between train & val.
  - Chronological multi-event video timelines preserve each MEVA event's REAL variable duration (`hi - lo`,
    mapped to `4..12` causal ticks via non-decreasing prefix resampling) so R4 cannot exploit fixed periodicity.
  - Trains 4-fold camera-grouped R4 ensemble strictly inside `train`; selects boundary threshold `tau_b`
    and `unknown` threshold `tau_u` strictly on internal OOF.
  - Benchmarks R4 against `{raw_r1_argmax, causal_median_w3, causal_median_w5, causal_ema_hysteresis}`
    on Boundary F1 (±1 & ±2 ticks), Step Top-1/Macro-F1, Intra-Event Flicker, Segment Ratio, and
    1,000-resample paired video bootstrap CI95.

  python -m scripts.train_pt_n3_r4 --features-dir D:/datasets/meva_n0_clip_dfine --out-dir output/pt_n3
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

from online_lvc_pt.r1_model import (
    R1Config,
    R1PersonActionHead,
    apply_temperature,
    causal_forward_fill_det,
)
from online_lvc_pt.r2_interaction import R2Config, R2ObjectInteractionHead
from online_lvc_pt.r3_attributes import R3CarryAttributeHead, R3CarryConfig
from online_lvc_pt.r4_state_model import (
    R1_NUM_CLASSES,
    R4Config,
    R4StateBoundaryModel,
    build_r4_step_features,
    causal_ema_hysteresis_decode,
    causal_median_filter_decode,
    decode_r4_online,
    evaluate_timeline_predictions,
)
from scripts.eval_pt_n0_meva_probe import BOOTSTRAP_ITERS, SEED
from scripts.fetch_meva_kf1_subset import LABELS

DEFAULT_OUT = Path("output/pt_n3")


def verify_r4_strict_causality(model: R4StateBoundaryModel, seq_len: int = 32) -> float:
    """Verify FP32 strict causality for BOTH `state_logits` and `boundary_logits` (`< 1e-5`)."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(0)
    x1 = torch.rand(2, seq_len, model.cfg.obs_dim, generator=g).to(device)
    x1[..., : model.cfg.num_actions] = F.softmax(x1[..., : model.cfg.num_actions] * 3.0, dim=-1)
    x2 = x1.clone()
    cut = seq_len // 2
    x2[:, cut:] = torch.rand(2, seq_len - cut, model.cfg.obs_dim, generator=g).to(device) * 4.0
    x2[:, cut:, : model.cfg.num_actions] = F.softmax(x2[:, cut:, : model.cfg.num_actions], dim=-1)
    with torch.no_grad():
        o1 = model(x1)
        o2 = model(x2)
        d_st = float((o1["state_logits"][:, :cut] - o2["state_logits"][:, :cut]).abs().max().item())
        d_bn = float((o1["boundary_logits"][:, :cut] - o2["boundary_logits"][:, :cut]).abs().max().item())
    model.train(was_training)
    diff = max(d_st, d_bn)
    if diff >= 1e-5:
        raise RuntimeError(f"R4 causality violation: max_diff={diff:.3e} >= 1e-5")
    return diff


def duration_frames_to_ticks(lo: int, hi: int, fps: float = 30.0) -> int:
    """Map real MEVA event duration `(hi - lo)/fps` to `4..12` causal ticks (eliminates fixed-period shortcuts)."""
    dur_sec = max(0.5, (hi - lo) / fps)
    return int(np.clip(round(dur_sec * 1.5) + 2, 4, 12))


def causal_resample_event(arr: np.ndarray, n_ticks: int) -> np.ndarray:
    """Monotone non-decreasing causal resampling from `[8, ...]` to `[n_ticks, ...]` (no future interpolation)."""
    src_len = arr.shape[0]
    idx = np.floor(np.arange(n_ticks) * (src_len / float(n_ticks))).astype(np.int64)
    idx = np.clip(idx, 0, src_len - 1)
    return arr[idx]


def load_events_with_timestamps(features_dir: Path, splits: tuple[str, ...] = ("train", "validation")) -> dict[str, Any]:
    """Load strictly causal `det` sequences WITH event timestamps `(lo, hi)` for chronological timeline stitching."""
    classes = sorted(LABELS)
    c2i = {c: i for i, c in enumerate(classes)}
    buckets: dict[str, list[dict[str, Any]]] = {sp: [] for sp in splits}
    for p in sorted(features_dir.glob("*.npz")):
        if ".tmp" in p.name:
            continue
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"]))
            sp = meta["split"]
            if sp not in buckets:
                continue
            full_cls = d["full_cls"].astype(np.float32)
            det_cls_raw = d["det_cls"].astype(np.float32)
            det_traj_raw = d["det_traj"].astype(np.float32)
            matched_fr = d["det_matched_frames"].astype(bool)
            det_cls, det_traj = causal_forward_fill_det(det_cls_raw, full_cls, det_traj_raw, matched_fr)
            for i, ev in enumerate(meta["events"]):
                buckets[sp].append({
                    "video_id": meta["video_id"],
                    "camera": meta["camera"],
                    "lo": int(ev["lo"]),
                    "hi": int(ev["hi"]),
                    "y": c2i[ev["label"]],
                    "det_cls": det_cls[i],
                    "det_traj": det_traj[i],
                    "det_valid": matched_fr[i].astype(np.float32),
                })
    return {
        "classes": classes,
        **{sp: buckets[sp] for sp in splits},
        **{f"{sp}_cameras": sorted({r["camera"] for r in buckets[sp]}) for sp in splits},
    }


@torch.no_grad()
def _extract_per_step_seq_logits(
    ckpt_path: Path,
    model_cls: type[nn.Module],
    cfg_cls: type[Any],
    rows: list[dict[str, Any]],
    is_train_oof: bool,
    device: str,
    n_folds: int = 4,
    is_r3: bool = False,
) -> np.ndarray:
    """Compute strictly causal per-step `[N, 8, C]` logits/probs (strictly OOF for `train`, ensemble for `val`)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = cfg_cls(**ckpt["config"])
    x_c = np.stack([r["det_cls"] for r in rows], axis=0)
    x_t = np.stack([r["det_traj"] for r in rows], axis=0)
    x_v = np.stack([r["det_valid"] for r in rows], axis=0)
    n_ev, t_len = x_c.shape[0], x_c.shape[1]
    n_out = cfg.num_attrs if is_r3 else cfg.num_classes

    if is_train_oof:
        uniq = sorted({r["camera"] for r in rows})
        c2f = {c: i % n_folds for i, c in enumerate(uniq)}
        folds = np.array([c2f[r["camera"]] for r in rows], dtype=np.int64)
        out = np.zeros((n_ev, t_len, n_out), dtype=np.float32)
        for f, fold in enumerate(ckpt["folds"]):
            iv_m = folds == f
            if not bool(iv_m.any()):
                continue
            model = model_cls(cfg).to(device)
            model.load_state_dict({k: v.to(device) for k, v in fold["state_dict"].items()})
            model.eval()
            xc_s = (x_c[iv_m] - np.asarray(fold["clip_mean"], dtype=np.float32)) / np.asarray(fold["clip_std"], dtype=np.float32)
            idx_list = np.where(iv_m)[0]
            for s in range(0, len(idx_list), 256):
                sl = slice(s, s + 256)
                cb = torch.from_numpy(xc_s[sl]).to(device)
                if is_r3:
                    lg = torch.sigmoid(model.forward_sequence(cb)["logits"].float()).cpu().numpy()
                else:
                    tb = torch.from_numpy(x_t[idx_list[sl]]).to(device) if cfg.use_trajectory else None
                    vb = torch.from_numpy(x_v[idx_list[sl]]).to(device)
                    lg = model.forward_sequence(cb if cfg.use_appearance else None, tb, valid_mask=vb)["logits"].float().cpu().numpy()
                out[idx_list[sl]] = lg
        return out

    fold_outs: list[np.ndarray] = []
    for fold in ckpt["folds"]:
        model = model_cls(cfg).to(device)
        model.load_state_dict({k: v.to(device) for k, v in fold["state_dict"].items()})
        model.eval()
        xc_s = (x_c - np.asarray(fold["clip_mean"], dtype=np.float32)) / np.asarray(fold["clip_std"], dtype=np.float32)
        buf = []
        for s in range(0, n_ev, 256):
            sl = slice(s, s + 256)
            cb = torch.from_numpy(xc_s[sl]).to(device)
            if is_r3:
                buf.append(torch.sigmoid(model.forward_sequence(cb)["logits"].float()).cpu().numpy())
            else:
                tb = torch.from_numpy(x_t[sl]).to(device) if cfg.use_trajectory else None
                vb = torch.from_numpy(x_v[sl]).to(device)
                buf.append(model.forward_sequence(cb if cfg.use_appearance else None, tb, valid_mask=vb)["logits"].float().cpu().numpy())
        fold_outs.append(np.concatenate(buf, axis=0))
    return np.mean(fold_outs, axis=0)


def build_chronological_timelines(
    rows: list[dict[str, Any]],
    r1_seq_probs: np.ndarray,
    r2_seq_probs: np.ndarray,
    r3_seq_probs: np.ndarray,
    max_events_per_tl: int = 12,
    min_events_per_tl: int = 2,
) -> list[dict[str, Any]]:
    """Stitch chronological variable-duration event timelines per video (using real MEVA `(lo, hi)` durations)."""
    by_vid: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_vid[r["video_id"]].append(idx)

    timelines: list[dict[str, Any]] = []
    for vid in sorted(by_vid):
        idxs = sorted(by_vid[vid], key=lambda i: (rows[i]["lo"], rows[i]["hi"]))
        if len(idxs) < min_events_per_tl:
            continue
        # Chunk long videos into realistic multi-event episodes (each <= max_events_per_tl events)
        for start in range(0, len(idxs), max_events_per_tl):
            chunk = idxs[start : start + max_events_per_tl]
            if len(chunk) < min_events_per_tl:
                continue
            p1_l, p2_l, p3_l, vm_l, y_l, b_l, ev_slot_l = [], [], [], [], [], [], []
            for slot, ei in enumerate(chunk):
                r = rows[ei]
                n_t = duration_frames_to_ticks(r["lo"], r["hi"])
                p1_l.append(causal_resample_event(r1_seq_probs[ei], n_t))
                p2_l.append(causal_resample_event(r2_seq_probs[ei], n_t))
                p3_l.append(causal_resample_event(r3_seq_probs[ei], n_t))
                vm_l.append(causal_resample_event(r["det_valid"], n_t))
                y_l.append(np.full((n_t,), r["y"], dtype=np.int64))
                b = np.zeros((n_t,), dtype=np.float32)
                if slot > 0:
                    b[0] = 1.0  # true event-start boundary at tick 0 of every new event!
                b_l.append(b)
                ev_slot_l.append(np.full((n_t,), slot, dtype=np.int64))

            p1 = np.concatenate(p1_l, axis=0)
            p2 = np.concatenate(p2_l, axis=0)
            p3 = np.concatenate(p3_l, axis=0)
            vm = np.concatenate(vm_l, axis=0)
            timelines.append({
                "video_id": vid,
                "camera": rows[chunk[0]]["camera"],
                "obs": build_r4_step_features(p1, p2, p3, vm),
                "r1_probs": p1,
                "y_step": np.concatenate(y_l, axis=0),
                "b_step": np.concatenate(b_l, axis=0),
                "event_slot": np.concatenate(ev_slot_l, axis=0),
            })
    return timelines


def _pad_batch(tls: list[dict[str, Any]], device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    max_l = max(len(t["y_step"]) for t in tls)
    bsz = len(tls)
    obs_d = tls[0]["obs"].shape[-1]
    obs = np.zeros((bsz, max_l, obs_d), dtype=np.float32)
    y = np.full((bsz, max_l), -100, dtype=np.int64)
    b = np.zeros((bsz, max_l), dtype=np.float32)
    mask = np.zeros((bsz, max_l), dtype=np.float32)
    for i, t in enumerate(tls):
        L = len(t["y_step"])
        obs[i, :L] = t["obs"]
        y[i, :L] = t["y_step"]
        b[i, :L] = t["b_step"]
        mask[i, :L] = 1.0
    return (
        torch.from_numpy(obs).to(device),
        torch.from_numpy(y).to(device),
        torch.from_numpy(b).to(device),
        torch.from_numpy(mask).to(device),
    )


def paired_video_bootstrap_r4(
    timelines: list[dict[str, Any]],
    pred_a: tuple[list[np.ndarray], list[np.ndarray]],
    pred_b: tuple[list[np.ndarray], list[np.ndarray]],
    n_iters: int = BOOTSTRAP_ITERS,
) -> dict[str, Any]:
    by_vid: dict[str, list[int]] = defaultdict(list)
    for i, t in enumerate(timelines):
        by_vid[t["video_id"]].append(i)
    groups = list(by_vid.values())
    rng = np.random.default_rng(SEED)
    bf1_d = np.empty(n_iters, dtype=np.float64)
    acc_d = np.empty(n_iters, dtype=np.float64)
    flk_d = np.empty(n_iters, dtype=np.float64)
    for k in range(n_iters):
        idxs = [i for g in rng.integers(0, len(groups), size=len(groups)) for i in groups[g]]
        sub_tl = [timelines[i] for i in idxs]
        ma = evaluate_timeline_predictions(sub_tl, [pred_a[0][i] for i in idxs], [pred_a[1][i] for i in idxs])
        mb = evaluate_timeline_predictions(sub_tl, [pred_b[0][i] for i in idxs], [pred_b[1][i] for i in idxs])
        bf1_d[k] = ma["boundary_tol1"]["f1"] - mb["boundary_tol1"]["f1"]
        acc_d[k] = ma["step_top1_acc"] - mb["step_top1_acc"]
        flk_d[k] = ma["intra_event_flicker"] - mb["intra_event_flicker"]
    oa = evaluate_timeline_predictions(timelines, pred_a[0], pred_a[1])
    ob = evaluate_timeline_predictions(timelines, pred_b[0], pred_b[1])
    return {
        "boundary_f1_tol1_diff": round(oa["boundary_tol1"]["f1"] - ob["boundary_tol1"]["f1"], 4),
        "boundary_f1_tol1_ci95": [round(float(np.percentile(bf1_d, 2.5)), 4), round(float(np.percentile(bf1_d, 97.5)), 4)],
        "step_acc_diff": round(oa["step_top1_acc"] - ob["step_top1_acc"], 4),
        "step_acc_ci95": [round(float(np.percentile(acc_d, 2.5)), 4), round(float(np.percentile(acc_d, 97.5)), 4)],
        "flicker_diff": round(oa["intra_event_flicker"] - ob["intra_event_flicker"], 4),
        "flicker_ci95": [round(float(np.percentile(flk_d, 2.5)), 4), round(float(np.percentile(flk_d, 97.5)), 4)],
    }


def format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Stage 2 — N3: Strictly Causal R4 State, Anti-Flicker & Event-Boundary Model on MEVA Unseen Cameras (Dev)",
        "",
        f"- Train timelines: `{report['n_train_timelines']}` (`{report['n_train_ticks']}` ticks across `{len(report['train_cameras'])}` cameras; strictly OOF R1/R2/R3 inputs).",
        f"- Validation timelines (unseen cameras): `{report['n_val_timelines']}` (`{report['n_val_ticks']}` ticks across `{len(report['val_cameras'])}` cameras: `{', '.join(report['val_cameras'])}`).",
        f"- Variable event duration stats (anti-periodicity check): mean `{report['dur_ticks_mean']:.2f}` ticks, std `{report['dur_ticks_std']:.2f}` ticks (range `4..12`).",
        f"- R4 causality verified: `max_causality_diff = {report['r4_max_causality_diff']:.1e}`, `‖ΔW‖₂ = {report['r4_mean_weight_delta']:.1f} > 0`.",
        "- **Protocol disclosure:** Continuous timelines stitch variable-duration chronological MEVA event rollouts from frozen R1/R2/R3 (`raw_r1_argmax`, `causal_median_w3/w5`, `causal_ema_hysteresis`, and `r4_causal_trained` all see the exact same input streams). True unsegmented sliding-window live boundary latency is additionally audited in Stage 3.",
        "",
        "## 1. Continuous-Timeline Benchmark (5 Unseen MEVA Cameras)",
        "",
        "| Method | Boundary F1 (±1) | Boundary F1 (±2) | Step Top-1 | Step Macro-F1 | Flicker ↓ | Seg Ratio (1.0 ideal) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in report["methods"].items():
        lines.append(
            f"| `{name}` | **{100 * m['boundary_tol1']['f1']:.2f}%** (P {100 * m['boundary_tol1']['precision']:.1f} / R {100 * m['boundary_tol1']['recall']:.1f}) | "
            f"**{100 * m['boundary_tol2']['f1']:.2f}%** | **{100 * m['step_top1_acc']:.2f}%** | "
            f"**{100 * m['step_macro_f1']:.2f}%** | **{100 * m['intra_event_flicker']:.2f}%** | {m['seg_count_ratio']:.2f}x |"
        )
    lines.extend(["", "## 2. Paired Video Bootstrap CI95 (1000 resamples)", ""])
    for lbl, c in report["comparisons"].items():
        lines.append(
            f"- **{lbl}**: ΔBound-F1(±1) = `{100 * c['boundary_f1_tol1_diff']:+.2f} pp` CI95 `[{100 * c['boundary_f1_tol1_ci95'][0]:+.2f}, {100 * c['boundary_f1_tol1_ci95'][1]:+.2f}]` | "
            f"ΔStep-Acc = `{100 * c['step_acc_diff']:+.2f} pp` CI95 `[{100 * c['step_acc_ci95'][0]:+.2f}, {100 * c['step_acc_ci95'][1]:+.2f}]` | "
            f"ΔFlicker = `{100 * c['flicker_diff']:+.2f} pp` CI95 `[{100 * c['flicker_ci95'][0]:+.2f}, {100 * c['flicker_ci95'][1]:+.2f}]`"
        )
    ab = report["methods"]["r4_causal_trained"].get("unknown_abstention")
    if ab:
        lines.extend([
            "",
            "## 3. R4 `unknown` Abstention on Unseen Timelines (RULES §3, OOF Threshold)",
            "",
            f"- Threshold `tau = {ab['threshold']:.3f}`: Coverage = `{100 * ab['coverage']:.1f}%` (`unknown` `{100 * ab['unknown_rate']:.1f}%`) | Selective Step Top-1 = **`{100 * ab['selective_step_acc']:.2f}%`**",
        ])
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features-dir", type=Path, required=True)
    ap.add_argument("--part-a-dir", type=Path, default=Path("output/pt_n1_part_a"))
    ap.add_argument("--n2-dir", type=Path, default=Path("output/pt_n2"))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--n-folds", type=int, default=4)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = load_events_with_timestamps(args.features_dir, splits=("train", "validation"))
    part_a_rep = json.loads((args.part_a_dir / "N1_PART_A_REPORT.json").read_text(encoding="utf-8"))
    b_info = part_a_rep["variants"]["r1a_dual_oof_blend_det"]
    w_blend = float(b_info["blend_weight_oof"])
    t_app, t_tr, t_bl = float(b_info["app_temp_oof"]), float(b_info["traj_temp_oof"]), float(b_info["temperature_oof"])

    r2_ckpt = args.n2_dir / "r2_late_gated_det.pt"
    r2_temp = float(torch.load(r2_ckpt, map_location="cpu", weights_only=False).get("temperature_oof", 1.0))

    print("[N3-R4] extracting strictly OOF (train) and ensemble (val) per-step R1/R2/R3 sequences...", flush=True)
    seq_probs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sp, is_oof in (("train", True), ("validation", False)):
        rows = data[sp]
        app_lg = _extract_per_step_seq_logits(args.part_a_dir / "r1a_app_temporal_causal.pt", R1PersonActionHead, R1Config, rows, is_oof, device)
        tr_lg = _extract_per_step_seq_logits(args.part_a_dir / "r1a_traj_only_ema.pt", R1PersonActionHead, R1Config, rows, is_oof, device)
        # Causal running valid rate per tick t: mean(det_valid[:t+1])
        vm = np.stack([r["det_valid"] for r in rows], axis=0)
        vrate_t = np.cumsum(vm, axis=1) / np.arange(1, vm.shape[1] + 1, dtype=np.float32)[None, :]
        r1_lg = (app_lg / t_app) + w_blend * vrate_t[:, :, None] * (tr_lg / t_tr)
        r1_p = apply_temperature(r1_lg.reshape(-1, R1_NUM_CLASSES), t_bl).reshape(r1_lg.shape)

        r2_lg = _extract_per_step_seq_logits(r2_ckpt, R2ObjectInteractionHead, R2Config, rows, is_oof, device)
        r2_p = apply_temperature(r2_lg.reshape(-1, 6), r2_temp).reshape(r2_lg.shape)

        r3_p = _extract_per_step_seq_logits(args.n2_dir / "r3_causal_temporal_det.pt", R3CarryAttributeHead, R3CarryConfig, rows, is_oof, device, is_r3=True)
        seq_probs[sp] = (r1_p, r2_p, r3_p)

    tr_tls = build_chronological_timelines(data["train"], *seq_probs["train"])
    va_tls = build_chronological_timelines(data["validation"], *seq_probs["validation"])
    all_durs = [duration_frames_to_ticks(r["lo"], r["hi"]) for r in data["validation"]]
    print(f"[N3-R4] timelines: train={len(tr_tls)} val={len(va_tls)} (val ticks={sum(len(t['y_step']) for t in va_tls)}, dur mean={np.mean(all_durs):.2f} std={np.std(all_durs):.2f})", flush=True)

    # ── Non-learned causal baselines on validation timelines ──
    methods: dict[str, dict[str, Any]] = {}
    pred_store: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {}

    raw_lbls, raw_bnds = [], []
    for t in va_tls:
        p = t["r1_probs"].argmax(axis=1)
        b = np.zeros(len(p), dtype=bool)
        b[1:] = p[1:] != p[:-1]
        raw_lbls.append(p)
        raw_bnds.append(b)
    methods["raw_r1_argmax"] = evaluate_timeline_predictions(va_tls, raw_lbls, raw_bnds)
    pred_store["raw_r1_argmax"] = (raw_lbls, raw_bnds)

    for w in (3, 5):
        ml, mb = [], []
        for t in va_tls:
            p, b = causal_median_filter_decode(t["r1_probs"], window=w)
            ml.append(p)
            mb.append(b)
        key = f"causal_median_w{w}"
        methods[key] = evaluate_timeline_predictions(va_tls, ml, mb)
        pred_store[key] = (ml, mb)

    el, eb = [], []
    for t in va_tls:
        p, b, _ = causal_ema_hysteresis_decode(t["r1_probs"])
        el.append(p)
        eb.append(b)
    methods["causal_ema_hysteresis"] = evaluate_timeline_predictions(va_tls, el, eb)
    pred_store["causal_ema_hysteresis"] = (el, eb)

    # ── Train 4-fold camera-grouped R4 strictly inside train cameras ──
    uniq_cams = sorted({t["camera"] for t in tr_tls})
    c2f = {c: i % args.n_folds for i, c in enumerate(uniq_cams)}
    cfg = R4Config()
    oof_st_probs: list[np.ndarray | None] = [None] * len(tr_tls)
    oof_bn_probs: list[np.ndarray | None] = [None] * len(tr_tls)
    va_st_fold: list[list[np.ndarray]] = []
    va_bn_fold: list[list[np.ndarray]] = []
    saved_folds: list[dict[str, Any]] = []
    deltas: list[float] = []
    max_caus = 0.0
    t0 = time.monotonic()

    for f in range(args.n_folds):
        iv_idx = [i for i, t in enumerate(tr_tls) if c2f[t["camera"]] == f]
        tr_idx = [i for i, t in enumerate(tr_tls) if c2f[t["camera"]] != f]
        torch.manual_seed(SEED + f)
        np.random.seed(SEED + f)
        model = R4StateBoundaryModel(cfg).to(device)
        init_w = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
        ce = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.05)
        pos_w = torch.tensor([6.5], device=device)
        bce = nn.BCEWithLogitsLoss(pos_weight=pos_w, reduction="none")

        best_sc, best_ep, best_st = -1.0, 1, None
        rng = np.random.default_rng(SEED + f)
        for ep in range(1, args.epochs + 1):
            model.train()
            order = rng.permutation(tr_idx)
            for s in range(0, len(order), args.batch_size):
                batch_tls = [tr_tls[i] for i in order[s : s + args.batch_size]]
                obs, y, b, m = _pad_batch(batch_tls, device)
                out = model(obs)
                slg, blg = out["state_logits"], out["boundary_logits"]
                loss_ce = ce(slg.reshape(-1, cfg.num_actions), y.reshape(-1))
                # Boundary supervision excludes t=0 (trivial episode start)
                bm = m.clone()
                bm[:, 0] = 0.0
                loss_b = (bce(blg, b) * bm).sum() / bm.sum().clamp(min=1.0)
                # Explicit anti-flicker temporal consistency penalty ONLY on non-boundary within-event ticks!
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
            vs_l, vb_l = [], []
            for tl in va_tls:
                o = model(torch.from_numpy(tl["obs"][None]).to(device))
                vs_l.append(F.softmax(o["state_logits"][0], dim=-1).cpu().numpy())
                vb_l.append(torch.sigmoid(o["boundary_logits"][0]).cpu().numpy())
            va_st_fold.append(vs_l)
            va_bn_fold.append(vb_l)
        saved_folds.append({"state_dict": best_st, "best_epoch": best_ep})

    # Tune boundary threshold `tau_b` strictly on internal OOF timelines!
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

    # Select unknown abstention threshold strictly on OOF (target 65% selective step acc)
    oof_conf = np.concatenate([p.max(axis=1) for p in oof_st_probs if p is not None])
    oof_corr = np.concatenate([(p.argmax(axis=1) == tr_tls[i]["y_step"]).astype(np.float64) for i, p in enumerate(oof_st_probs) if p is not None])
    tau_u = 0.50
    for cand in np.linspace(0.25, 0.85, 61):
        keep = oof_conf >= cand
        if keep.mean() >= 0.25 and oof_corr[keep].mean() >= 0.65:
            tau_u = round(float(cand), 3)
            break

    # Evaluate R4 4-fold ensemble on unseen validation cameras (both raw-step and causal segment-reset pooled)
    r4_st_ens = [np.mean([va_st_fold[f][i] for f in range(args.n_folds)], axis=0) for i in range(len(va_tls))]
    r4_bn_ens = [np.mean([va_bn_fold[f][i] for f in range(args.n_folds)], axis=0) for i in range(len(va_tls))]
    r4_raw_l, r4_raw_b = [], []
    r4_lbls, r4_bnds = [], []
    for sp_p, bp_p in zip(r4_st_ens, r4_bn_ens, strict=True):
        pl0, pb0 = decode_r4_online(sp_p, bp_p, boundary_thresh=best_tb, min_dwell=4, segment_pool=False)
        pl, pb = decode_r4_online(sp_p, bp_p, boundary_thresh=best_tb, min_dwell=4, segment_pool=True)
        r4_raw_l.append(pl0)
        r4_raw_b.append(pb0)
        r4_lbls.append(pl)
        r4_bnds.append(pb)
    methods["r4_causal_no_pool"] = evaluate_timeline_predictions(va_tls, r4_raw_l, r4_raw_b)
    pred_store["r4_causal_no_pool"] = (r4_raw_l, r4_raw_b)
    methods["r4_causal_trained"] = evaluate_timeline_predictions(
        va_tls, r4_lbls, r4_bnds, pred_probs_list=r4_st_ens, unknown_thresh=tau_u,
    )
    pred_store["r4_causal_trained"] = (r4_lbls, r4_bnds)

    comparisons = {
        lbl: paired_video_bootstrap_r4(va_tls, pred_store[a], pred_store[b])
        for lbl, a, b in (
            ("r4_causal_trained vs raw_r1_argmax", "r4_causal_trained", "raw_r1_argmax"),
            ("r4_causal_trained vs causal_median_w3", "r4_causal_trained", "causal_median_w3"),
            ("r4_causal_trained vs causal_median_w5", "r4_causal_trained", "causal_median_w5"),
            ("r4_causal_trained vs causal_ema_hysteresis", "r4_causal_trained", "causal_ema_hysteresis"),
        )
    }

    torch.save({
        "name": "r4_causal_trained",
        "config": cfg.to_dict(),
        "boundary_thresh_oof": round(best_tb, 3),
        "unknown_thresh_oof": tau_u,
        "min_dwell": 4,
        "folds": saved_folds,
    }, args.out_dir / "r4_causal_trained.pt")

    report = {
        "n_train_timelines": len(tr_tls),
        "n_train_ticks": sum(len(t["y_step"]) for t in tr_tls),
        "n_val_timelines": len(va_tls),
        "n_val_ticks": sum(len(t["y_step"]) for t in va_tls),
        "train_cameras": data["train_cameras"],
        "val_cameras": data["validation_cameras"],
        "dur_ticks_mean": round(float(np.mean(all_durs)), 2),
        "dur_ticks_std": round(float(np.std(all_durs)), 2),
        "boundary_thresh_oof": round(best_tb, 3),
        "unknown_thresh_oof": tau_u,
        "r4_params_m": round(sum(p.numel() for p in R4StateBoundaryModel(cfg).parameters()) / 1e6, 3),
        "r4_mean_weight_delta": round(float(np.mean(deltas)), 2),
        "r4_max_causality_diff": max_caus,
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "methods": methods,
        "comparisons": comparisons,
    }
    (args.out_dir / "N3_R4_DEV_REPORT.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (args.out_dir / "N3_R4_DEV_REPORT.md").write_text(format_markdown(report), encoding="utf-8")
    print(format_markdown(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
