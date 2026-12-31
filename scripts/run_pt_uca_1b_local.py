"""Step 1B Local RTX 4060 Runner: Strict-Causal UCA `310/310` Apples-to-Apples Training & Java Evaluation.

Eliminates the legacy `+0.5s` frame-selection leak (`294/1,669` Task 1 events in the historical 207v run)
by enforcing and asserting `max(frame_timestamp) <= event_end` on EVERY single train/val/test event.

Compares on the EXACT SAME video set, SAME sampling schedule (`--schedule legacy` or `1fps`), SAME strict-causal
frame slicer (`max(ts) <= end`), and SAME official Java `pycocoevalcap` + `meteor-1.5.jar` evaluator:
  1. `train_centroid` (dummy text baseline from full `UCFCrime_Train.json`)
  2. `c1_uca_gpt2_old_ckpt` (old checkpoint trained on 5,613 events, rescored strictly without `+0.5s`)
  3. `c1_uca_gpt2_1b_fulltrain` (same `CausalUCAGPT2` architecture/loss/decoding trained on all 15,677 events,
     epoch & Task 2 `cos_thresh` selected strictly on `UCFCrime_Val`, zero peek at `UCFCrime_Test`)

Reports transparently across 3 test slices:
  - `test_310_full` (`310` videos / `4,331` events — disclosing that `207/310` were previously evaluated)
  - `test_207_legacy` (`207` previously evaluated videos / `1,669` events, incl. `Normal_Videos_929_x264`)
  - `test_103_new_normal` (`103` completely unseen `Normal_Videos_*` / `2,662` events)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from online_lvc.metrics import compute_caption_corpus_metrics, meteor_sentence_score
from online_lvc_pt.eval_pycocoevalcap import (
    OfficialJavaMeteor,
    compute_pycocoevalcap_metrics,
    compute_soda_c_dataset_java,
    temporal_iou,
    verify_java_meteor_environment,
)
from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone
from scripts.colab_pt_uca_official_benchmark import (
    MAX_PREFIX_FRAMES,
    N_VISUAL_PREFIX,
    PUBLISHED_UCA_DVC,
    PUBLISHED_UCA_VC,
    SEED,
    CausalUCAGPT2,
    causal_stream_segments,
    verify_causality,
)
from scripts.eval_pt_uca_official_java import bootstrap_java_meteor_gap
from scripts.train_pt_c1_person_gpt2 import (
    encode_gpt2_batch,
    grammar_defect_diagnostics,
)

ROOT = Path(__file__).resolve().parents[1]
LEGACY_NORMAL_IN_207 = "Normal_Videos_929_x264"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_uca_features(feat_root: Path, split: str, ann: dict[str, Any], schedule: str) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load extracted `.npz` features for `split` and slice exact `legacy` or `1fps` schedule."""
    sdir = feat_root / split
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    mask_key = "mask_legacy" if schedule == "legacy" else "mask_1fps"
    for vid in sorted(ann.keys()):
        p = sdir / f"{vid}.npz"
        if not p.is_file():
            continue
        z = np.load(p)
        m = z[mask_key].astype(bool)
        if not bool(m.any()):
            continue
        cls_a = z["cls"][m]
        proj_a = z["proj"][m]
        ts_a = z["ts"][m].astype(np.float64)
        assert np.isfinite(cls_a).all() and np.isfinite(ts_a).all(), f"Non-finite features in {vid}"
        if ts_a.size > 1:
            assert bool(np.all(np.diff(ts_a) > 0)), f"Non-monotonic timestamps in {vid}"
        out[vid] = (cls_a, proj_a, ts_a)
    return out


def slice_event_window_strict(
    cls_arr: np.ndarray,
    ts_arr: np.ndarray,
    start: float,
    end: float,
    max_len: int = MAX_PREFIX_FRAMES,
) -> tuple[np.ndarray, float, bool]:
    """STRICTLY causal frame slice: asserts `max(frame_timestamp) <= end` on EVERY sample."""
    mask = (ts_arr >= max(0.0, start - 2.0)) & (ts_arr <= end)
    idxs = np.where(mask)[0]
    in_span = bool(np.any((ts_arr >= start) & (ts_arr <= end)))
    if len(idxs) == 0:
        le = np.where(ts_arr <= end)[0]
        if len(le) == 0:
            raise AssertionError(f"No causal frame with ts <= {end} (min_ts={float(ts_arr[0])})")
        idxs = le[-8:]
    max_ts = float(ts_arr[idxs].max())
    if max_ts > float(end):
        raise AssertionError(f"Causality violation in frame slicing: max_ts={max_ts} > event_end={end}")
    sub = cls_arr[idxs].astype(np.float32)
    if len(sub) > max_len:
        pick = np.linspace(0, len(sub) - 1, max_len).round().astype(np.int64)
        sub = sub[pick]
    elif len(sub) < N_VISUAL_PREFIX:
        pad = np.repeat(sub[:1], N_VISUAL_PREFIX - len(sub), axis=0)
        sub = np.concatenate([pad, sub], axis=0)
    return sub, max_ts, in_span


def build_strict_event_samples(
    ann: dict[str, Any],
    feats: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    max_violation_ms = 0.0
    n_inspan = 0
    for vid, entry in sorted(ann.items()):
        if vid not in feats:
            continue
        cls_a, _proj_a, ts_a = feats[vid]
        for (st, en), sent in zip(entry.get("timestamps", []), entry.get("sentences", []), strict=False):
            cap = " ".join(str(sent).split()).strip()
            if not cap:
                continue
            win, max_ts, has_inspan = slice_event_window_strict(cls_a, ts_a, float(st), float(en))
            max_violation_ms = max(max_violation_ms, max(0.0, (max_ts - float(en)) * 1000.0))
            if has_inspan:
                n_inspan += 1
            rows.append(
                {
                    "video_id": vid,
                    "start": float(st),
                    "end": float(en),
                    "caption": cap,
                    "win_cls": win,
                    "max_frame_ts": max_ts,
                    "has_inspan": has_inspan,
                }
            )
    stats = {
        "n_videos": len({r["video_id"] for r in rows}),
        "n_events": len(rows),
        "n_events_inspan": n_inspan,
        "max_frame_ts_violation_ms": round(max_violation_ms, 6),
    }
    assert max_violation_ms == 0.0, f"Strict causality violated: {max_violation_ms} ms"
    return rows, stats


def collate_wins(wins: list[np.ndarray], tr_mean: np.ndarray, tr_std: np.ndarray, device: str) -> torch.Tensor:
    ml = max(len(w) for w in wins)
    xs = np.zeros((len(wins), ml, 1024), dtype=np.float32)
    for i, w in enumerate(wins):
        wn = (w - tr_mean) / tr_std
        pad = ml - len(wn)
        xs[i, :pad] = wn[0]
        xs[i, pad:] = wn
    return torch.from_numpy(xs).to(device)


def infer_task1_batched(
    model: CausalUCAGPT2,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    tr_mean: np.ndarray,
    tr_std: np.ndarray,
    device: str,
    batch_size: int = 48,
    num_beams: int = 3,
) -> list[str]:
    model.eval()
    preds: list[str] = []
    with torch.no_grad():
        for s in range(0, len(rows), batch_size):
            xb = collate_wins([r["win_cls"] for r in rows[s : s + batch_size]], tr_mean, tr_std, device)
            preds.extend(model.generate_captions(model.encode_prefix(xb), tokenizer, num_beams=num_beams))
    return preds


def evaluate_task2_java(
    pred_by_vid: dict[str, list[dict[str, Any]]],
    gt_by_vid: dict[str, list[dict[str, Any]]],
    meteor: OfficialJavaMeteor,
) -> dict[str, float]:
    tiou_list = (0.3, 0.5, 0.7, 0.9)
    loc_f1s: list[float] = []
    m_b1, m_b4, m_met, m_rl, m_cid = [], [], [], [], []
    n_pred_tot = sum(len(v) for v in pred_by_vid.values())
    n_vids = max(1, len(pred_by_vid))
    for thr in tiou_list:
        tp = 0
        n_p = 0
        n_g = 0
        matched_preds: list[str] = []
        matched_refs: list[list[str]] = []
        for vid, gts in gt_by_vid.items():
            prs = pred_by_vid.get(vid, [])
            n_p += len(prs)
            n_g += len(gts)
            used_g: set[int] = set()
            for pr in prs:
                best_j = -1
                best_iou = thr - 1e-9
                for j, gt in enumerate(gts):
                    if j in used_g:
                        continue
                    iou = temporal_iou((pr["start"], pr["end"]), (gt["start"], gt["end"]))
                    if iou >= best_iou:
                        best_iou = iou
                        best_j = j
                if best_j >= 0:
                    used_g.add(best_j)
                    tp += 1
                    matched_preds.append(pr["caption"])
                    matched_refs.append([gts[best_j]["caption"]])
        prec = tp / max(1, n_p)
        rec = tp / max(1, n_g)
        loc_f1s.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
        if matched_preds:
            sc = compute_pycocoevalcap_metrics(matched_preds, matched_refs, meteor=meteor)
            scale = prec
            m_b1.append(sc["b1"] * scale)
            m_b4.append(sc["b4"] * scale)
            m_met.append(sc["meteor"] * scale)
            m_rl.append(sc["rouge_l"] * scale)
            m_cid.append(sc["cider"] * scale)
        else:
            m_b1.append(0.0)
            m_b4.append(0.0)
            m_met.append(0.0)
            m_rl.append(0.0)
            m_cid.append(0.0)
    soda = compute_soda_c_dataset_java(pred_by_vid, gt_by_vid, meteor=meteor)
    return {
        "avg_ch_per_vid": round(n_pred_tot / n_vids, 2),
        "loc_f1": round(100.0 * float(np.mean(loc_f1s)), 2),
        "b1": round(float(np.mean(m_b1)), 2),
        "b4": round(float(np.mean(m_b4)), 2),
        "meteor": round(float(np.mean(m_met)), 2),
        "rouge_l": round(float(np.mean(m_rl)), 2),
        "cider": round(float(np.mean(m_cid)), 2),
        "soda_c_fujita_java": round(float(soda["soda_c_fujita"]), 2),
        "soda_c_iou_weighted_java": round(float(soda["soda_c_iou_weighted"]), 2),
    }


def select_cos_thresh_on_val(
    ann_va: dict[str, Any],
    feats_va: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> float:
    """Select causal boundary cosine threshold strictly on UCFCrime_Val using tIoU Loc F1."""
    best_thr = 0.90
    best_f1 = -1.0
    for thr in (0.82, 0.86, 0.88, 0.90, 0.92, 0.94):
        f1s = []
        for t_iou in (0.3, 0.5, 0.7, 0.9):
            tp = n_p = n_g = 0
            for vid, entry in ann_va.items():
                if vid not in feats_va:
                    continue
                cls_a, _, ts_a = feats_va[vid]
                segs = causal_stream_segments(cls_a, ts_a, cos_thresh=thr)
                gts = [(float(s), float(e)) for s, e in entry.get("timestamps", [])]
                n_p += len(segs)
                n_g += len(gts)
                used: set[int] = set()
                for st, en in segs:
                    bj = -1
                    bi = t_iou - 1e-9
                    for j, g in enumerate(gts):
                        if j in used:
                            continue
                        iou = temporal_iou((st, en), g)
                        if iou >= bi:
                            bi = iou
                            bj = j
                    if bj >= 0:
                        used.add(bj)
                        tp += 1
            pr = tp / max(1, n_p)
            rc = tp / max(1, n_g)
            f1s.append((2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0)
        mean_f1 = float(np.mean(f1s))
        log(f"[VAL-THRESH] cos_thresh={thr:.2f} -> LocF1={100*mean_f1:.2f}")
        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_thr = thr
    log(f"[VAL-THRESH] Selected cos_thresh={best_thr:.2f} (Val LocF1={100*best_f1:.2f})")
    return best_thr


def infer_task2_stream(
    model: CausalUCAGPT2,
    tokenizer: Any,
    ann_te: dict[str, Any],
    feats_te: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    tr_mean: np.ndarray,
    tr_std: np.ndarray,
    cos_thresh: float,
    device: str,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    model.eval()
    pred_by_vid: dict[str, list[dict[str, Any]]] = {}
    gt_by_vid: dict[str, list[dict[str, Any]]] = {}
    for vid in sorted(v for v in ann_te if v in feats_te):
        cls_a, _, ts_a = feats_te[vid]
        segs = causal_stream_segments(cls_a, ts_a, cos_thresh=cos_thresh)
        gt_ev = [
            {"start": float(st), "end": float(en), "caption": " ".join(str(s).split()).strip()}
            for (st, en), s in zip(ann_te[vid]["timestamps"], ann_te[vid]["sentences"], strict=False)
            if str(s).strip()
        ]
        if not segs or not gt_ev:
            continue
        wins = [slice_event_window_strict(cls_a, ts_a, st, en)[0] for st, en in segs]
        caps: list[str] = []
        with torch.no_grad():
            for s in range(0, len(wins), 32):
                xb = collate_wins(wins[s : s + 32], tr_mean, tr_std, device)
                caps.extend(model.generate_captions(model.encode_prefix(xb), tokenizer, num_beams=3))
        pred_by_vid[vid] = [{"start": st, "end": en, "caption": cp} for (st, en), cp in zip(segs, caps, strict=True)]
        gt_by_vid[vid] = gt_ev
    return pred_by_vid, gt_by_vid


def score_task1_slice(
    preds: list[str],
    refs: list[str],
    vids: list[str],
    meteor: OfficialJavaMeteor,
) -> dict[str, Any]:
    sc = compute_pycocoevalcap_metrics(preds, [[r] for r in refs], meteor=meteor)
    gap = bootstrap_java_meteor_gap(preds, refs, meteor=meteor)
    gdiag = grammar_defect_diagnostics(preds)
    uniq = len({p.strip().lower() for p in preds}) / max(1, len(preds))
    return {
        "n_events": len(refs),
        "n_videos": len(set(vids)),
        "b1": round(float(sc["b1"]), 2),
        "b2": round(float(sc["b2"]), 2),
        "b3": round(float(sc["b3"]), 2),
        "b4": round(float(sc["b4"]), 2),
        "meteor_java": round(float(sc["meteor"]), 2),
        "rouge_l": round(float(sc["rouge_l"]), 2),
        "cider": round(float(sc["cider"]), 2),
        "gap_meteor_java": gap["gap_meteor_java"],
        "gap_meteor_java_ci95": gap["ci95"],
        "unique_ratio": round(uniq, 4),
        "grammar_defect_pct": round(float(gdiag["any_defect_rate_pct"]), 2),
    }


def train_c1_uca_full(
    tr_rows: list[dict[str, Any]],
    va_rows: list[dict[str, Any]],
    device: str,
    epochs: int = 4,
    batch_size: int = 48,
    seed: int = SEED,
) -> tuple[CausalUCAGPT2, Any, np.ndarray, np.ndarray, dict[str, Any]]:
    tr_mean = np.mean([r["win_cls"].mean(axis=0) for r in tr_rows], axis=0, dtype=np.float64).astype(np.float32)
    tr_std = np.std([r["win_cls"].mean(axis=0) for r in tr_rows], axis=0, dtype=np.float64).astype(np.float32)
    tr_std = np.where(tr_std < 1e-6, 1.0, tr_std).astype(np.float32)

    torch.manual_seed(seed)
    np.random.seed(seed)
    lm, tokenizer, prov = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=2)
    model = CausalUCAGPT2(lm).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    init_w = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}

    adapter_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("lm.")]
    lm_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("lm.")]
    opt = torch.optim.AdamW(
        [
            {"params": adapter_p, "lr": 5e-4, "weight_decay": 0.03},
            {"params": lm_p, "lr": 5e-5, "weight_decay": 0.02},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    rng = np.random.default_rng(seed)
    best_val_sc = -1.0
    best_ep = 1
    best_sd: dict[str, torch.Tensor] | None = None
    # Deterministic stratified val subset (up to 800 events across all val videos) for fast epoch selection
    va_idx = np.linspace(0, len(va_rows) - 1, min(800, len(va_rows))).round().astype(int)
    va_sub = [va_rows[int(i)] for i in va_idx]
    va_refs_sub = [r["caption"] for r in va_sub]
    history: list[dict[str, Any]] = []

    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr_rows))
        ep_loss = 0.0
        nb = 0
        t_ep = time.monotonic()
        for s in range(0, len(tr_rows), batch_size):
            b_rows = [tr_rows[int(i)] for i in order[s : s + batch_size]]
            if len(b_rows) < 4:
                continue
            xb = collate_wins([r["win_cls"] for r in b_rows], tr_mean, tr_std, device)
            ids_b, msk_b = encode_gpt2_batch([r["caption"] for r in b_rows], tokenizer, max_len=36)
            ids_b, msk_b = ids_b.to(device), msk_b.to(device)
            xb = xb + 0.04 * torch.randn_like(xb)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pref = model.encode_prefix(xb)
                nll_pos = model.sequence_nll(pref, ids_b, msk_b, ls=0.05)
                nll_neg = model.sequence_nll(torch.roll(pref, shifts=1, dims=0), ids_b, msk_b, ls=0.0)
                loss = nll_pos.mean() + 0.35 * torch.relu(0.4 - (nll_neg - nll_pos)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()

        va_preds = infer_task1_batched(model, tokenizer, va_sub, tr_mean, tr_std, device, batch_size=48, num_beams=1)
        corp_v = compute_caption_corpus_metrics(va_preds, [[x] for x in va_refs_sub])
        sc = 100.0 * corp_v.get("cider", 0.0) + 100.0 * corp_v.get("rouge_l", 0.0)
        row_h = {
            "epoch": ep,
            "train_loss": round(ep_loss / max(1, nb), 4),
            "val_rouge_l": round(100.0 * corp_v["rouge_l"], 2),
            "val_cider": round(100.0 * corp_v["cider"], 2),
            "val_sel_score": round(sc, 2),
            "sec": round(time.monotonic() - t_ep, 1),
        }
        history.append(row_h)
        log(f"[TRAIN 1B] ep {ep}/{epochs} loss={row_h['train_loss']} | val R={row_h['val_rouge_l']} C={row_h['val_cider']} ({row_h['sec']}s)")
        if sc > best_val_sc:
            best_val_sc, best_ep = sc, ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in init_w or not k.startswith("lm.")}

    assert best_sd is not None
    cur = model.state_dict()
    for k, v in best_sd.items():
        cur[k] = v.to(device)
    model.load_state_dict(cur)
    model.eval()

    caus_diff = verify_causality(model)
    delta_sq = sum(float((cur[k].detach().cpu().float() - v.cpu().float()).pow(2).sum().item()) for k, v in init_w.items())
    weight_delta = float(delta_sq ** 0.5)
    assert weight_delta > 0.0, "Trainable weights did not update!"
    meta = {
        "best_epoch": best_ep,
        "best_val_score": round(best_val_sc, 2),
        "max_causality_diff": caus_diff,
        "weight_delta": round(weight_delta, 2),
        "lm_provenance": prov.as_record() if hasattr(prov, "as_record") else prov,
        "history": history,
    }
    return model, tokenizer, tr_mean, tr_std, meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--feat-root", type=Path, default=Path("D:/datasets/uca_clip_l14_1fps"))
    ap.add_argument("--schedule", choices=("legacy", "1fps"), default="legacy")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/pt_uca/step1b_full310")
    ap.add_argument("--old-ckpt", type=Path, default=ROOT / "output/pt_uca/official_test/c1_uca_gpt2_best.pt")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=48)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env_info = verify_java_meteor_environment()
    log(f"[ENV] {env_info['java_version']} | device={device} | schedule={args.schedule}")

    ann_tr = json.loads((ROOT / "tmp/uca/UCFCrime_Train.json").read_text(encoding="utf-8"))
    ann_va = json.loads((ROOT / "tmp/uca/UCFCrime_Val.json").read_text(encoding="utf-8"))
    ann_te = json.loads((ROOT / "tmp/uca/UCFCrime_Test.json").read_text(encoding="utf-8"))
    assert not (set(ann_tr) & set(ann_te)) and not (set(ann_va) & set(ann_te))

    feats_tr = load_uca_features(args.feat_root, "train", ann_tr, args.schedule)
    feats_va = load_uca_features(args.feat_root, "val", ann_va, args.schedule)
    feats_te = load_uca_features(args.feat_root, "test", ann_te, args.schedule)
    log(f"[LOAD] features ({args.schedule}): train={len(feats_tr)}/{len(ann_tr)}, val={len(feats_va)}/{len(ann_va)}, test={len(feats_te)}/{len(ann_te)}")
    assert len(feats_te) == 310, f"Expected 310 test videos, got {len(feats_te)}"

    tr_rows, tr_st = build_strict_event_samples(ann_tr, feats_tr)
    va_rows, va_st = build_strict_event_samples(ann_va, feats_va)
    te_rows, te_st = build_strict_event_samples(ann_te, feats_te)
    log(f"[STRICT-CAUSAL] train={tr_st} | val={va_st} | test={te_st}")

    # 1. Train (or reuse already-trained) new full-data model
    ckpt_new_path = args.out_dir / f"c1_uca_gpt2_1b_{args.schedule}_best.pt"
    if ckpt_new_path.is_file():
        log(f"[RESUME] Loading already-trained checkpoint {ckpt_new_path}")
        ck_new = torch.load(ckpt_new_path, map_location="cpu", weights_only=False)
        lm_new, tokenizer, _ = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=2)
        model_new = CausalUCAGPT2(lm_new).to(device)
        cur_new = model_new.state_dict()
        for k, v in ck_new["state_dict_trainable"].items():
            cur_new[k] = v.to(device)
        model_new.load_state_dict(cur_new)
        model_new.eval()
        tr_mean_new = np.asarray(ck_new["tr_mean"], dtype=np.float32)
        tr_std_new = np.asarray(ck_new["tr_std"], dtype=np.float32)
        train_meta = {
            k: ck_new[k]
            for k in ("best_epoch", "best_val_score", "max_causality_diff", "weight_delta", "lm_provenance", "history")
            if k in ck_new
        }
        verify_causality(model_new)
    else:
        model_new, tokenizer, tr_mean_new, tr_std_new, train_meta = train_c1_uca_full(
            tr_rows, va_rows, device=device, epochs=args.epochs, batch_size=args.batch_size
        )
        torch.save(
            {
                "state_dict_trainable": {
                    k: v.detach().cpu()
                    for k, v in model_new.state_dict().items()
                    if not k.startswith("lm.") or "h.4" in k or "h.5" in k or "ln_f" in k
                },
                "tr_mean": tr_mean_new,
                "tr_std": tr_std_new,
                **train_meta,
                "schedule": args.schedule,
            },
            ckpt_new_path,
        )

    # 2. Select Task 2 boundary threshold strictly on UCFCrime_Val
    val_cos_thresh = select_cos_thresh_on_val(ann_va, feats_va)

    # 3. Load old checkpoint (trained on 5,613 events) for strict apples-to-apples re-eval
    old_ck = torch.load(args.old_ckpt, map_location="cpu", weights_only=False)
    lm_old, _, _ = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=2)
    model_old = CausalUCAGPT2(lm_old).to(device)
    cur_old = model_old.state_dict()
    for k, v in old_ck["state_dict_trainable"].items():
        cur_old[k] = v.to(device)
    model_old.load_state_dict(cur_old)
    model_old.eval()
    old_caus_diff = verify_causality(model_old)
    tr_mean_old = np.asarray(old_ck["tr_mean"], dtype=np.float32)
    tr_std_old = np.asarray(old_ck["tr_std"], dtype=np.float32)

    # 4. Dummy train-centroid baseline on full train text
    rng = np.random.default_rng(SEED)
    tr_caps = [r["caption"] for r in tr_rows]
    cand_c = [tr_caps[int(i)] for i in rng.choice(len(tr_caps), size=min(120, len(tr_caps)), replace=False)]
    samp_r = [tr_caps[int(i)] for i in rng.choice(len(tr_caps), size=min(250, len(tr_caps)), replace=False)]
    centroid_cap = max(cand_c, key=lambda c: float(np.mean([meteor_sentence_score(c, r) for r in samp_r])))

    # 5. Run ONE-SHOT Task 1 & Task 2 inference on all 310 test videos (save immediately before Java scoring)
    pred_path = args.out_dir / f"uca_1b_{args.schedule}_predictions_310v.json"
    te_refs = [r["caption"] for r in te_rows]
    te_vids = [r["video_id"] for r in te_rows]
    if pred_path.is_file():
        log(f"[RESUME] Loading saved predictions from {pred_path}")
        saved_p = json.loads(pred_path.read_text(encoding="utf-8"))
        preds_old = saved_p["preds_old"]
        preds_new = saved_p["preds_new"]
        t2_old_p = saved_p["t2_old"]
        t2_new_p = saved_p["t2_new"]
        t2_gt = saved_p["t2_gt"]
        preds_cent = [centroid_cap] * len(te_refs)
    else:
        log("[INFER] Task 1 old checkpoint on 310v (strict ts<=end)...")
        preds_old = infer_task1_batched(model_old, tokenizer, te_rows, tr_mean_old, tr_std_old, device)
        log("[INFER] Task 1 new 1B full-train checkpoint on 310v (strict ts<=end)...")
        preds_new = infer_task1_batched(model_new, tokenizer, te_rows, tr_mean_new, tr_std_new, device)
        preds_cent = [centroid_cap] * len(te_refs)

        log(f"[INFER] Task 2 old & new checkpoints on 310v (cos_thresh={val_cos_thresh:.2f}, strict ts<=end)...")
        t2_old_p, t2_gt = infer_task2_stream(model_old, tokenizer, ann_te, feats_te, tr_mean_old, tr_std_old, val_cos_thresh, device)
        t2_new_p, _ = infer_task2_stream(model_new, tokenizer, ann_te, feats_te, tr_mean_new, tr_std_new, val_cos_thresh, device)

        pred_path.write_text(
            json.dumps(
                {
                    "schedule": args.schedule,
                    "val_chosen_cos_thresh": val_cos_thresh,
                    "te_vids": te_vids,
                    "te_refs": te_refs,
                    "preds_old": preds_old,
                    "preds_new": preds_new,
                    "t2_old": t2_old_p,
                    "t2_new": t2_new_p,
                    "t2_gt": t2_gt,
                }
            ),
            encoding="utf-8",
        )

    # Partition indices for transparent 3-slice reporting
    idx_all = list(range(len(te_rows)))
    idx_103 = [i for i, v in enumerate(te_vids) if ("Normal" in v) and (v != LEGACY_NORMAL_IN_207)]
    idx_207 = [i for i in idx_all if i not in set(idx_103)]
    vids_103_set = {te_vids[i] for i in idx_103}
    vids_207_set = {te_vids[i] for i in idx_207}

    task1_results: dict[str, dict[str, Any]] = {}
    task2_results: dict[str, dict[str, Any]] = {}
    with OfficialJavaMeteor() as meteor:
        for sl_name, idxs, vset in (
            ("test_310_full", idx_all, set(te_vids)),
            ("test_207_legacy", idx_207, vids_207_set),
            ("test_103_new_normal", idx_103, vids_103_set),
        ):
            refs_s = [te_refs[i] for i in idxs]
            vids_s = [te_vids[i] for i in idxs]
            task1_results[sl_name] = {
                "train_centroid": score_task1_slice([preds_cent[i] for i in idxs], refs_s, vids_s, meteor),
                "c1_uca_gpt2_old_ckpt_5613tr": score_task1_slice([preds_old[i] for i in idxs], refs_s, vids_s, meteor),
                "c1_uca_gpt2_1b_full_15677tr": score_task1_slice([preds_new[i] for i in idxs], refs_s, vids_s, meteor),
            }
            gt_s = {k: v for k, v in t2_gt.items() if k in vset}
            task2_results[sl_name] = {
                "c1_uca_gpt2_old_ckpt_5613tr": evaluate_task2_java({k: v for k, v in t2_old_p.items() if k in vset}, gt_s, meteor),
                "c1_uca_gpt2_1b_full_15677tr": evaluate_task2_java({k: v for k, v in t2_new_p.items() if k in vset}, gt_s, meteor),
            }

    report = {
        "step": f"1B_uca_strict_causal_{args.schedule}",
        "schedule": args.schedule,
        "strict_causality_rule": "assert max(frame_timestamp) <= event_end on every train/val/test event (0.0 ms tolerance)",
        "historical_disclosure": (
            "207 of 310 test videos (1,669 events, incl. Normal_Videos_929_x264) were previously evaluated in the "
            "legacy 207v run (which also had a +0.5s window tolerance affecting 294/1,669 events). The 103 Normal "
            "videos (2,662 events) are completely unseen."
        ),
        "evaluator": env_info["java_version"],
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "strict_event_stats": {"train": tr_st, "val": va_st, "test": te_st},
        "val_chosen_cos_thresh": val_cos_thresh,
        "old_ckpt_causality_diff": old_caus_diff,
        "new_train_meta": train_meta,
        "published_refs_task1": PUBLISHED_UCA_VC,
        "published_refs_task2": PUBLISHED_UCA_DVC,
        "task1_java": task1_results,
        "task2_java": task2_results,
    }
    rep_json = args.out_dir / f"UCA_1B_{args.schedule.upper()}_JAVA_REPORT.json"
    rep_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        f"# Step 1B — Strict-Causal UCA `310/310` Apples-to-Apples Java Benchmark (`schedule={args.schedule}`)",
        "",
        f"- **Strict frame causality verified:** `max_frame_ts_violation_ms = 0.0` across all train (`{tr_st['n_events']}`), val (`{va_st['n_events']}`), test (`{te_st['n_events']}`) events; encoder `max_causality_diff = {train_meta['max_causality_diff']:.1e}`; `‖ΔW‖₂ = {train_meta['weight_delta']}`.",
        "- **Disclosure:** `207/310` test videos (`1,669` events) were previously evaluated in the legacy run (which had `+0.5s` window tolerance on `294/1,669` events). The `103` Normal videos (`2,662` events) are completely unseen.",
        f"- **Val-selected:** `best_epoch = {train_meta['best_epoch']}`, `cos_thresh = {val_cos_thresh:.2f}`.",
        "",
        "## Task 1 — Official Java `pycocoevalcap` + `METEOR-1.5` (GT Proposals, Strict `ts <= end`)",
        "",
        "| Slice | Model | B@1 | B@4 | **METEOR-1.5 (Java)** | **ROUGE-L** | **CIDEr** | Gap M-Java (CI95) | Uniq | GramDef |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|",
        "| *CVPR'24 310v* | *SwinBERT (Offline ref)* | 25.02 | 6.33 | **11.15** | **27.16** | **25.29** | — | — | — |",
    ]
    for sl_name in ("test_310_full", "test_207_legacy", "test_103_new_normal"):
        for mname, d in task1_results[sl_name].items():
            ci = d["gap_meteor_java_ci95"]
            lines.append(
                f"| `{sl_name}` | `{mname}` | {d['b1']:.2f} | {d['b4']:.2f} | **{d['meteor_java']:.2f}** "
                f"| **{d['rouge_l']:.2f}** | **{d['cider']:.2f}** | {d['gap_meteor_java']:+.2f} `[{ci[0]:+.2f}, {ci[1]:+.2f}]` "
                f"| {d['unique_ratio']:.3f} | {d['grammar_defect_pct']:.1f}% |"
            )

    lines.extend(
        [
            "",
            "## Task 2 — Causal Streaming DVC + Java `METEOR-1.5` + Fujita `SODA_c`",
            "",
            "| Slice | Model | Avg Ch/Vid | Loc F1 | B@1 | B@4 | **METEOR-1.5 (Java)** | ROUGE-L | **CIDEr** | **SODA_c (Fujita Java)** | SODA_c (IoU×M) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            "| *CVPR'24 310v* | *PDVC (C3D Offline ref)* | — | — | 8.09 | 0.56 | **4.00** | — | **8.86** | **1.21** | — |",
            "| *CVPR'24 310v* | *PDVC (I3D Offline ref)* | — | — | 8.47 | 0.91 | **4.45** | — | **7.65** | **1.28** | — |",
        ]
    )
    for sl_name in ("test_310_full", "test_207_legacy", "test_103_new_normal"):
        for mname, d in task2_results[sl_name].items():
            lines.append(
                f"| `{sl_name}` | `{mname}` | {d['avg_ch_per_vid']:.2f} | {d['loc_f1']:.2f} | {d['b1']:.2f} | {d['b4']:.2f} "
                f"| **{d['meteor']:.2f}** | {d['rouge_l']:.2f} | **{d['cider']:.2f}** | **{d['soda_c_fujita_java']:.2f}** | {d['soda_c_iou_weighted_java']:.2f} |"
            )

    rep_md = args.out_dir / f"UCA_1B_{args.schedule.upper()}_JAVA_REPORT.md"
    md_text = "\n".join(lines) + "\n"
    rep_md.write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    log(f"[1B-LOCAL] DONE in {report['elapsed_min']} min -> {rep_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
