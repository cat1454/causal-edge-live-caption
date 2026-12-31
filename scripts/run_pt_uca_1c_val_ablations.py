"""Step 1C Local RTX 4060 Runner: Controlled Single-Factor Ablations STRICTLY on `UCFCrime_Val` (379v / 3,534 events).

STRICT ZERO-TEST GUARANTEE:
  - NEVER loads `UCFCrime_Test.json` or `test/` features.
  - Every variant enforces `assert max(frame_timestamp) <= event_end` (0.0 ms tolerance) and `verify_causality < 1e-5`.
  - Every variant is scored on ALL 3,534 `UCFCrime_Val` events (plus `val_162_anomaly` & `val_217_normal` breakdown)
    with official Java `pycocoevalcap` + `PTBTokenizer` + `meteor-1.5.jar` + Grounding Gap CI95.

Single-factor experiments (1 variable changed per run):
  - B0: Existing Step 1B `legacy` checkpoint (`output/pt_uca/step1b_full310/c1_uca_gpt2_1b_legacy_best.pt`)
  - U1: Schedule `legacy -> 1fps` (same architecture, loss, hyperparams, decoding)
  - U2: Hard-negative grounding margin (same-video + nearest CLIP cosine in batch, excluding identical captions FM-03)
        on top of `base = winner(B0, U1)`, keeping `word_dropout = 0.0`
  - U3: Decoder `word_dropout = 0.20` on top of `base` (NOT combined with U2!)
  - U23 (conditional): `U2 + U3` combined ONLY if both U2 and U3 individually improve Val over `base`
  - U4: Zero-retrain decoding ablations on best Val checkpoint:
        * U4a: Train-only GPT-2 `VocabConstraint` logit mask (`length_penalty=1.0`)
        * U4b: `length_penalty` sweep `{1.3, 1.6, 2.0}` (without vocab mask)
        * U4c: `VocabConstraint` + best `length_penalty`
  - U5: Task 2 Causal Streaming DVC `(cos_thresh, min_dur, max_dur)` sweep strictly on `UCFCrime_Val` (379 videos)
        with exact Java `METEOR-1.5`, `CIDEr`, `Loc F1`, and Fujita `SODA_c`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from online_lvc.metrics import compute_caption_corpus_metrics
from online_lvc_pt.eval_pycocoevalcap import (
    OfficialJavaMeteor,
    verify_java_meteor_environment,
)
from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone
from scripts.colab_pt_uca_official_benchmark import (
    SEED,
    CausalUCAGPT2,
    causal_stream_segments,
    verify_causality,
)
from scripts.run_pt_uca_1b_local import (
    build_strict_event_samples,
    collate_wins,
    evaluate_task2_java,
    load_uca_features,
    score_task1_slice,
    slice_event_window_strict,
)
from scripts.train_pt_c1_person_gpt2 import encode_gpt2_batch

ROOT = Path(__file__).resolve().parents[1]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_train_gpt2_vocab_mask(tr_rows: list[dict[str, Any]], tokenizer: Any, device: str) -> torch.Tensor:
    """Build boolean mask [vocab_size] of GPT-2 tokens appearing in `UCFCrime_Train` captions + EOS."""
    vocab_size = int(tokenizer.vocab_size)
    allowed = torch.zeros(vocab_size, dtype=torch.bool)
    allowed[int(tokenizer.eos_token_id)] = True
    for r in tr_rows:
        ids = tokenizer.encode(" " + r["caption"], add_special_tokens=False)
        for tid in ids:
            if 0 <= tid < vocab_size:
                allowed[tid] = True
    return allowed.to(device)


@torch.no_grad()
def generate_captions_controlled(
    model: CausalUCAGPT2,
    prefix: torch.Tensor,
    tokenizer: Any,
    *,
    num_beams: int = 3,
    max_new: int = 44,
    length_penalty: float = 1.0,
    allowed_token_mask: torch.Tensor | None = None,
) -> list[str]:
    from transformers import LogitsProcessor, LogitsProcessorList

    class _AllowedMaskProcessor(LogitsProcessor):
        def __init__(self, disallowed_mask: torch.Tensor) -> None:
            self.disallowed = disallowed_mask

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            return scores.masked_fill(self.disallowed.unsqueeze(0), -1e9)

    bsz = prefix.shape[0]
    eos = int(tokenizer.eos_token_id)
    bos = torch.full((bsz, 1), eos, dtype=torch.long, device=prefix.device)
    inp = torch.cat([prefix, model.lm.transformer.wte(bos)], dim=1)
    am = torch.ones((bsz, inp.shape[1]), dtype=torch.long, device=prefix.device)

    lp = LogitsProcessorList()
    if allowed_token_mask is not None:
        lp.append(_AllowedMaskProcessor(~allowed_token_mask))

    gen = model.lm.generate(
        inputs_embeds=inp,
        attention_mask=am,
        max_new_tokens=max_new,
        num_beams=num_beams,
        do_sample=False,
        no_repeat_ngram_size=3,
        length_penalty=length_penalty,
        logits_processor=lp if len(lp) > 0 else None,
        pad_token_id=eos,
        eos_token_id=eos,
    )
    return [" ".join(s.split()).strip() for s in tokenizer.batch_decode(gen, skip_special_tokens=True)]


def sequence_nll_with_word_dropout(
    model: CausalUCAGPT2,
    prefix: torch.Tensor,
    ids: torch.Tensor,
    mask: torch.Tensor,
    *,
    ls: float = 0.0,
    word_dropout: float = 0.0,
) -> torch.Tensor:
    bsz, plen, _ = prefix.shape
    tok_emb = model.lm.transformer.wte(ids)
    if word_dropout > 0.0 and model.training:
        # Drop decoder input token embeddings (keep BOS at index 0 intact)
        keep = torch.rand((bsz, ids.shape[1], 1), device=ids.device) >= word_dropout
        keep[:, 0, :] = True
        tok_emb = tok_emb * keep.to(tok_emb.dtype)
    inp = torch.cat([prefix, tok_emb], dim=1)
    fmask = torch.cat([torch.ones((bsz, plen), dtype=mask.dtype, device=mask.device), mask], dim=1)
    lg = model.lm(inputs_embeds=inp, attention_mask=fmask).logits[:, plen : plen + ids.shape[1] - 1, :].float()
    tgt = ids[:, 1:]
    tm = mask[:, 1:].bool()
    nll = F.cross_entropy(lg.transpose(1, 2), tgt, reduction="none", label_smoothing=ls)
    return (nll * tm).sum(dim=1) / tm.sum(dim=1).clamp(min=1)


def select_hard_neg_indices(b_rows: list[dict[str, Any]], xb: torch.Tensor) -> torch.Tensor:
    """Pick hardest negative in batch per sample: prefer same-video different-caption, else nearest CLIP cosine.

    Strictly excludes identical captions (FM-03) and self.
    """
    bsz = len(b_rows)
    with torch.amp.autocast("cuda", enabled=False):
        v_emb = F.normalize(xb.float().mean(dim=1), dim=-1)
        sim = (v_emb @ v_emb.T).detach().float().cpu().numpy()
    caps = [r["caption"].lower().strip() for r in b_rows]
    vids = [r["video_id"] for r in b_rows]
    neg_idx = np.zeros(bsz, dtype=np.int64)
    for i in range(bsz):
        scores = sim[i].copy()
        scores[i] = -1e9
        for j in range(bsz):
            if caps[j] == caps[i]:
                scores[j] = -1e9
            elif vids[j] == vids[i] and j != i:
                # Boost same-video different-event negatives to mine temporal/action hard negatives
                scores[j] += 1.5
        best_j = int(np.argmax(scores))
        if scores[best_j] <= -1e8:
            best_j = (i + 1) % bsz
        neg_idx[i] = best_j
    return torch.from_numpy(neg_idx).to(xb.device)


def train_variant(
    name: str,
    tr_rows: list[dict[str, Any]],
    va_rows: list[dict[str, Any]],
    out_ckpt: Path,
    *,
    device: str,
    hard_neg: bool = False,
    word_dropout: float = 0.0,
    epochs: int = 4,
    batch_size: int = 48,
    seed: int = SEED,
) -> tuple[CausalUCAGPT2, Any, np.ndarray, np.ndarray, dict[str, Any]]:
    if out_ckpt.is_file():
        log(f"[RESUME {name}] Loading {out_ckpt}")
        ck = torch.load(out_ckpt, map_location="cpu", weights_only=False)
        lm, tok, _ = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=2)
        m = CausalUCAGPT2(lm).to(device)
        cur = m.state_dict()
        for k, v in ck["state_dict_trainable"].items():
            cur[k] = v.to(device)
        m.load_state_dict(cur)
        m.eval()
        verify_causality(m)
        return m, tok, np.asarray(ck["tr_mean"], dtype=np.float32), np.asarray(ck["tr_std"], dtype=np.float32), ck["train_meta"]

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
            ids_b, msk_b = encode_gpt2_batch([r["caption"] for r in b_rows], tokenizer, max_len=40)
            ids_b, msk_b = ids_b.to(device), msk_b.to(device)
            xb_noisy = xb + 0.04 * torch.randn_like(xb)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pref = model.encode_prefix(xb_noisy)
                nll_pos = sequence_nll_with_word_dropout(model, pref, ids_b, msk_b, ls=0.05, word_dropout=word_dropout)
                if hard_neg:
                    neg_idx = select_hard_neg_indices(b_rows, xb)
                    pref_neg = pref[neg_idx]
                else:
                    pref_neg = torch.roll(pref, shifts=1, dims=0)
                # Compute negative NLL cleanly without word dropout (FM-15)
                nll_neg = sequence_nll_with_word_dropout(model, pref_neg, ids_b, msk_b, ls=0.0, word_dropout=0.0)
                nll_pos_clean = (
                    sequence_nll_with_word_dropout(model, pref, ids_b, msk_b, ls=0.0, word_dropout=0.0)
                    if word_dropout > 0.0
                    else nll_pos
                )
                loss = nll_pos.mean() + 0.35 * torch.relu(0.4 - (nll_neg - nll_pos_clean)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            ep_loss += float(loss.item())
            nb += 1
        sched.step()

        model.eval()
        va_preds: list[str] = []
        with torch.no_grad():
            for s in range(0, len(va_sub), 48):
                xb_v = collate_wins([r["win_cls"] for r in va_sub[s : s + 48]], tr_mean, tr_std, device)
                va_preds.extend(generate_captions_controlled(model, model.encode_prefix(xb_v), tokenizer, num_beams=1, max_new=36))
        corp_v = compute_caption_corpus_metrics(va_preds, [[x] for x in va_refs_sub])
        sc = 100.0 * corp_v.get("cider", 0.0) + 100.0 * corp_v.get("rouge_l", 0.0)
        row_h = {
            "epoch": ep,
            "train_loss": round(ep_loss / max(1, nb), 4),
            "val_sub_rl": round(100.0 * corp_v["rouge_l"], 2),
            "val_sub_cider": round(100.0 * corp_v["cider"], 2),
            "val_sel_score": round(sc, 2),
            "sec": round(time.monotonic() - t_ep, 1),
        }
        history.append(row_h)
        log(f"[{name}] ep {ep}/{epochs} loss={row_h['train_loss']} | val_sub R={row_h['val_sub_rl']} C={row_h['val_sub_cider']} ({row_h['sec']}s)")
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
    w_delta = float(delta_sq ** 0.5)
    assert w_delta > 0.0
    train_meta = {
        "name": name,
        "hard_neg": hard_neg,
        "word_dropout": word_dropout,
        "best_epoch": best_ep,
        "best_val_sub_score": round(best_val_sc, 2),
        "max_causality_diff": caus_diff,
        "weight_delta": round(w_delta, 2),
        "lm_provenance": prov.as_record() if hasattr(prov, "as_record") else prov,
        "history": history,
    }
    torch.save(
        {
            "state_dict_trainable": {k: v.detach().cpu() for k, v in best_sd.items()},
            "tr_mean": tr_mean,
            "tr_std": tr_std,
            "train_meta": train_meta,
        },
        out_ckpt,
    )
    return model, tokenizer, tr_mean, tr_std, train_meta


def eval_model_on_val_java(
    tag: str,
    model: CausalUCAGPT2,
    tokenizer: Any,
    va_rows: list[dict[str, Any]],
    tr_mean: np.ndarray,
    tr_std: np.ndarray,
    device: str,
    meteor: OfficialJavaMeteor,
    out_preds_path: Path,
    *,
    num_beams: int = 3,
    max_new: int = 44,
    length_penalty: float = 1.0,
    allowed_token_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    refs = [r["caption"] for r in va_rows]
    vids = [r["video_id"] for r in va_rows]
    if out_preds_path.is_file():
        preds = json.loads(out_preds_path.read_text(encoding="utf-8"))["preds"]
    else:
        model.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(va_rows), 48):
                xb = collate_wins([r["win_cls"] for r in va_rows[s : s + 48]], tr_mean, tr_std, device)
                preds.extend(
                    generate_captions_controlled(
                        model,
                        model.encode_prefix(xb),
                        tokenizer,
                        num_beams=num_beams,
                        max_new=max_new,
                        length_penalty=length_penalty,
                        allowed_token_mask=allowed_token_mask,
                    )
                )
        out_preds_path.write_text(json.dumps({"tag": tag, "preds": preds}), encoding="utf-8")

    idx_all = list(range(len(va_rows)))
    idx_norm = [i for i, v in enumerate(vids) if "Normal" in v]
    idx_anom = [i for i, v in enumerate(vids) if "Normal" not in v]

    res: dict[str, Any] = {}
    for sl_name, idxs in (("val_all_379v", idx_all), ("val_162_anomaly", idx_anom), ("val_217_normal", idx_norm)):
        p_s = [preds[i] for i in idxs]
        r_s = [refs[i] for i in idxs]
        v_s = [vids[i] for i in idxs]
        sc = score_task1_slice(p_s, r_s, v_s, meteor)
        p_words = sum(len(x.split()) for x in p_s)
        r_words = max(1, sum(len(x.split()) for x in r_s))
        sc["len_ratio"] = round(p_words / r_words, 3)
        res[sl_name] = sc

    all_m = res["val_all_379v"]
    log(
        f"[VAL {tag}] M-Java={all_m['meteor_java']:.2f} R-L={all_m['rouge_l']:.2f} CIDEr={all_m['cider']:.2f} "
        f"Gap={all_m['gap_meteor_java']:+.2f} Uniq={all_m['unique_ratio']:.3f} LenR={all_m['len_ratio']:.2f} Def={all_m['grammar_defect_pct']:.1f}%"
    )
    return res


def run_u5_task2_val_sweep(
    model: CausalUCAGPT2,
    tokenizer: Any,
    ann_va: dict[str, Any],
    feats_va: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    tr_mean: np.ndarray,
    tr_std: np.ndarray,
    device: str,
    meteor: OfficialJavaMeteor,
    *,
    length_penalty: float = 1.0,
    allowed_token_mask: torch.Tensor | None = None,
) -> list[dict[str, Any]]:
    """Sweep Task 2 streaming boundary params strictly on UCFCrime_Val (379 videos)."""
    configs = [
        {"cos_thresh": 0.94, "min_dur": 6.0, "max_dur": 28.0, "label": "legacy_094_28s"},
        {"cos_thresh": 0.90, "min_dur": 6.0, "max_dur": 28.0, "label": "cos090_28s"},
        {"cos_thresh": 0.86, "min_dur": 8.0, "max_dur": 45.0, "label": "cos086_8_45s"},
        {"cos_thresh": 0.82, "min_dur": 10.0, "max_dur": 60.0, "label": "cos082_10_60s"},
        {"cos_thresh": 0.78, "min_dur": 12.0, "max_dur": 75.0, "label": "cos078_12_75s"},
        {"cos_thresh": 0.75, "min_dur": 15.0, "max_dur": 90.0, "label": "cos075_15_90s"},
    ]
    gt_by_vid: dict[str, list[dict[str, Any]]] = {}
    for vid in sorted(v for v in ann_va if v in feats_va):
        gt_ev = [
            {"start": float(st), "end": float(en), "caption": " ".join(str(s).split()).strip()}
            for (st, en), s in zip(ann_va[vid]["timestamps"], ann_va[vid]["sentences"], strict=False)
            if str(s).strip()
        ]
        if gt_ev:
            gt_by_vid[vid] = gt_ev

    results: list[dict[str, Any]] = []
    model.eval()
    for cfg in configs:
        pred_by_vid: dict[str, list[dict[str, Any]]] = {}
        for vid in sorted(gt_by_vid):
            cls_a, _, ts_a = feats_va[vid]
            segs = causal_stream_segments(
                cls_a,
                ts_a,
                cos_thresh=float(cfg["cos_thresh"]),
                min_dur=float(cfg["min_dur"]),
                max_dur=float(cfg["max_dur"]),
            )
            if not segs:
                continue
            wins = [slice_event_window_strict(cls_a, ts_a, st, en)[0] for st, en in segs]
            caps: list[str] = []
            with torch.no_grad():
                for s in range(0, len(wins), 32):
                    xb = collate_wins(wins[s : s + 32], tr_mean, tr_std, device)
                    caps.extend(
                        generate_captions_controlled(
                            model,
                            model.encode_prefix(xb),
                            tokenizer,
                            num_beams=3,
                            max_new=44,
                            length_penalty=length_penalty,
                            allowed_token_mask=allowed_token_mask,
                        )
                    )
            pred_by_vid[vid] = [{"start": st, "end": en, "caption": cp} for (st, en), cp in zip(segs, caps, strict=True)]
        ev = evaluate_task2_java(pred_by_vid, gt_by_vid, meteor)
        row = {**cfg, **ev}
        results.append(row)
        log(
            f"[U5 VAL {cfg['label']}] AvgCh={ev['avg_ch_per_vid']:.2f} LocF1={ev['loc_f1']:.2f} "
            f"M-Java={ev['meteor']:.2f} CIDEr={ev['cider']:.2f} SODA_c={ev['soda_c_fujita_java']:.2f}"
        )
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--feat-root", type=Path, default=Path("D:/datasets/uca_clip_l14_1fps"))
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/pt_uca/step1c_val_ablations")
    ap.add_argument("--b0-ckpt", type=Path, default=ROOT / "output/pt_uca/step1b_full310/c1_uca_gpt2_1b_legacy_best.pt")
    ap.add_argument("--epochs", type=int, default=4)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env_info = verify_java_meteor_environment()
    log(f"[1C-VAL] {env_info['java_version']} | device={device} | ZERO TEST TOUCH")

    ann_tr = json.loads((ROOT / "tmp/uca/UCFCrime_Train.json").read_text(encoding="utf-8"))
    ann_va = json.loads((ROOT / "tmp/uca/UCFCrime_Val.json").read_text(encoding="utf-8"))
    assert not (set(ann_tr) & set(ann_va))

    # Load legacy and 1fps Val/Train features
    feats_va_leg = load_uca_features(args.feat_root, "val", ann_va, "legacy")
    va_rows_leg, va_st_leg = build_strict_event_samples(ann_va, feats_va_leg)

    feats_tr_1fps = load_uca_features(args.feat_root, "train", ann_tr, "1fps")
    feats_va_1fps = load_uca_features(args.feat_root, "val", ann_va, "1fps")
    tr_rows_1fps, tr_st_1fps = build_strict_event_samples(ann_tr, feats_tr_1fps)
    va_rows_1fps, va_st_1fps = build_strict_event_samples(ann_va, feats_va_1fps)
    log(f"[LOAD] legacy val={va_st_leg} | 1fps train={tr_st_1fps} | 1fps val={va_st_1fps}")

    val_table: dict[str, Any] = {}
    metas: dict[str, Any] = {}

    with OfficialJavaMeteor() as meteor:
        # ── B0: Baseline Step 1B legacy checkpoint on UCFCrime_Val (legacy schedule) ──
        ck_b0 = torch.load(args.b0_ckpt, map_location="cpu", weights_only=False)
        lm_b0, tok, _ = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=2)
        m_b0 = CausalUCAGPT2(lm_b0).to(device)
        cur_b0 = m_b0.state_dict()
        for k, v in ck_b0["state_dict_trainable"].items():
            cur_b0[k] = v.to(device)
        m_b0.load_state_dict(cur_b0)
        m_b0.eval()
        verify_causality(m_b0)
        val_table["B0_legacy_baseline"] = eval_model_on_val_java(
            "B0_legacy_baseline",
            m_b0,
            tok,
            va_rows_leg,
            np.asarray(ck_b0["tr_mean"], dtype=np.float32),
            np.asarray(ck_b0["tr_std"], dtype=np.float32),
            device,
            meteor,
            args.out_dir / "preds_B0_legacy_val.json",
            max_new=32,
        )
        del m_b0, lm_b0
        torch.cuda.empty_cache()

        # ── U1: Single factor: schedule legacy -> 1fps ──
        m_u1, tok, mu_u1, sd_u1, meta_u1 = train_variant(
            "U1_1fps",
            tr_rows_1fps,
            va_rows_1fps,
            args.out_dir / "ckpt_U1_1fps.pt",
            device=device,
            hard_neg=False,
            word_dropout=0.0,
            epochs=args.epochs,
        )
        metas["U1_1fps"] = meta_u1
        val_table["U1_1fps"] = eval_model_on_val_java(
            "U1_1fps",
            m_u1,
            tok,
            va_rows_1fps,
            mu_u1,
            sd_u1,
            device,
            meteor,
            args.out_dir / "preds_U1_1fps_val.json",
            max_new=32,
        )
        del m_u1
        torch.cuda.empty_cache()

        # Choose base schedule for U2 & U3 based on Val CIDEr + Java-METEOR
        b0_sc = val_table["B0_legacy_baseline"]["val_all_379v"]["cider"] + val_table["B0_legacy_baseline"]["val_all_379v"]["meteor_java"]
        u1_sc = val_table["U1_1fps"]["val_all_379v"]["cider"] + val_table["U1_1fps"]["val_all_379v"]["meteor_java"]
        base_sched = "1fps" if u1_sc >= b0_sc else "legacy"
        log(f"[SELECT BASE] B0={b0_sc:.2f} vs U1_1fps={u1_sc:.2f} -> base_sched={base_sched}")
        if base_sched == "1fps":
            tr_base, va_base, feats_va_base = tr_rows_1fps, va_rows_1fps, feats_va_1fps
            base_tag = "U1_1fps"
        else:
            feats_tr_leg = load_uca_features(args.feat_root, "train", ann_tr, "legacy")
            tr_base, _ = build_strict_event_samples(ann_tr, feats_tr_leg)
            va_base, feats_va_base = va_rows_leg, feats_va_leg
            base_tag = "B0_legacy_baseline"

        # ── U2: Single factor: Hard-Negative Mining (word_dropout=0.0) ──
        m_u2, tok, mu_u2, sd_u2, meta_u2 = train_variant(
            f"U2_hardneg_{base_sched}",
            tr_base,
            va_base,
            args.out_dir / f"ckpt_U2_hardneg_{base_sched}.pt",
            device=device,
            hard_neg=True,
            word_dropout=0.0,
            epochs=args.epochs,
        )
        metas["U2_hardneg"] = meta_u2
        val_table["U2_hardneg"] = eval_model_on_val_java(
            "U2_hardneg",
            m_u2,
            tok,
            va_base,
            mu_u2,
            sd_u2,
            device,
            meteor,
            args.out_dir / "preds_U2_hardneg_val.json",
            max_new=32,
        )
        del m_u2
        torch.cuda.empty_cache()

        # ── U3: Single factor: Word Dropout 0.20 (random roll, NOT combined with U2) ──
        m_u3, tok, mu_u3, sd_u3, meta_u3 = train_variant(
            f"U3_worddrop020_{base_sched}",
            tr_base,
            va_base,
            args.out_dir / f"ckpt_U3_worddrop020_{base_sched}.pt",
            device=device,
            hard_neg=False,
            word_dropout=0.20,
            epochs=args.epochs,
        )
        metas["U3_worddrop020"] = meta_u3
        val_table["U3_worddrop020"] = eval_model_on_val_java(
            "U3_worddrop020",
            m_u3,
            tok,
            va_base,
            mu_u3,
            sd_u3,
            device,
            meteor,
            args.out_dir / "preds_U3_worddrop020_val.json",
            max_new=32,
        )
        del m_u3
        torch.cuda.empty_cache()

        # Check if BOTH U2 and U3 beat base independently -> run U23 combined
        base_v = val_table[base_tag]["val_all_379v"]
        u2_v = val_table["U2_hardneg"]["val_all_379v"]
        u3_v = val_table["U3_worddrop020"]["val_all_379v"]
        u2_better = (u2_v["cider"] + u2_v["meteor_java"]) > (base_v["cider"] + base_v["meteor_java"])
        u3_better = (u3_v["cider"] + u3_v["meteor_java"]) > (base_v["cider"] + base_v["meteor_java"])
        cand_ckpts: dict[str, Path] = {
            base_tag: (args.out_dir / "ckpt_U1_1fps.pt") if base_sched == "1fps" else args.b0_ckpt,
            "U2_hardneg": args.out_dir / f"ckpt_U2_hardneg_{base_sched}.pt",
            "U3_worddrop020": args.out_dir / f"ckpt_U3_worddrop020_{base_sched}.pt",
        }
        if u2_better and u3_better:
            m_u23, tok, mu_u23, sd_u23, meta_u23 = train_variant(
                f"U23_hardneg_wd020_{base_sched}",
                tr_base,
                va_base,
                args.out_dir / f"ckpt_U23_hardneg_wd020_{base_sched}.pt",
                device=device,
                hard_neg=True,
                word_dropout=0.20,
                epochs=args.epochs,
            )
            metas["U23_combined"] = meta_u23
            val_table["U23_combined"] = eval_model_on_val_java(
                "U23_combined",
                m_u23,
                tok,
                va_base,
                mu_u23,
                sd_u23,
                device,
                meteor,
                args.out_dir / "preds_U23_combined_val.json",
                max_new=32,
            )
            cand_ckpts["U23_combined"] = args.out_dir / f"ckpt_U23_hardneg_wd020_{base_sched}.pt"
            del m_u23
            torch.cuda.empty_cache()

        # Select winning trained checkpoint on Val for U4 (decoding) and U5 (Task 2 boundary)
        best_train_tag = max(
            cand_ckpts.keys(),
            key=lambda t: val_table[t]["val_all_379v"]["cider"] + val_table[t]["val_all_379v"]["meteor_java"],
        )
        best_ckpt_path = cand_ckpts[best_train_tag]
        log(f"[SELECT TRAIN] Best on Val -> {best_train_tag} ({best_ckpt_path.name})")

        ck_best = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        lm_best, tok, _ = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=2)
        m_best = CausalUCAGPT2(lm_best).to(device)
        cur_best = m_best.state_dict()
        for k, v in ck_best["state_dict_trainable"].items():
            cur_best[k] = v.to(device)
        m_best.load_state_dict(cur_best)
        m_best.eval()
        mu_best = np.asarray(ck_best["tr_mean"], dtype=np.float32)
        sd_best = np.asarray(ck_best["tr_std"], dtype=np.float32)

        # ── U4: Zero-retrain decoding controls on Val ──
        vocab_mask = build_train_gpt2_vocab_mask(tr_base, tok, device)
        log(f"[U4] Train-only GPT-2 vocab mask: {int(vocab_mask.sum())}/{int(vocab_mask.numel())} tokens allowed")
        val_table["U4a_vocab_mask"] = eval_model_on_val_java(
            "U4a_vocab_mask",
            m_best,
            tok,
            va_base,
            mu_best,
            sd_best,
            device,
            meteor,
            args.out_dir / "preds_U4a_vocab_mask_val.json",
            max_new=32,
            length_penalty=1.0,
            allowed_token_mask=vocab_mask,
        )
        best_lp = 1.0
        best_lp_sc = val_table[best_train_tag]["val_all_379v"]["cider"] + val_table[best_train_tag]["val_all_379v"]["meteor_java"]
        for lp_val in (1.3, 1.6, 2.0):
            tag_lp = f"U4b_lenpen_{str(lp_val).replace('.', '')}"
            val_table[tag_lp] = eval_model_on_val_java(
                tag_lp,
                m_best,
                tok,
                va_base,
                mu_best,
                sd_best,
                device,
                meteor,
                args.out_dir / f"preds_{tag_lp}_val.json",
                max_new=44,
                length_penalty=lp_val,
                allowed_token_mask=None,
            )
            sc_lp = val_table[tag_lp]["val_all_379v"]["cider"] + val_table[tag_lp]["val_all_379v"]["meteor_java"]
            if sc_lp > best_lp_sc:
                best_lp_sc = sc_lp
                best_lp = lp_val

        use_vocab = (
            val_table["U4a_vocab_mask"]["val_all_379v"]["cider"] + val_table["U4a_vocab_mask"]["val_all_379v"]["meteor_java"]
            >= val_table[best_train_tag]["val_all_379v"]["cider"] + val_table[best_train_tag]["val_all_379v"]["meteor_java"]
        )
        if best_lp != 1.0:
            val_table["U4c_vocab_plus_best_lp"] = eval_model_on_val_java(
                "U4c_vocab_plus_best_lp",
                m_best,
                tok,
                va_base,
                mu_best,
                sd_best,
                device,
                meteor,
                args.out_dir / "preds_U4c_vocab_lp_val.json",
                max_new=44,
                length_penalty=best_lp,
                allowed_token_mask=vocab_mask,
            )
            u4c_sc = val_table["U4c_vocab_plus_best_lp"]["val_all_379v"]["cider"] + val_table["U4c_vocab_plus_best_lp"]["val_all_379v"]["meteor_java"]
            use_vocab = u4c_sc >= best_lp_sc

        # ── U5: Task 2 Streaming DVC boundary sweep strictly on UCFCrime_Val (379v) ──
        u5_results = run_u5_task2_val_sweep(
            m_best,
            tok,
            ann_va,
            feats_va_base,
            mu_best,
            sd_best,
            device,
            meteor,
            length_penalty=best_lp,
            allowed_token_mask=vocab_mask if use_vocab else None,
        )

    best_u5 = max(u5_results, key=lambda r: r["cider"] + r["meteor"] + 0.5 * r["soda_c_fujita_java"])
    summary = {
        "step": "1C_uca_val_single_factor_ablations",
        "zero_test_touch": True,
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "strict_val_stats": {"legacy": va_st_leg, "1fps": va_st_1fps},
        "base_schedule_selected": base_sched,
        "best_train_variant_on_val": best_train_tag,
        "best_ckpt_path": str(best_ckpt_path),
        "best_decoding_on_val": {"length_penalty": best_lp, "vocab_constraint": use_vocab},
        "best_u5_task2_on_val": best_u5,
        "train_metas": metas,
        "task1_val_java": val_table,
        "task2_u5_val_sweep": u5_results,
    }
    (args.out_dir / "UCA_1C_VAL_ABLATIONS_REPORT.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Step 1C — Single-Factor Ablations STRICTLY on `UCFCrime_Val` (`379` Videos / `3,534` Events, `0` Test Touch)",
        "",
        f"- **Elapsed:** `{summary['elapsed_min']} min` (local RTX 4060, `0` Kaggle GPU hours) | **Strict `max(ts) <= event_end` (`0.0 ms`)**",
        f"- **Winner on Val:** Train=`{best_train_tag}` (`schedule={base_sched}`), Decoding=`len_pen={best_lp}, vocab_mask={use_vocab}`, Task 2=`{best_u5['label']}` (`cos={best_u5['cos_thresh']}, min={best_u5['min_dur']}s, max={best_u5['max_dur']}s`).",
        "",
        "## Task 1 — `UCFCrime_Val` (`379` Videos / `3,534` Events, Official Java `pycocoevalcap` + `METEOR-1.5`)",
        "",
        "| Variant | All B@4 | **All M-Java** | **All R-L** | **All CIDEr** | Gap M-Java (CI95) | Uniq | LenR | Def% | Anom CIDEr | Norm CIDEr |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for tag, d in val_table.items():
        a = d["val_all_379v"]
        an = d["val_162_anomaly"]
        nm = d["val_217_normal"]
        ci = a["gap_meteor_java_ci95"]
        lines.append(
            f"| `{tag}` | {a['b4']:.2f} | **{a['meteor_java']:.2f}** | **{a['rouge_l']:.2f}** | **{a['cider']:.2f}** "
            f"| {a['gap_meteor_java']:+.2f} `[{ci[0]:+.2f}, {ci[1]:+.2f}]` | {a['unique_ratio']:.3f} | {a['len_ratio']:.2f} "
            f"| {a['grammar_defect_pct']:.1f}% | {an['cider']:.2f} | {nm['cider']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Task 2 (`U5`) — Streaming DVC Boundary Sweep on `UCFCrime_Val` (`379` Videos, Java `METEOR-1.5` + Fujita `SODA_c`)",
            "",
            "| Config | Avg Ch/Vid | Loc F1 | B@1 | B@4 | **M-Java** | R-L | **CIDEr** | **`SODA_c` (Fujita Java)** | `SODA_c` (IoU×M) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in u5_results:
        lines.append(
            f"| `{r['label']}` | {r['avg_ch_per_vid']:.2f} | {r['loc_f1']:.2f} | {r['b1']:.2f} | {r['b4']:.2f} "
            f"| **{r['meteor']:.2f}** | {r['rouge_l']:.2f} | **{r['cider']:.2f}** | **{r['soda_c_fujita_java']:.2f}** | {r['soda_c_iou_weighted_java']:.2f} |"
        )
    md = "\n".join(lines) + "\n"
    (args.out_dir / "UCA_1C_VAL_ABLATIONS_REPORT.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    log(f"[1C-VAL] DONE -> {args.out_dir / 'UCA_1C_VAL_ABLATIONS_REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
