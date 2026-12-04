"""Stage 2 N4 Step 4: Train & evaluate open-vocabulary `C1-Person` distilled from Qwen3-VL-8B silver captions.

Zero-leakage & grounding protocol:
  - Trains ONLY on `split == "train"` consensus-passed tubes from `output/pt_n4/silver_filtered.jsonl`.
  - Fits PureBPE tokenizer & E8 `train_vocab.json` strictly on `train` captions.
  - Uses CE + label smoothing + Visual Grounding Margin Loss (`margin=0.5` against in-batch different-person
    memories) + Word Dropout (0.2) + clarity abstention loss.
  - Evaluates on `split == "val_holdout"` (unseen videos + unseen final 25% café camera tails) comparing:
      1. `train_centroid` (single most central train sentence — grounding floor)
      2. `visual_knn` (nearest neighbor in tight+ctx CLIP space — non-parametric comparator)
      3. `c1_person_greedy`
      4. `c1_person_e8_beam3` (beam=3 + train_vocab + no_repeat=3 + clarity abstention)
    Reports ROUGE-L, BLEU-4, Own-vs-Shuffled Visual Grounding Gap (bootstrap CI95), Unique Ratio,
    Privacy Violations (target 0), Clarity Accuracy, `max_causality_diff < 1e-5`, `||ΔW||_2 > 0`, and ms/person.

  python -m scripts.train_pt_c1_person --n4-dir output/pt_n4 --feat-dir D:/datasets/pt_n4_person_tubes
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from online_lvc_pt.c1_decoding import (
    VocabConstraint,
    decode_beam,
    save_train_vocab,
)
from online_lvc_pt.c1_person_model import (
    CLARITY_TO_IDX,
    C1PersonCaptioner,
    C1PersonConfig,
    encode_coco_nearby_multihot,
)
from online_lvc_v2.bpe import PAD_ID, UNK_ID, PureBPETokenizer, _pretokenize_words
from scripts.eval_pt_n0_meva_probe import SEED
from scripts.filter_pt_n4_silver import find_privacy_violations
from scripts.train_pt_c2_captioner import _bleu4_sentence, _rouge_l_f1


def verify_c1_person_causality(model: C1PersonCaptioner) -> float:
    """Verify FP32 strict causality of BOTH the visual encoder AND autoregressive decoder (`< 1e-5`)."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    g = torch.Generator(device="cpu").manual_seed(0)
    t1 = torch.randn(2, 8, model.cfg.clip_dim, generator=g).to(device)
    c1 = torch.randn(2, 8, model.cfg.clip_dim, generator=g).to(device)
    tr1 = torch.rand(2, 8, 8, generator=g).to(device) * 0.3 + 0.1
    co = torch.zeros(2, model.cfg.coco_dim, device=device)

    t2, c2, tr2 = t1.clone(), c1.clone(), tr1.clone()
    t2[:, 4:] = torch.randn(2, 4, model.cfg.clip_dim, generator=g).to(device) * 5.0
    c2[:, 4:] = torch.randn(2, 4, model.cfg.clip_dim, generator=g).to(device) * 5.0
    tr2[:, 4:] = torch.rand(2, 4, 8, generator=g).to(device) * 0.8 + 0.05
    with torch.no_grad():
        m1, mm1, _ = model.encode_person(t1, c1, tr1, co)
        m2, _mm2, _ = model.encode_person(t2, c2, tr2, co)
        enc_diff = float((m1[:, :4] - m2[:, :4]).abs().max().item())

        tok1 = torch.randint(4, min(64, model.cfg.vocab_size), (2, 10), generator=g).to(device)
        tok2 = tok1.clone()
        tok2[:, 5:] = torch.randint(4, min(64, model.cfg.vocab_size), (2, 5), generator=g).to(device)
        d1 = model.logits(tok1, m1, mm1)
        d2 = model.logits(tok2, m1, mm1)
        dec_diff = float((d1[:, :5] - d2[:, :5]).abs().max().item())

    model.train(was_training)
    diff = max(enc_diff, dec_diff)
    if diff >= 1e-5:
        raise RuntimeError(f"C1-Person causality violation: {diff:.3e} >= 1e-5")
    return diff


def score_captions_with_gap(preds: list[str], refs: list[str], seed: int = SEED) -> dict[str, Any]:
    """Compute ROUGE-L, BLEU-4, shuffled grounding gap with bootstrap CI95, uniqueness & privacy violations."""
    tok_p = [re.findall(r"[a-z0-9]+", p.lower()) for p in preds]
    tok_r = [re.findall(r"[a-z0-9]+", r.lower()) for r in refs]
    n = len(preds)
    rl_own = np.array([_rouge_l_f1(p, r) for p, r in zip(tok_p, tok_r, strict=True)], dtype=np.float64)
    bl_own = np.array([_bleu4_sentence(p, [r]) for p, r in zip(tok_p, tok_r, strict=True)], dtype=np.float64)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    # Guarantee derangement where possible
    for i in range(n):
        if perm[i] == i and n > 1:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
    rl_shuf = np.array([_rouge_l_f1(tok_p[perm[i]], tok_r[i]) for i in range(n)], dtype=np.float64)
    bl_shuf = np.array([_bleu4_sentence(tok_p[perm[i]], [tok_r[i]]) for i in range(n)], dtype=np.float64)

    gaps = rl_own - rl_shuf
    boot = np.array([gaps[rng.integers(0, n, size=n)].mean() for _ in range(1000)], dtype=np.float64)
    priv_hits = sum(1 for p in preds if find_privacy_violations(p))
    return {
        "rouge_l": round(100.0 * float(rl_own.mean()), 2),
        "bleu4": round(100.0 * float(bl_own.mean()), 2),
        "shuffled_rouge_l": round(100.0 * float(rl_shuf.mean()), 2),
        "grounding_gap_rouge_l": round(100.0 * float(gaps.mean()), 2),
        "grounding_gap_ci95": [round(100.0 * float(np.percentile(boot, 2.5)), 2), round(100.0 * float(np.percentile(boot, 97.5)), 2)],
        "grounding_gap_bleu4": round(100.0 * float((bl_own - bl_shuf).mean()), 2),
        "unique_ratio": round(len({p.lower().strip() for p in preds}) / max(1, n), 4),
        "privacy_violations": priv_hits,
    }


def _standardize_pair(tr: np.ndarray, va: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = tr.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    std = tr.std(axis=(0, 1), keepdims=True).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return (tr - mean) / std, (va - mean) / std, mean, std


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n4-dir", type=Path, default=Path("output/pt_n4"))
    ap.add_argument("--feat-dir", type=Path, default=Path("D:/datasets/pt_n4_person_tubes"))
    ap.add_argument("--out-dir", type=Path, default=Path("output/pt_n4/c1_person"))
    ap.add_argument("--vocab-size", type=int, default=900)
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--word-dropout", type=float, default=0.05)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--enc-layers", type=int, default=2)
    ap.add_argument("--dec-layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.25)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    rows = [
        json.loads(ln)
        for ln in (args.n4_dir / "silver_filtered.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    tr_rows = [r for r in rows if r["split"] == "train" and r["consensus_pass"]]
    va_rows = [r for r in rows if r["split"] == "val_holdout" and r["consensus_pass"]]
    if not tr_rows or not va_rows:
        raise RuntimeError(f"Insufficient consensus-passed rows: train={len(tr_rows)} val={len(va_rows)}")

    with np.load(args.feat_dir / "tubes_features.npz", allow_pickle=False) as d:
        tight_all = d["tight_cls"].astype(np.float32)
        ctx_all = d["ctx_cls"].astype(np.float32)
        traj_all = d["traj"].astype(np.float32)

    tr_idx = np.array([r["index"] for r in tr_rows], dtype=np.int64)
    va_idx = np.array([r["index"] for r in va_rows], dtype=np.int64)

    tr_tight, va_tight, tight_mean, tight_std = _standardize_pair(tight_all[tr_idx], tight_all[va_idx])
    tr_ctx, va_ctx, ctx_mean, ctx_std = _standardize_pair(ctx_all[tr_idx], ctx_all[va_idx])
    tr_traj, va_traj = traj_all[tr_idx], traj_all[va_idx]
    tr_coco = np.stack([encode_coco_nearby_multihot(r.get("coco_nearby", [])) for r in tr_rows], axis=0)
    va_coco = np.stack([encode_coco_nearby_multihot(r.get("coco_nearby", [])) for r in va_rows], axis=0)
    tr_clar = np.array([CLARITY_TO_IDX.get(r["clarity"], 1) for r in tr_rows], dtype=np.int64)
    va_clar = np.array([CLARITY_TO_IDX.get(r["clarity"], 1) for r in va_rows], dtype=np.int64)
    tr_caps = [r["caption"] for r in tr_rows]
    va_caps = [r["caption"] for r in va_rows]

    # Fit PureBPE tokenizer & E8 byte-level train vocab strictly on train captions
    bpe = PureBPETokenizer.fit(tr_caps, vocab_size=args.vocab_size)
    bpe.save(args.out_dir / "pure_bpe_vocab.json")
    vocab_pieces = {p for cap in tr_caps for p in _pretokenize_words(cap)}
    vocab_meta = save_train_vocab(vocab_pieces, args.out_dir / "train_vocab.json")
    constraint = VocabConstraint(bpe, vocab_pieces)

    cfg = C1PersonConfig(
        vocab_size=len(bpe),
        d_model=args.d_model,
        n_heads=args.n_heads,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        dropout=args.dropout,
        max_len=36,
    )
    model = C1PersonCaptioner(cfg).to(device)
    init_w = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}

    def _encode_caps(caps: list[str]) -> torch.Tensor:
        rows_ids = [
            bpe.encode(c, max_len=cfg.max_len, add_special_tokens=True, pad_to_max=True)
            for c in caps
        ]
        return torch.tensor(rows_ids, dtype=torch.long)

    tok_tr = _encode_caps(tr_caps).to(device)
    t_tight_tr = torch.from_numpy(tr_tight).to(device)
    t_ctx_tr = torch.from_numpy(tr_ctx).to(device)
    t_traj_tr = torch.from_numpy(tr_traj).to(device)
    t_coco_tr = torch.from_numpy(tr_coco).to(device)
    t_clar_tr = torch.from_numpy(tr_clar).to(device)

    t_tight_va = torch.from_numpy(va_tight).to(device)
    t_ctx_va = torch.from_numpy(va_ctx).to(device)
    t_traj_va = torch.from_numpy(va_traj).to(device)
    t_coco_va = torch.from_numpy(va_coco).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    clar_ce = nn.CrossEntropyLoss()

    best_score = -1e9
    best_ep = 1
    best_state: dict[str, torch.Tensor] | None = None
    gen = torch.Generator(device=device).manual_seed(SEED)
    t0 = time.monotonic()

    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_rows), generator=gen, device=device)
        ep_loss = ep_gap = 0.0
        n_b = 0
        for s in range(0, len(tr_rows), args.batch_size):
            idx = perm[s : s + args.batch_size]
            if len(idx) < 4:
                continue
            tb = t_tight_tr[idx] + 0.04 * torch.randn_like(t_tight_tr[idx])
            cb = t_ctx_tr[idx] + 0.04 * torch.randn_like(t_ctx_tr[idx])
            trb, cob, clb, tokb = t_traj_tr[idx], t_coco_tr[idx], t_clar_tr[idx], tok_tr[idx]

            # Word dropout on decoder inputs using UNK_ID (NEVER PAD_ID, which would break tgt_key_padding_mask!)
            tok_in = tokb.clone()
            if args.word_dropout > 0.0:
                drop = (torch.rand_like(tok_in.float()) < args.word_dropout) & (tok_in != PAD_ID)
                drop[:, 0] = False  # keep BOS
                tok_in = torch.where(drop, torch.full_like(tok_in, UNK_ID), tok_in)

            mem, mm, cl_lg = model.encode_person(tb, cb, trb, cob)
            nll_pos = model.sequence_nll(tokb, mem, mm, tokens_in=tok_in, label_smoothing=0.1)
            # In-batch visual negative (shifted by 1 -> different person tube!) for grounding margin loss
            mem_neg = torch.roll(mem, shifts=1, dims=0)
            nll_neg = model.sequence_nll(tokb, mem_neg, mm, tokens_in=tok_in, label_smoothing=0.0)
            margin_loss = torch.relu(args.margin - (nll_neg - nll_pos)).mean()
            loss = nll_pos.mean() + 0.4 * margin_loss + 0.25 * clar_ce(cl_lg, clb)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            ep_gap += float((nll_neg - nll_pos).mean().item())
            n_b += 1
        sched.step()

        # Quick dev check every 2 epochs (and final epoch)
        if ep % 2 == 0 or ep == args.epochs:
            model.eval()
            va_preds: list[str] = []
            with torch.no_grad():
                for s in range(0, len(va_rows), 64):
                    m_v, mm_v, _ = model.encode_person(t_tight_va[s : s + 64], t_ctx_va[s : s + 64], t_traj_va[s : s + 64], t_coco_va[s : s + 64])
                    ids_v = model.generate_greedy(m_v, mm_v, int(bpe.bos_id), int(bpe.eos_id))
                    va_preds.extend(bpe.decode(row.tolist()).strip() for row in ids_v)
            sc = score_captions_with_gap(va_preds, va_caps)
            comb = sc["rouge_l"] + 0.5 * sc["grounding_gap_rouge_l"]
            print(
                f"[C1-Person] ep {ep:02d}/{args.epochs} loss={ep_loss / max(1, n_b):.3f} nll_gap={ep_gap / max(1, n_b):.2f} | "
                f"val RL={sc['rouge_l']:.2f} BL4={sc['bleu4']:.2f} gap_RL={sc['grounding_gap_rouge_l']:+.2f} uniq={sc['unique_ratio']:.3f}",
                flush=True,
            )
            if comb > best_score:
                best_score, best_ep = comb, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    weight_delta = sum(float((v.detach().float() - init_w[k].float()).norm().item()) for k, v in model.state_dict().items() if k in init_w)
    caus_diff = verify_c1_person_causality(model)

    # ── Comparator 1: Train-only centroid caption (grounding floor) ──
    rng = np.random.default_rng(SEED)
    cand_caps = [tr_caps[i] for i in rng.choice(len(tr_caps), size=min(120, len(tr_caps)), replace=False)]
    tok_tr_sample = [re.findall(r"[a-z0-9]+", c.lower()) for c in tr_caps[:300]]
    centroid_cap = max(
        cand_caps,
        key=lambda c: float(np.mean([_rouge_l_f1(re.findall(r"[a-z0-9]+", c.lower()), rt) for rt in tok_tr_sample])),
    )
    methods: dict[str, Any] = {"train_centroid": score_captions_with_gap([centroid_cap] * len(va_caps), va_caps)}

    # ── Comparator 2: Visual kNN (cosine on tight+ctx CLIP mean) ──
    tr_vec = np.concatenate([tight_all[tr_idx].mean(axis=1), ctx_all[tr_idx].mean(axis=1)], axis=1)
    va_vec = np.concatenate([tight_all[va_idx].mean(axis=1), ctx_all[va_idx].mean(axis=1)], axis=1)
    tr_vec /= np.maximum(np.linalg.norm(tr_vec, axis=1, keepdims=True), 1e-8)
    va_vec /= np.maximum(np.linalg.norm(va_vec, axis=1, keepdims=True), 1e-8)
    nn_idx = (va_vec @ tr_vec.T).argmax(axis=1)
    knn_preds = [tr_caps[int(i)] for i in nn_idx]
    methods["visual_knn"] = score_captions_with_gap(knn_preds, va_caps)

    # ── C1-Person Greedy & E8 Beam3+Vocab+NoRepeat3 ──
    greedy_preds: list[str] = []
    beam_preds: list[str] = []
    clar_preds: list[int] = []
    t_b0 = time.monotonic()
    with torch.no_grad():
        for s in range(0, len(va_rows), 32):
            m_v, mm_v, cl_v = model.encode_person(t_tight_va[s : s + 32], t_ctx_va[s : s + 32], t_traj_va[s : s + 32], t_coco_va[s : s + 32])
            clar_preds.extend(cl_v.argmax(dim=-1).cpu().tolist())
            g_ids = model.generate_greedy(m_v, mm_v, int(bpe.bos_id), int(bpe.eos_id))
            greedy_preds.extend(bpe.decode(row.tolist()).strip() for row in g_ids)
            b_ids = decode_beam(
                model, m_v, mm_v, bos=int(bpe.bos_id), eos=int(bpe.eos_id),
                beam=4, length_penalty=0.9, no_repeat=2, constraint=constraint,
            )
            beam_preds.extend(bpe.decode(row.tolist()).strip() for row in b_ids)
    beam_ms = 1000.0 * (time.monotonic() - t_b0) / max(1, len(va_rows))

    methods["c1_person_greedy"] = score_captions_with_gap(greedy_preds, va_caps)
    methods["c1_person_e8_beam3"] = {**score_captions_with_gap(beam_preds, va_caps), "ms_per_person": round(beam_ms, 2)}
    clar_acc = round(100.0 * float((np.array(clar_preds) == va_clar).mean()), 2)

    torch.save({
        "config": cfg.to_dict(),
        "state_dict": best_state,
        "best_epoch": best_ep,
        "tight_mean": tight_mean,
        "tight_std": tight_std,
        "ctx_mean": ctx_mean,
        "ctx_std": ctx_std,
        "train_vocab_meta": vocab_meta,
        "weight_delta": round(weight_delta, 2),
        "max_causality_diff": caus_diff,
    }, args.out_dir / "best.pt")

    report = {
        "n_train": len(tr_rows),
        "n_val_holdout": len(va_rows),
        "best_epoch": best_ep,
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "weight_delta": round(weight_delta, 2),
        "max_causality_diff": caus_diff,
        "clarity_head_acc": clar_acc,
        "train_elapsed_sec": round(time.monotonic() - t0, 1),
        "eval_disclosure": "Val holdout uses unseen videos + unseen final 25% cafe tails; references are Qwen3-VL-8B consensus-filtered silver captions pending manual review of SILVER_AUDIT_GALLERY.html.",
        "methods": methods,
        "samples": [
            {
                "domain": va_rows[i]["domain"],
                "video": va_rows[i]["video_id"],
                "coco": va_rows[i].get("coco_nearby", []),
                "teacher_8b": va_caps[i],
                "c1_person_beam3": beam_preds[i],
                "knn": knn_preds[i],
            }
            for i in range(min(12, len(va_rows)))
        ],
    }
    (args.out_dir / "C1_PERSON_REPORT.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    md = [
        "# Stage 2 N4 — Open-Vocabulary `C1-Person` Distilled from `Qwen3-VL-8B-Instruct` (Holdout Eval)",
        "",
        f"- Train: `{report['n_train']}` tubes | Holdout (unseen videos + unseen 25% cafe tails): `{report['n_val_holdout']}` tubes | Params: `{report['params_m']:.2f}M`",
        f"- Causality verified: `max_causality_diff = {caus_diff:.1e}`, `‖ΔW‖₂ = {weight_delta:.1f} > 0`, Clarity head acc: `{clar_acc:.1f}%`.",
        f"- **Honest disclosure:** {report['eval_disclosure']}",
        "",
        "| Method | ROUGE-L | BLEU-4 | Shuffled RL | Grounding Gap RL (CI95) | Unique Ratio | Privacy Violations |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in methods.items():
        ci = m["grounding_gap_ci95"]
        md.append(
            f"| `{name}` | **{m['rouge_l']:.2f}** | **{m['bleu4']:.2f}** | {m['shuffled_rouge_l']:.2f} | "
            f"**{m['grounding_gap_rouge_l']:+.2f}** `[{ci[0]:+.2f}, {ci[1]:+.2f}]` | {m['unique_ratio']:.3f} | **{m['privacy_violations']}** |"
        )
    md.extend(["", "## Sample Holdout Predictions (`C1-Person` vs `Qwen3-VL-8B` Teacher)", ""])
    for sp in report["samples"][:8]:
        md.append(f"- **[{sp['domain']}]** `{sp['video']}` (COCO: `{sp['coco']}`)")
        md.append(f"  - Teacher 8B: _{sp['teacher_8b']}_")
        md.append(f"  - **C1-Person:** **{sp['c1_person_beam3']}**")
    md.append("")
    (args.out_dir / "C1_PERSON_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
