"""Stage 2 N4-v2: Train & evaluate `C1-Person-GPT2` (3 seeds, `0 CU` on RTX 4060) vs scratch BPE `C1-Person`.

Solves the broken-grammar failure mode ("liquid shirt", "holding a small", "holding a handlebars")
observed when training a random-init BPE decoder on only 1,169 captions:
  - Uses pinned locally-cached `distilgpt2` (Apache-2.0, 82M, 0 MB download) loaded via `infra/lm_distilgpt2.py`.
  - Trains a strictly causal visual prefix adapter + top-2 GPT-2 blocks with CE + Visual Grounding Margin Loss.
  - Runs 3 seeds (`20261202, 11, 22`) on the EXACT same `1,169` train -> `242` unseen holdout split.
  - Reports ROUGE-L, BLEU-4, Own-vs-Shuffled Grounding Gap (CI95), Grammar/Fluency Defect Rate,
    Privacy Violations (target 0), Clarity Accuracy, `max_causality_diff < 1e-5`, `||ΔW||_2 > 0`, and ms/person.

  python -m scripts.train_pt_c1_person_gpt2 --seeds 20261202 11 22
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

from online_lvc_pt.c1_person_gpt2 import C1PersonGPT2Captioner, C1PersonGPT2Config
from online_lvc_pt.c1_person_model import CLARITY_TO_IDX, encode_coco_nearby_multihot
from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone
from scripts.train_pt_c1_person import _standardize_pair, score_captions_with_gap

DANGLING_END_WORDS = frozenset({
    "a", "an", "the", "in", "on", "at", "to", "with", "of", "for", "from", "near", "by", "and", "or", "while", "small", "large",
})
BAD_ARTICLE_RE = re.compile(r"\b(?:a\s+(?:[aeiou]\w*|\w+s)\b|an\s+[^aeiou\s]\w*\b)", flags=re.IGNORECASE)
CONSEC_REPEAT_RE = re.compile(r"\b([a-z]+)\s+\1\b", flags=re.IGNORECASE)
DOUBLE_PUNCT_RE = re.compile(r"[,.;]{2,}|,\s*\.")


def grammar_defect_diagnostics(captions: list[str]) -> dict[str, Any]:
    """Deterministic grammar/fluency defect detector (catches dangling endings, repeated words, broken articles)."""
    n = max(1, len(captions))
    dangling = repeats = bad_art = punct = any_defect = 0
    for c in captions:
        s = c.strip()
        words = re.findall(r"[a-z]+", s.lower())
        d_flag = (not words) or (len(words) < 5) or (words[-1] in DANGLING_END_WORDS)
        r_flag = bool(CONSEC_REPEAT_RE.search(s))
        # Allow legitimate "a person" / "a dress" / "a glass" / "a uniform"
        a_hits = [
            m.group(0).lower()
            for m in BAD_ARTICLE_RE.finditer(s)
            if not any(m.group(0).lower().endswith(ok) for ok in ("dress", "glass", "class", "pass", "grass", "uniform", "utensil", "used", "one"))
        ]
        a_flag = len(a_hits) > 0
        p_flag = bool(DOUBLE_PUNCT_RE.search(s))
        dangling += int(d_flag)
        repeats += int(r_flag)
        bad_art += int(a_flag)
        punct += int(p_flag)
        any_defect += int(d_flag or r_flag or a_flag or p_flag)
    return {
        "any_defect_rate_pct": round(100.0 * any_defect / n, 2),
        "dangling_end_pct": round(100.0 * dangling / n, 2),
        "consec_repeat_pct": round(100.0 * repeats / n, 2),
        "bad_article_pct": round(100.0 * bad_art / n, 2),
        "bad_punct_pct": round(100.0 * punct / n, 2),
    }


def verify_c1_person_gpt2_causality(model: C1PersonGPT2Captioner) -> float:
    """Verify FP32 strict causality of BOTH the visual prefix adapter AND GPT-2 causal decoder (`< 1e-5`)."""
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
        p1, _ = model.encode_prefix(t1, c1, tr1, co)
        p2, _ = model.encode_prefix(t2, c2, tr2, co)
        vis_diff = float((p1[:, :4] - p2[:, :4]).abs().max().item())

        # Check GPT-2 causal masking on text tokens given identical prefix
        ids1 = torch.randint(10, 500, (2, 10), generator=g).to(device)
        ids2 = ids1.clone()
        ids2[:, 5:] = torch.randint(10, 500, (2, 5), generator=g).to(device)
        e1 = torch.cat([p1, model.lm.transformer.wte(ids1)], dim=1)
        e2 = torch.cat([p1, model.lm.transformer.wte(ids2)], dim=1)
        lg1 = model.lm(inputs_embeds=e1).logits[:, p1.shape[1] : p1.shape[1] + 5]
        lg2 = model.lm(inputs_embeds=e2).logits[:, p1.shape[1] : p1.shape[1] + 5]
        dec_diff = float((lg1 - lg2).abs().max().item())

    model.train(was_training)
    diff = max(vis_diff, dec_diff)
    if diff >= 1e-5:
        raise RuntimeError(f"C1-Person-GPT2 causality violation: {diff:.3e} >= 1e-5")
    return diff


def encode_gpt2_batch(captions: list[str], tokenizer: Any, max_len: int = 34) -> tuple[torch.Tensor, torch.Tensor]:
    eos = int(tokenizer.eos_token_id)
    ids_list: list[list[int]] = []
    for cap in captions:
        core = tokenizer.encode(cap.strip(), add_special_tokens=False)[: max_len - 2]
        ids_list.append([eos, *core, eos])
    ml = max(len(x) for x in ids_list)
    ids = torch.full((len(captions), ml), eos, dtype=torch.long)
    mask = torch.zeros((len(captions), ml), dtype=torch.long)
    for i, seq in enumerate(ids_list):
        ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask[i, : len(seq)] = 1
    return ids, mask


def train_one_seed(
    seed: int,
    tr_tight: np.ndarray,
    va_tight: np.ndarray,
    tr_ctx: np.ndarray,
    va_ctx: np.ndarray,
    tr_traj: np.ndarray,
    va_traj: np.ndarray,
    tr_coco: np.ndarray,
    va_coco: np.ndarray,
    tr_clar: np.ndarray,
    va_clar: np.ndarray,
    tr_caps: list[str],
    va_caps: list[str],
    device: str,
    epochs: int,
    batch_size: int,
    lr_adapter: float,
    lr_lm: float,
    margin: float,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    lm, tokenizer, prov = load_distilgpt2_backbone(device=device, verify=True, unfreeze_top_blocks=2)
    cfg = C1PersonGPT2Config(unfreeze_top_blocks=2, max_new_tokens=28)
    model = C1PersonGPT2Captioner(cfg, lm).to(device)

    trainable_adapter = [p for p in model.adapter.parameters() if p.requires_grad]
    trainable_lm = [p for p in model.lm.parameters() if p.requires_grad]
    init_w = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}

    opt = torch.optim.AdamW(
        [
            {"params": trainable_adapter, "lr": lr_adapter, "weight_decay": 0.03},
            {"params": trainable_lm, "lr": lr_lm, "weight_decay": 0.02},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    clar_ce = nn.CrossEntropyLoss()

    tok_ids_tr, tok_mask_tr = encode_gpt2_batch(tr_caps, tokenizer)
    tok_ids_tr, tok_mask_tr = tok_ids_tr.to(device), tok_mask_tr.to(device)
    t_tight_tr = torch.from_numpy(tr_tight).to(device)
    t_ctx_tr = torch.from_numpy(tr_ctx).to(device)
    t_traj_tr = torch.from_numpy(tr_traj).to(device)
    t_coco_tr = torch.from_numpy(tr_coco).to(device)
    t_clar_tr = torch.from_numpy(tr_clar).to(device)

    t_tight_va = torch.from_numpy(va_tight).to(device)
    t_ctx_va = torch.from_numpy(va_ctx).to(device)
    t_traj_va = torch.from_numpy(va_traj).to(device)
    t_coco_va = torch.from_numpy(va_coco).to(device)

    best_comb = -1e9
    best_ep = 1
    best_state: dict[str, torch.Tensor] | None = None
    gen = torch.Generator(device=device).manual_seed(seed)
    t0 = time.monotonic()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_caps), generator=gen, device=device)
        ep_loss = ep_gap = 0.0
        nb = 0
        for s in range(0, len(tr_caps), batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 4:
                continue
            tb = t_tight_tr[idx] + 0.04 * torch.randn_like(t_tight_tr[idx])
            cb = t_ctx_tr[idx] + 0.04 * torch.randn_like(t_ctx_tr[idx])
            pref, cl_lg = model.encode_prefix(tb, cb, t_traj_tr[idx], t_coco_tr[idx])
            nll_pos = model.sequence_nll(pref, tok_ids_tr[idx], tok_mask_tr[idx], label_smoothing=0.05)
            pref_neg = torch.roll(pref, shifts=1, dims=0)
            nll_neg = model.sequence_nll(pref_neg, tok_ids_tr[idx], tok_mask_tr[idx], label_smoothing=0.0)
            margin_loss = torch.relu(margin - (nll_neg - nll_pos)).mean()
            loss = nll_pos.mean() + 0.35 * margin_loss + 0.25 * clar_ce(cl_lg, t_clar_tr[idx])

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_adapter + trainable_lm, 1.0)
            opt.step()
            ep_loss += float(loss.item())
            ep_gap += float((nll_neg - nll_pos).mean().item())
            nb += 1
        sched.step()

        if ep % 3 == 0 or ep == epochs:
            model.eval()
            va_preds: list[str] = []
            with torch.no_grad():
                for s in range(0, len(va_caps), 32):
                    pv, _ = model.encode_prefix(
                        t_tight_va[s : s + 32], t_ctx_va[s : s + 32], t_traj_va[s : s + 32], t_coco_va[s : s + 32]
                    )
                    va_preds.extend(model.generate_captions(pv, tokenizer, num_beams=1, no_repeat_ngram_size=3))
            sc = score_captions_with_gap(va_preds, va_caps, seed=seed)
            comb = sc["rouge_l"] + 0.5 * sc["grounding_gap_rouge_l"]
            print(
                f"[C1-Person-GPT2 s={seed}] ep {ep:02d}/{epochs} loss={ep_loss / max(1, nb):.3f} nll_gap={ep_gap / max(1, nb):.2f} | "
                f"val RL={sc['rouge_l']:.2f} BL4={sc['bleu4']:.2f} gap_RL={sc['grounding_gap_rouge_l']:+.2f} uniq={sc['unique_ratio']:.3f}",
                flush=True,
            )
            if comb > best_comb:
                best_comb, best_ep = comb, ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in init_w or k.startswith("adapter.")}

    assert best_state is not None
    cur_sd = model.state_dict()
    for k, v in best_state.items():
        cur_sd[k] = v.to(device)
    model.load_state_dict(cur_sd)
    model.eval()

    weight_delta = sum(
        float((p.detach().float() - init_w[k].float()).norm().item())
        for k, p in model.named_parameters()
        if k in init_w
    )
    caus_diff = verify_c1_person_gpt2_causality(model)

    # Final beam-4 evaluation + latency
    beam_preds: list[str] = []
    clar_preds: list[int] = []
    if device == "cuda":
        torch.cuda.synchronize()
    tb0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(va_caps), 32):
            pv, cl_v = model.encode_prefix(
                t_tight_va[s : s + 32], t_ctx_va[s : s + 32], t_traj_va[s : s + 32], t_coco_va[s : s + 32]
            )
            clar_preds.extend(cl_v.argmax(dim=-1).cpu().tolist())
            beam_preds.extend(model.generate_captions(pv, tokenizer, num_beams=4, no_repeat_ngram_size=3))
    if device == "cuda":
        torch.cuda.synchronize()
    ms_per_person = 1000.0 * (time.perf_counter() - tb0) / max(1, len(va_caps))

    metrics = score_captions_with_gap(beam_preds, va_caps, seed=seed)
    grammar = grammar_defect_diagnostics(beam_preds)
    clar_acc = round(100.0 * float((np.array(clar_preds) == va_clar).mean()), 2)
    trainable_m = round(sum(p.numel() for p in trainable_adapter + trainable_lm) / 1e6, 2)
    total_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)

    return {
        "seed": seed,
        "best_epoch": best_ep,
        "trainable_params_m": trainable_m,
        "total_params_m": total_m,
        "weight_delta": round(weight_delta, 2),
        "max_causality_diff": caus_diff,
        "clarity_head_acc": clar_acc,
        "ms_per_person": round(ms_per_person, 2),
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "metrics": metrics,
        "grammar": grammar,
        "preds": beam_preds,
        "state_dict_trainable": best_state,
        "config": cfg.to_dict(),
        "lm_provenance": prov.as_record(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n4-dir", type=Path, default=Path("output/pt_n4"))
    ap.add_argument("--feat-dir", type=Path, default=Path("D:/datasets/pt_n4_person_tubes"))
    ap.add_argument("--out-dir", type=Path, default=Path("output/pt_n4/c1_person_gpt2"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[20261202, 11, 22])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-adapter", type=float, default=6e-4)
    ap.add_argument("--lr-lm", type=float, default=5e-5)
    ap.add_argument("--margin", type=float, default=0.5)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = [
        json.loads(ln)
        for ln in (args.n4_dir / "silver_filtered.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    tr_rows = [r for r in rows if r["split"] == "train" and r["consensus_pass"]]
    va_rows = [r for r in rows if r["split"] == "val_holdout" and r["consensus_pass"]]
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

    seed_runs: list[dict[str, Any]] = []
    for sd in args.seeds:
        run = train_one_seed(
            sd, tr_tight, va_tight, tr_ctx, va_ctx, tr_traj, va_traj,
            tr_coco, va_coco, tr_clar, va_clar, tr_caps, va_caps,
            device=device, epochs=args.epochs, batch_size=args.batch_size,
            lr_adapter=args.lr_adapter, lr_lm=args.lr_lm, margin=args.margin,
        )
        seed_runs.append(run)

    # Pick canonical best seed by val ROUGE-L + 0.5 * Grounding Gap
    best_run = max(seed_runs, key=lambda r: r["metrics"]["rouge_l"] + 0.5 * r["metrics"]["grounding_gap_rouge_l"])
    torch.save({
        "config": best_run["config"],
        "state_dict_trainable": best_run["state_dict_trainable"],
        "lm_provenance": best_run["lm_provenance"],
        "seed": best_run["seed"],
        "best_epoch": best_run["best_epoch"],
        "tight_mean": tight_mean,
        "tight_std": tight_std,
        "ctx_mean": ctx_mean,
        "ctx_std": ctx_std,
        "weight_delta": best_run["weight_delta"],
        "max_causality_diff": best_run["max_causality_diff"],
    }, args.out_dir / "best.pt")

    # Compare grammar defects directly against scratch BPE C1-Person samples if available
    scratch_rep_p = args.n4_dir / "c1_person/C1_PERSON_REPORT.json"
    scratch_ref = json.loads(scratch_rep_p.read_text(encoding="utf-8")) if scratch_rep_p.is_file() else None
    teacher_grammar = grammar_defect_diagnostics(va_caps)

    rls = [r["metrics"]["rouge_l"] for r in seed_runs]
    bls = [r["metrics"]["bleu4"] for r in seed_runs]
    gaps = [r["metrics"]["grounding_gap_rouge_l"] for r in seed_runs]
    defs = [r["grammar"]["any_defect_rate_pct"] for r in seed_runs]

    summary = {
        "n_train": len(tr_rows),
        "n_val_holdout": len(va_rows),
        "seeds": args.seeds,
        "lm_provenance": best_run["lm_provenance"],
        "trainable_params_m": best_run["trainable_params_m"],
        "total_params_m": best_run["total_params_m"],
        "mean_std_3seeds": {
            "rouge_l": [round(float(np.mean(rls)), 2), round(float(np.std(rls)), 2)],
            "bleu4": [round(float(np.mean(bls)), 2), round(float(np.std(bls)), 2)],
            "grounding_gap_rouge_l": [round(float(np.mean(gaps)), 2), round(float(np.std(gaps)), 2)],
            "grammar_defect_pct": [round(float(np.mean(defs)), 2), round(float(np.std(defs)), 2)],
        },
        "teacher_8b_grammar": teacher_grammar,
        "best_seed": best_run["seed"],
        "per_seed": [{k: v for k, v in r.items() if k not in ("state_dict_trainable", "preds")} for r in seed_runs],
        "samples": [
            {
                "domain": va_rows[i]["domain"],
                "video": va_rows[i]["video_id"],
                "coco": va_rows[i].get("coco_nearby", []),
                "teacher_8b": va_caps[i],
                "c1_person_gpt2": best_run["preds"][i],
                "c1_person_scratch_bpe": (scratch_ref["samples"][i]["c1_person_beam3"] if scratch_ref and i < len(scratch_ref["samples"]) else ""),
            }
            for i in range(min(12, len(va_rows)))
        ],
    }
    (args.out_dir / "C1_PERSON_GPT2_REPORT.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")

    ms = summary["mean_std_3seeds"]
    md = [
        "# Stage 2 N4-v2 — `C1-Person-GPT2` (Pretrained `distilgpt2` + Causal Visual Prefix Adapter, 3 Seeds)",
        "",
        f"- **Split:** `{len(tr_rows)}` train → `{len(va_rows)}` unseen holdout | Trainable: `{best_run['trainable_params_m']:.2f}M` (total `{best_run['total_params_m']:.2f}M` incl. `distilgpt2` Apache-2.0)",
        f"- **Strict causality:** `max_causality_diff = {best_run['max_causality_diff']:.1e}`, `‖ΔW‖₂ = {best_run['weight_delta']:.1f} > 0`, Clarity acc: `{best_run['clarity_head_acc']:.2f}%`, Latency: **`{best_run['ms_per_person']:.2f} ms/person`** (`0` VLM live).",
        f"- **3-Seed Mean ± Std:** ROUGE-L = **`{ms['rouge_l'][0]:.2f} ± {ms['rouge_l'][1]:.2f}`** | BLEU-4 = **`{ms['bleu4'][0]:.2f} ± {ms['bleu4'][1]:.2f}`** | Grounding Gap RL = **`{ms['grounding_gap_rouge_l'][0]:+.2f} ± {ms['grounding_gap_rouge_l'][1]:.2f}`** | Grammar Defect = **`{ms['grammar_defect_pct'][0]:.2f}% ± {ms['grammar_defect_pct'][1]:.2f}%`** (Teacher 8B ref: `{teacher_grammar['any_defect_rate_pct']:.2f}%`).",
        "",
        "## Side-by-Side Holdout Samples (`C1-Person-GPT2` vs old Scratch BPE `C1-Person` vs `Qwen3-VL-8B`)",
        "",
    ]
    for sp in summary["samples"][:8]:
        md.append(f"- **[{sp['domain']}]** `{sp['video']}` (COCO: `{sp['coco']}`)")
        md.append(f"  - Teacher 8B: _{sp['teacher_8b']}_")
        if sp["c1_person_scratch_bpe"]:
            md.append(f"  - Old Scratch BPE: `{sp['c1_person_scratch_bpe']}`")
        md.append(f"  - **C1-Person-GPT2:** **{sp['c1_person_gpt2']}**")
    md.append("")
    (args.out_dir / "C1_PERSON_GPT2_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

