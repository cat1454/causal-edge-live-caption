"""Evaluate beam-k candidate reranking with self-trained `GroundingScorer` vs zero-shot CLIP (`v6-grounding-rerank`).

Evaluates ONLY on frozen `N4-Fixed-Val` (`load_split("va")`). Any `--split` other than `va` is explicitly refused so
`N4-Locked-Test` is never touched. Reranking weight `lambda` is selected via 2-fold cross-fitting over `fold_of(tube_id)`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from online_lvc_pt.c1_person_qwen25 import CausalPersonPrefixLM
from online_lvc_pt.grounding_scorer import (
    GroundingScorer,
    crossfit_pick,
    fold_of,
    postprocess_caption,
)
from online_lvc_pt.infra.clip_encoder import (
    FrozenClipTextEncoder,
    load_clip_visual_projection,
)
from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone
from online_lvc_pt.infra.lm_qwen25 import load_qwen25_05b_backbone
from scripts.densevid_eval_py3 import _scorers
from scripts.eval_pt_c1_person_v5_paper_suite import (
    LoadedModel,
    free,
    full_report,
    generate,
    load_split,
)

DEFAULT_CKPT = ROOT / "output/pt_n4_v5/models/c1_person_v5_distilgpt2_s102.pt"
DEFAULT_SCORER = ROOT / "output/pt_n4_v6/scorer/grounding_scorer.pt"
DEFAULT_OUT = ROOT / "output/pt_n4_v6/rerank"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def validate_split(split: str) -> str:
    """Refuse any split other than `va` (N4-Fixed-Val); Locked-Test (`te`) is strictly forbidden."""
    if split != "va":
        raise ValueError(f"Refusing --split={split!r}: only 'va' (N4-Fixed-Val) is permitted.")
    return split


def parse_lambdas(raw: str) -> list[float]:
    vals = [float(tok) for tok in raw.replace(",", " ").split() if tok.strip()]
    if not vals:
        raise ValueError("At least one lambda value is required.")
    return vals


def load_captioner_from_ckpt(ckpt_path: Path, device: str) -> LoadedModel:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    backbone = str(ck["backbone_tag"])
    if backbone == "qwen25_05b":
        lm, tok, _ = load_qwen25_05b_backbone(device=device, verify=False, unfreeze_top_blocks=4)
    else:
        lm, tok, _ = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=2)
    kwargs: dict[str, Any] = {"d_vis": 384, "n_heads": 6, "enc_layers": 2, "pose_dim": 93}
    kwargs.update(ck.get("model_kwargs") or {})
    model = CausalPersonPrefixLM(lm, **kwargs).to(device)
    sd = model.state_dict()
    for k, v in ck["state_dict_trainable"].items():
        sd[k] = v.to(device)
    model.load_state_dict(sd)
    model.eval()
    return LoadedModel(ckpt_path.stem, model, tok, None)


@torch.no_grad()
def generate_beam_candidates(
    lm: LoadedModel,
    data: dict[str, Any],
    k: int,
    device: str,
    batch_size: int = 32,
) -> tuple[list[list[str]], np.ndarray, float]:
    """Generate `k` beam candidates per tube plus their LM `sequences_scores` `[N, k]`."""
    t, c, tr, co, p = data["t"], data["c"], data["tr"], data["co"], data["p"]
    n = t.shape[0]
    cands: list[list[str]] = []
    scores = np.zeros((n, k), dtype=np.float32)
    lm_dtype = lm.model.lm.get_input_embeddings().weight.dtype

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(0, n, batch_size):
        end = min(n, s + batch_size)
        xt, xc, xtr, xco, xp = (
            torch.from_numpy(np.ascontiguousarray(a[s:end]).astype(np.float32)).to(device)
            for a in (t, c, tr, co, p)
        )
        pref, _ = lm.model.encode_prefix(xt, xc, xtr, xco, xp)
        bsz, plen, _ = pref.shape
        pref_mask = torch.ones((bsz, plen), device=device, dtype=torch.long)
        out = lm.model.lm.generate(
            inputs_embeds=pref.to(lm_dtype),
            attention_mask=pref_mask,
            num_beams=k,
            num_return_sequences=k,
            max_new_tokens=32,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=lm.tok.pad_token_id,
            eos_token_id=lm.tok.eos_token_id,
        )
        seq_scores = out.sequences_scores.detach().float().cpu().numpy().reshape(bsz, k)
        scores[s:end] = seq_scores
        decoded = lm.tok.batch_decode(out.sequences, skip_special_tokens=True)
        for i in range(bsz):
            cands.append([postprocess_caption(decoded[i * k + j]) for j in range(k)])
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    ms_per_person = (time.perf_counter() - t0) * 1000.0 / max(1, n)
    return cands, scores, ms_per_person


@torch.no_grad()
def score_candidates(
    cands: list[list[str]],
    data: dict[str, Any],
    scorer_ckpt: Path,
    device: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, Any]]:
    """Compute `[N, k]` grounding cosine scores for trained `GroundingScorer` and zero-shot CLIP."""
    n = len(cands)
    clip_dtype = torch.float16 if device.startswith("cuda") else torch.float32
    text_encoder = FrozenClipTextEncoder.from_pretrained(device=device, dtype=clip_dtype, verify=True)
    prov = {"clip_text_encoder": text_encoder.describe()}

    sc_ck = torch.load(scorer_ckpt, map_location="cpu", weights_only=False)
    scorer = GroundingScorer(**sc_ck["config"]).to(device)
    scorer.load_state_dict(sc_ck["state_dict"])
    scorer.eval()
    w_vis = load_clip_visual_projection(device=device)

    # Encode unique candidate texts once with frozen CLIP text tower
    unique_texts = list(dict.fromkeys(txt for row in cands for txt in row))
    text_to_idx = {txt: i for i, txt in enumerate(unique_texts)}
    cand_idx = np.array([[text_to_idx[txt] for txt in row] for row in cands], dtype=np.int64)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    uniq_clip = text_encoder.encode(unique_texts, batch_size=256).to(device)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    ms_text = (time.perf_counter() - t0) * 1000.0 / max(1, n)

    # (a) Trained GroundingScorer
    t1 = time.perf_counter()
    uniq_sc_txt = scorer.embed_text(uniq_clip)
    xt = torch.from_numpy(np.ascontiguousarray(data["t"]).astype(np.float32)).to(device)
    xp = torch.from_numpy(np.ascontiguousarray(data["p"]).astype(np.float32)).to(device)
    xco = torch.from_numpy(np.ascontiguousarray(data["co"]).astype(np.float32)).to(device)
    v_sc = scorer.embed_visual(xt, xp, xco)
    cand_idx_t = torch.from_numpy(cand_idx).to(device)
    t_sc = uniq_sc_txt[cand_idx_t]  # [N, k, d]
    cos_trained = (v_sc.unsqueeze(1) * t_sc).sum(dim=-1).float().cpu().numpy()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    ms_trained_head = (time.perf_counter() - t1) * 1000.0 / max(1, n)

    # (b) Zero-shot CLIP cosine (raw tight mean @ visual_projection.T vs text_embeds)
    t2 = time.perf_counter()
    uniq_zs_txt = F.normalize(uniq_clip.float(), p=2, dim=-1)
    t_raw_mean = torch.from_numpy(np.ascontiguousarray(data["t_raw"].astype(np.float32).mean(axis=1))).to(device)
    v_zs = F.normalize(t_raw_mean @ w_vis.T, p=2, dim=-1)
    t_zs = uniq_zs_txt[cand_idx_t]  # [N, k, 768]
    cos_zs = (v_zs.unsqueeze(1) * t_zs).sum(dim=-1).float().cpu().numpy()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    ms_zs_head = (time.perf_counter() - t2) * 1000.0 / max(1, n)

    timing = {
        "ms_per_person_clip_text_enc": round(ms_text, 3),
        "ms_per_person_trained_head": round(ms_trained_head, 3),
        "ms_per_person_trained_total_score": round(ms_text + ms_trained_head, 3),
        "ms_per_person_zeroshot_head": round(ms_zs_head, 3),
        "ms_per_person_zeroshot_total_score": round(ms_text + ms_zs_head, 3),
    }
    return cos_trained.astype(np.float32), cos_zs.astype(np.float32), timing, prov


def pick_predictions(cands: list[list[str]], lm_scores: np.ndarray, cos: np.ndarray, lam: float) -> list[str]:
    picks = np.argmax(lm_scores + lam * cos, axis=1)
    return [cands[i][int(picks[i])] for i in range(len(cands))]


def subset_split(data: dict[str, Any], idx: np.ndarray) -> dict[str, Any]:
    ix = [int(i) for i in idx]
    return {
        "caps": [data["caps"][i] for i in ix],
        "coco_names": [data["coco_names"][i] for i in ix],
        "domains": [data["domains"][i] for i in ix],
        "tube_ids": [data["tube_ids"][i] for i in ix],
    }


def crossfit_rerank(
    cands: list[list[str]],
    lm_scores: np.ndarray,
    cos: np.ndarray,
    data: dict[str, Any],
    folds: np.ndarray,
    lambdas: list[float],
    scorers: list[Any],
    ms_total: float,
) -> dict[str, Any]:
    """Select `lambda` per fold on the opposite fold using `METEOR - 0.1 * halluc_caption_pct`."""
    per_fold_crit: dict[int, dict[float, float]] = {0: {}, 1: {}}
    for f in (0, 1):
        idx = np.where(folds == f)[0]
        sub_data = subset_split(data, idx)
        sub_cands = [cands[int(i)] for i in idx]
        sub_lm = lm_scores[idx]
        sub_cos = cos[idx]
        for lam in lambdas:
            preds_f = pick_predictions(sub_cands, sub_lm, sub_cos, lam)
            rep_f = full_report(preds_f, sub_data, scorers, ms=ms_total)
            crit = float(rep_f["METEOR"]) - 0.1 * float(rep_f["halluc_caption_pct"])
            per_fold_crit[f][lam] = round(crit, 4)

    chosen = crossfit_pick(per_fold_crit)
    cf_preds: list[str] = []
    for i in range(len(cands)):
        lam = chosen[int(folds[i])]
        best_j = int(np.argmax(lm_scores[i] + lam * cos[i]))
        cf_preds.append(cands[i][best_j])

    full_rep = full_report(cf_preds, data, scorers, ms=ms_total)
    return {
        "preds": cf_preds,
        "report": full_rep,
        "chosen_lambda_per_fold": {str(k): v for k, v in chosen.items()},
        "per_fold_criterion": {str(f): {str(lam): val for lam, val in tbl.items()} for f, tbl in per_fold_crit.items()},
    }


def diagnostic_lambda_grid(
    cands: list[list[str]],
    lm_scores: np.ndarray,
    cos: np.ndarray,
    data: dict[str, Any],
    lambdas: list[float],
    scorers: list[Any],
    ms_total: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lam in lambdas:
        preds = pick_predictions(cands, lm_scores, cos, lam)
        rep = full_report(preds, data, scorers, ms=ms_total)
        crit = round(float(rep["METEOR"]) - 0.1 * float(rep["halluc_caption_pct"]), 4)
        rows.append({"lambda": lam, "criterion": crit, **rep})
    return rows


def write_markdown_report(path: Path, report: dict[str, Any]) -> None:
    s = report["methods"]
    rows = [
        ("v5 standard (beam 2)", s["v5_standard_beam2"]),
        (f"beam-{report['k']} top-1 (lambda=0)", s["beam_k_top1"]),
        ("rerank zero-shot CLIP (2-fold cross-fit)", s["rerank_zero_shot_clip"]),
        ("rerank trained GroundingScorer (2-fold cross-fit)", s["rerank_trained_scorer"]),
    ]
    lines = [
        f"# Rerank Evaluation Report (`{report['tag']}`, N4-Fixed-Val)",
        "",
        f"- Checkpoint: `{report['ckpt']}` | Scorer: `{report['scorer']}` | `k={report['k']}`",
        (
            f"- Timing (ms/person): beam-2={report['timing_ms']['ms_per_person_standard_beam2']:.2f}, "
            f"beam-{report['k']} gen={report['timing_ms']['ms_per_person_cand_gen']:.2f}, "
            f"CLIP text+trained score={report['timing_ms']['ms_per_person_trained_total_score']:.2f}, "
            f"CLIP text+zero-shot score={report['timing_ms']['ms_per_person_zeroshot_total_score']:.2f}"
        ),
        (
            f"- Cross-fit chosen lambda (fold 0 / fold 1): "
            f"zero-shot CLIP = `{report['crossfit']['zero_shot_clip']['chosen_lambda_per_fold']}`, "
            f"trained scorer = `{report['crossfit']['trained_scorer']['chosen_lambda_per_fold']}`"
        ),
        "",
        "## N4-Fixed-Val Results",
        "",
        "| Method | BLEU-4 | METEOR | ROUGE-L | CIDEr | gapM | Halluc (%) | Defect (%) | ms/person |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in rows:
        lines.append(
            f"| {name} | {r['Bleu_4']:.2f} | {r['METEOR']:.2f} | {r['ROUGE_L']:.2f} | {r['CIDEr']:.2f} | "
            f"{r['gap_METEOR']:+.2f} | {r['halluc_caption_pct']:.2f} | {r['defect_pct']:.2f} | {r['ms_per_person_batched']:.2f} |"
        )
    lines.extend([
        "",
        "## Diagnostic Lambda Grid on Full N4-Fixed-Val (diagnostic, not used for selection)",
        "",
        "### Trained GroundingScorer (diagnostic, not used for selection)",
        "",
        "| lambda | METEOR | CIDEr | gapM | Halluc (%) | Criterion (M - 0.1*Halluc) |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for row in report["diagnostic_all_val_not_used_for_selection"]["trained_scorer"]:
        lines.append(
            f"| {row['lambda']} | {row['METEOR']:.2f} | {row['CIDEr']:.2f} | {row['gap_METEOR']:+.2f} | "
            f"{row['halluc_caption_pct']:.2f} | {row['criterion']:.4f} |"
        )
    lines.extend([
        "",
        "### Zero-shot CLIP (diagnostic, not used for selection)",
        "",
        "| lambda | METEOR | CIDEr | gapM | Halluc (%) | Criterion (M - 0.1*Halluc) |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for row in report["diagnostic_all_val_not_used_for_selection"]["zero_shot_clip"]:
        lines.append(
            f"| {row['lambda']} | {row['METEOR']:.2f} | {row['CIDEr']:.2f} | {row['gap_METEOR']:+.2f} | "
            f"{row['halluc_caption_pct']:.2f} | {row['criterion']:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--scorer", type=Path, default=DEFAULT_SCORER)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--lambdas", type=str, default="0 0.25 0.5 1 2 4 8")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--tag", type=str, default="v5_distilgpt2_s102")
    ap.add_argument("--split", type=str, default="va", help="Must be 'va' (Locked-Test is refused).")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    validate_split(args.split)
    lambdas = parse_lambdas(args.lambdas)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_start = time.monotonic()

    va = load_split("va")
    folds = np.array([fold_of(tid) for tid in va["tube_ids"]], dtype=np.int64)
    log(f"Loaded N4-Fixed-Val: {len(va['caps'])} tubes (fold0={(folds == 0).sum()}, fold1={(folds == 1).sum()})")

    lm = load_captioner_from_ckpt(args.ckpt, device)
    std_preds, ms_std = generate(lm, va["t"], va["c"], va["tr"], va["co"], va["p"], device, batch_size=64)
    cands, lm_scores, ms_gen = generate_beam_candidates(lm, va, args.k, device, batch_size=32)
    free(lm)
    log(f"Generated standard beam-2 ({ms_std:.2f} ms/p) and beam-{args.k} candidates ({ms_gen:.2f} ms/p)")

    cos_trained, cos_zs, score_timing, prov = score_candidates(cands, va, args.scorer, device)
    log(f"Scored {len(cands)}x{args.k} candidates: {score_timing}")

    scorers = _scorers()
    rep_std = full_report(std_preds, va, scorers, ms=ms_std)
    top1_preds = pick_predictions(cands, lm_scores, cos_trained, lam=0.0)
    rep_top1 = full_report(top1_preds, va, scorers, ms=ms_gen)

    ms_zs_total = ms_gen + score_timing["ms_per_person_zeroshot_total_score"]
    ms_tr_total = ms_gen + score_timing["ms_per_person_trained_total_score"]
    cf_zs = crossfit_rerank(cands, lm_scores, cos_zs, va, folds, lambdas, scorers, ms_zs_total)
    cf_tr = crossfit_rerank(cands, lm_scores, cos_trained, va, folds, lambdas, scorers, ms_tr_total)

    diag_zs = diagnostic_lambda_grid(cands, lm_scores, cos_zs, va, lambdas, scorers, ms_zs_total)
    diag_tr = diagnostic_lambda_grid(cands, lm_scores, cos_trained, va, lambdas, scorers, ms_tr_total)

    report: dict[str, Any] = {
        "tag": args.tag,
        "split": "va",
        "ckpt": str(args.ckpt),
        "scorer": str(args.scorer),
        "k": args.k,
        "lambdas": lambdas,
        "timing_ms": {
            "ms_per_person_standard_beam2": round(ms_std, 3),
            "ms_per_person_cand_gen": round(ms_gen, 3),
            **score_timing,
        },
        "methods": {
            "v5_standard_beam2": rep_std,
            "beam_k_top1": rep_top1,
            "rerank_zero_shot_clip": cf_zs["report"],
            "rerank_trained_scorer": cf_tr["report"],
        },
        "crossfit": {
            "zero_shot_clip": {
                "chosen_lambda_per_fold": cf_zs["chosen_lambda_per_fold"],
                "per_fold_criterion": cf_zs["per_fold_criterion"],
            },
            "trained_scorer": {
                "chosen_lambda_per_fold": cf_tr["chosen_lambda_per_fold"],
                "per_fold_criterion": cf_tr["per_fold_criterion"],
            },
        },
        "diagnostic_all_val_not_used_for_selection": {
            "note": "diagnostic, not used for selection",
            "zero_shot_clip": diag_zs,
            "trained_scorer": diag_tr,
        },
        "provenance": prov,
        "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
    }

    preds_out: dict[str, Any] = {
        "tag": args.tag,
        "split": "va",
        "tube_ids": va["tube_ids"],
        "refs": va["caps"],
        "v5_standard_beam2": std_preds,
        "beam_k_top1": top1_preds,
        "rerank_zero_shot_clip": cf_zs["preds"],
        "rerank_trained_scorer": cf_tr["preds"],
    }

    base = args.out_dir / f"RERANK_{args.tag}"
    base.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(base.with_suffix(".md"), report)
    (args.out_dir / f"RERANK_{args.tag}_PREDS.json").write_text(
        json.dumps(preds_out, ensure_ascii=False), encoding="utf-8"
    )
    log(f"Saved rerank report and predictions -> {args.out_dir} ({report['elapsed_min']} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
