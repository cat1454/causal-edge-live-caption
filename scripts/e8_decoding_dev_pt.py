"""E8: evaluate decoding-only fixes for non-prefix C1 on dev only (500 videos).

Compares 5 decoding variants on the checkpoint's dev split (`<ckpt dir>/dev_gt.json`) without retraining and
without touching test data. Saves the train-only vocabulary (with size and sha256), per-variant predictions,
`E8_DEV_REPORT.json`, and `E8_DEV_REPORT.md`.

  python -m scripts.e8_decoding_dev_pt --ckpt output/pt_c1/main_s22/best.pt --features-dir <npz dir> --out-dir output/pt_e8
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from online_lvc_pt.c1_data import FeatureBank
from online_lvc_pt.c1_decoding import (
    DecodingConfig,
    VocabConstraint,
    build_train_vocab,
    live_predictions_decoded,
    save_train_vocab,
)
from online_lvc_pt.c1_infer import DEFAULT_BATCH
from online_lvc_pt.c1_model import C1Captioner
from online_lvc_v2.bpe import (
    PureBPETokenizer,
    _pretokenize_words,
    normalize_caption_text,
)
from scripts.eval_pt_c1_test import load_c1
from scripts.lvc_grounding_gap import paired_gap, shuffle_predictions
from scripts.lvc_live_score import evaluate as live_score
from scripts.train_pt_c1 import _amp_dtype

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = ROOT / "output/pt_c1/main_s22/best.pt"
DEFAULT_OUT = ROOT / "output/pt_e8"
DEFAULT_ANN = ROOT / "data/stream_activitynet/annotations/train.json"
DEFAULT_SPLIT = ROOT / "output/split_v4/split_v4.json"

DECISION_RULE = (
    "Accept a variant if dev LS-METEOR >= greedy LS-METEOR, dev gap METEOR >= greedy gap METEOR - 0.2, "
    "and invented-word rate < greedy invented-word rate. Among accepted variants choose the highest "
    "LS-METEOR (ties broken by lower ms/emission); if none is accepted, keep greedy."
)

_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def has_invented_piece(sentence: str, train_vocab: set[bytes]) -> bool:
    """True if at least one `_pretokenize_words` piece of `sentence` is absent from `train_vocab`."""
    return any(piece not in train_vocab for piece in _pretokenize_words(sentence))


def has_repeated_word_trigram(sentence: str) -> bool:
    """True if `sentence` repeats any word trigram."""
    words = _WORD_RE.findall(normalize_caption_text(sentence))
    if len(words) < 4:
        return False
    seen: set[tuple[str, str, str]] = set()
    for i in range(len(words) - 2):
        tri = (words[i], words[i + 1], words[i + 2])
        if tri in seen:
            return True
        seen.add(tri)
    return False


def caption_diagnostics(
    preds: dict[str, list[dict[str, object]]], train_vocab: set[bytes]
) -> dict[str, float]:
    """Compute uniqueness, invented-word rate, repeated word-trigram rate, and consecutive flicker."""
    sents = [str(seg["sentence"]) for segs in preds.values() for seg in segs]
    n_sents = max(1, len(sents))
    changes, pairs = 0, 0
    for segs in preds.values():
        for i in range(len(segs) - 1):
            pairs += 1
            if segs[i]["sentence"] != segs[i + 1]["sentence"]:
                changes += 1
    return {
        "n_emissions": len(sents),
        "uniq_ratio": round(len(set(sents)) / n_sents, 4),
        "invented_word_rate": round(sum(has_invented_piece(s, train_vocab) for s in sents) / n_sents, 4),
        "repeated_trigram_rate": round(sum(has_repeated_word_trigram(s) for s in sents) / n_sents, 4),
        "flicker": round(changes / max(1, pairs), 4),
    }


def build_variants(constraint: VocabConstraint, length_penalty: float = 1.0) -> dict[str, DecodingConfig]:
    """Return the 5 pre-declared E8 decoding variants in evaluation order."""
    return {
        "greedy": DecodingConfig(),
        "greedy+vocab": DecodingConfig(constraint=constraint),
        "greedy+norepeat3": DecodingConfig(no_repeat=3),
        "greedy+vocab+norepeat3": DecodingConfig(constraint=constraint, no_repeat=3),
        "beam3+vocab+norepeat3": DecodingConfig(
            beam=3, length_penalty=length_penalty, constraint=constraint, no_repeat=3
        ),
    }


def check_greedy_sanity(greedy_res: dict[str, object], stored_row: dict[str, object] | None) -> dict[str, object]:
    """Verify greedy dev LS-METEOR and gap METEOR match the checkpoint's stored dev row within 0.05."""
    if not stored_row or "ls_meteor" not in stored_row or "gap_meteor" not in stored_row:
        return {"ok": False, "warning": "checkpoint payload['row'] missing ls_meteor or gap_meteor"}
    exp_ls = float(stored_row["ls_meteor"])
    exp_gap = float(stored_row["gap_meteor"])
    obs_ls = float(greedy_res["ls_meteor"])
    obs_gap = float(greedy_res["gap_meteor"])
    diff_ls = round(abs(obs_ls - exp_ls), 4)
    diff_gap = round(abs(obs_gap - exp_gap), 4)
    ok = diff_ls <= 0.05 and diff_gap <= 0.05
    return {
        "ok": ok,
        "expected": {"ls_meteor": exp_ls, "gap_meteor": exp_gap},
        "observed": {"ls_meteor": obs_ls, "gap_meteor": obs_gap},
        "diff": {"ls_meteor": diff_ls, "gap_meteor": diff_gap},
        "tolerance": 0.05,
    }


def select_variant(results: dict[str, dict[str, object]]) -> tuple[str, dict[str, bool]]:
    """Apply the pre-declared E8 decision rule against the `greedy` baseline."""
    base = results["greedy"]
    base_ls = float(base["ls_meteor"])
    base_gap = float(base["gap_meteor"])
    base_inv = float(base["invented_word_rate"])
    accepted: dict[str, bool] = {}
    for name, res in results.items():
        if name == "greedy":
            accepted[name] = False
            continue
        ok = (
            float(res["ls_meteor"]) >= base_ls - 1e-9
            and float(res["gap_meteor"]) >= base_gap - 0.2 - 1e-9
            and float(res["invented_word_rate"]) < base_inv - 1e-9
        )
        accepted[name] = ok
    passing = [name for name, ok in accepted.items() if ok]
    if not passing:
        return "greedy", accepted
    chosen = max(passing, key=lambda n: (float(results[n]["ls_meteor"]), -float(results[n]["ms_per_emission"])))
    return chosen, accepted


def evaluate_variant(
    name: str,
    cfg: DecodingConfig,
    model: C1Captioner,
    bank: FeatureBank,
    durations: dict[str, float],
    bpe: PureBPETokenizer,
    train_vocab: set[bytes],
    dev_gt_path: Path,
    out_dir: Path,
    window_sec: float,
    device: str,
    batch_size: int,
    amp_dtype: torch.dtype | None,
) -> dict[str, object]:
    """Decode dev videos under one variant, score LS + shuffled LS + paired gap, and collect diagnostics."""
    stats: dict[str, float] = {}
    preds = live_predictions_decoded(
        model, bank, durations, bpe, window_sec, device, cfg,
        amp_dtype=amp_dtype, batch=batch_size, stats=stats,
    )
    sub = {"version": "VERSION 1.0", "external_data": {"used": False}, "results": preds}
    tag = name.replace("+", "_")
    pred_path = out_dir / f"dev_pred_{tag}.json"
    shuf_path = out_dir / f"dev_pred_{tag}_shuffled.json"
    pred_path.write_text(json.dumps(sub), encoding="utf-8")
    shuf_path.write_text(json.dumps(shuffle_predictions(sub)), encoding="utf-8")
    own = live_score(pred_path, [dev_gt_path])
    shuf = live_score(shuf_path, [dev_gt_path])
    gap = paired_gap(own["per_video"], shuf["per_video"])["LS"]  # type: ignore[arg-type]
    diag = caption_diagnostics(preds, train_vocab)
    own_ls = own["summary_x100"]["LS"]  # type: ignore[index]
    shuf_ls = shuf["summary_x100"]["LS"]  # type: ignore[index]
    return {
        "LS": own_ls,
        "LS_shuffled": shuf_ls,
        "paired_gap": gap,
        "ls_bleu1": float(own_ls["Bleu_4"]),
        "ls_meteor": float(own_ls["METEOR"]),
        "ls_rougel": float(own_ls["ROUGE_L"]),
        "gap_bleu1": float(gap["Bleu_4"]["gap"]),
        "gap_meteor": float(gap["METEOR"]["gap"]),
        "gap_rougel": float(gap["ROUGE_L"]["gap"]),
        "uniq_ratio": diag["uniq_ratio"],
        "invented_word_rate": diag["invented_word_rate"],
        "repeated_trigram_rate": diag["repeated_trigram_rate"],
        "flicker": diag["flicker"],
        "constraint_fallbacks": int(stats.get("fallbacks", 0)),
        "ms_per_emission": round(float(stats.get("ms_per_emission", 0.0)), 3),
        "elapsed_sec": round(float(stats.get("elapsed_sec", 0.0)), 2),
        "n_emissions": int(diag["n_emissions"]),
    }


def format_markdown_report(report: dict[str, object]) -> str:
    """Render a concise Markdown summary table for `E8_DEV_REPORT.md`."""
    tv = report["train_vocab"]  # type: ignore[index]
    sanity = report["sanity_check"]  # type: ignore[index]
    variants = report["variants"]  # type: ignore[index]
    accepted = report["accepted"]  # type: ignore[index]
    lines = [
        "# E8 Dev Decoding Report (dev only — test not run)",
        "",
        f"- Checkpoint: `{report['ckpt']}` (epoch `{report['ckpt_epoch']}`, window `{report['window_sec']}s`)",
        f"- Dev videos: `{report['n_dev_videos']}`",
        f"- Train vocabulary: `{tv['size']}` pieces (`sha256={tv['sha256'][:16]}...`, saved to `{tv['path']}`)",
        f"- Greedy sanity check vs `payload['row']`: `ok={sanity['ok']}`",
        f"- Decision rule: {report['decision_rule']}",
        f"- **Chosen variant:** `{report['chosen_variant']}`",
        "",
        "| Variant | LS B1*/M/RL | Shuf B1*/M/RL | Gap B1*/M/RL | Gap M CI95 | Uniq | Inv % | Rep3 % | Flicker % | FB | ms/emit | Acc |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for name, res in variants.items():
        sh = res["LS_shuffled"]
        pg = res["paired_gap"]
        ci = pg["METEOR"]["ci95"]
        lines.append(
            f"| `{name}` | {res['ls_bleu1']:.2f}/{res['ls_meteor']:.2f}/{res['ls_rougel']:.2f} | "
            f"{sh['Bleu_4']:.2f}/{sh['METEOR']:.2f}/{sh['ROUGE_L']:.2f} | "
            f"{res['gap_bleu1']:.2f}/{res['gap_meteor']:.2f}/{res['gap_rougel']:.2f} | "
            f"[{ci[0]:.2f}, {ci[1]:.2f}] | {res['uniq_ratio']:.4f} | "
            f"{100.0 * res['invented_word_rate']:.2f}% | {100.0 * res['repeated_trigram_rate']:.2f}% | "
            f"{100.0 * res['flicker']:.2f}% | {res['constraint_fallbacks']} | {res['ms_per_emission']:.3f} | "
            f"{'yes' if accepted[name] else 'no'} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--features-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--ann", type=Path, default=DEFAULT_ANN)
    ap.add_argument("--split-json", type=Path, default=DEFAULT_SPLIT)
    ap.add_argument("--window-sec", type=float, default=None, help="default: checkpoint training window_sec")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--length-penalty", type=float, default=1.0)
    return ap


def _load_dev_bundle(
    args: argparse.Namespace,
) -> tuple[Path, dict[str, float], FeatureBank, set[bytes], dict[str, object]]:
    dev_gt_path = args.ckpt.parent / "dev_gt.json"
    dev_gt: dict[str, dict] = json.loads(dev_gt_path.read_text(encoding="utf-8"))
    split_train: list[str] = list(json.loads(args.split_json.read_text(encoding="utf-8"))["activitynet"]["train"])
    if set(split_train) & set(dev_gt):
        raise ValueError("train ids and dev_gt ids overlap")
    ann: dict[str, dict] = json.loads(args.ann.read_text(encoding="utf-8"))
    train_vocab = build_train_vocab(ann, split_train)
    vocab_meta = save_train_vocab(train_vocab, args.out_dir / "train_vocab.json")
    dev_ids = sorted(dev_gt)
    durations = {v: float(dev_gt[v]["duration"]) for v in dev_ids}
    bank = FeatureBank.from_dir(args.features_dir, dev_ids)
    return dev_gt_path, durations, bank, train_vocab, vocab_meta


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = _amp_dtype()
    model, bpe, payload = load_c1(args.ckpt, device)
    if model.cfg.prefix_len > 0:
        raise ValueError("E8 covers C1 without prefix only (got model.cfg.prefix_len > 0)")
    window_sec = args.window_sec or float(payload.get("train_args", {}).get("window_sec", 32.0))
    dev_gt_path, durations, bank, train_vocab, vocab_meta = _load_dev_bundle(args)
    variants = build_variants(VocabConstraint(bpe, train_vocab), length_penalty=args.length_penalty)
    results: dict[str, dict[str, object]] = {}
    for name, cfg in variants.items():
        print(f"[E8] evaluating {name} on {len(bank.feats)} dev videos...", flush=True)
        results[name] = evaluate_variant(
            name, cfg, model, bank, durations, bpe, train_vocab,
            dev_gt_path, args.out_dir, window_sec, device, args.batch_size, amp,
        )
        r = results[name]
        print(
            f"[E8] {name}: LS-M={r['ls_meteor']:.2f}, gap-M={r['gap_meteor']:.2f}, "
            f"inv={100.0 * float(r['invented_word_rate']):.2f}%, "
            f"rep3={100.0 * float(r['repeated_trigram_rate']):.2f}%, ms/emit={r['ms_per_emission']}",
            flush=True,
        )
    sanity = check_greedy_sanity(results["greedy"], payload.get("row"))
    if not sanity["ok"]:
        print(f"[E8] WARNING: greedy sanity check failed against checkpoint row: {sanity}", flush=True)
    chosen, accepted = select_variant(results)
    report: dict[str, object] = {
        "ckpt": str(args.ckpt), "ckpt_epoch": payload.get("epoch"), "window_sec": window_sec,
        "n_dev_videos": len(bank.feats), "train_vocab": vocab_meta, "decision_rule": DECISION_RULE,
        "sanity_check": sanity, "variants": results, "accepted": accepted, "chosen_variant": chosen,
    }
    (args.out_dir / "E8_DEV_REPORT.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (args.out_dir / "E8_DEV_REPORT.md").write_text(format_markdown_report(report), encoding="utf-8")
    print(f"[E8] chosen_variant={chosen}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
