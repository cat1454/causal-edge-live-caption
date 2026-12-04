"""E3: train C1 (causal temporal encoder + caption decoder) on frozen CLIP features of ActivityNet Captions.

Losses: caption cross-entropy (label smoothing, word dropout on decoder inputs) + grounding margin on the
decoder's length-normalised NLL (own window vs an in-batch negative: hardest CLIP-similar window with a different
caption, or a random one). Selection on dev only (split v4, 500 videos): Live Score METEOR of live predictions,
kept only when the dev NLL gap (shuffled window minus own window) exceeds `--min-nll-gap`.

E5 (`--prefix-len > 0`): the decoder also sees one reference of the previous segment (teacher forcing), dropped
with probability `--prefix-drop`. The margin negative keeps the own prefix and swaps only the visual memory. Dev
reports the NLL gap and Live Score both with the prefix (live: the model's own previous sentence; used for
selection) and without it (`noprefix_*`).

  python -m scripts.train_pt_c1 --features-dir <npz dir> --out-dir output/pt_c1/<run>
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from online_lvc_pt.c1_data import (
    FeatureBank,
    Sample,
    build_samples,
    lattice_elapsed,
    window_features,
)
from online_lvc_pt.c1_infer import live_predictions, pad_prefixes, pad_windows
from online_lvc_pt.c1_losses import grounding_margin, pick_negatives, word_dropout
from online_lvc_pt.c1_model import C1Captioner, C1Config
from online_lvc_v2.bpe import PureBPETokenizer
from scripts.lvc_grounding_gap import shuffle_predictions
from scripts.lvc_live_score import evaluate as live_score
from scripts.run_logger import RunLogger, safe_config, start_run

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "data/stream_activitynet/annotations/train.json"
SPLIT = ROOT / "output/split_v4/split_v4.json"


@dataclass
class Data:
    bank: FeatureBank
    train: list[Sample]
    dev: list[Sample]
    dev_ann: dict[str, dict]
    bpe: PureBPETokenizer
    tok_cache: dict[str, list[int]]


def _ids(args: argparse.Namespace, name: str) -> list[str]:
    path = getattr(args, f"{name}_ids_file")
    if path:
        return [x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    return list(json.loads(Path(args.split_json).read_text(encoding="utf-8"))["activitynet"][name])


def prepare_data(args: argparse.Namespace, out_dir: Path) -> Data:
    ann = {}
    for p in args.ann:
        ann.update(json.loads(Path(p).read_text(encoding="utf-8")))
    train_ids, dev_ids = _ids(args, "train"), _ids(args, "dev")
    if set(train_ids) & set(dev_ids):
        raise ValueError("train and dev video ids overlap")
    bank = FeatureBank.from_dir(Path(args.features_dir), sorted(set(train_ids) | set(dev_ids)))
    train = [s for s in build_samples(ann, train_ids) if s.vid in bank]
    dev = [s for s in build_samples(ann, dev_ids) if s.vid in bank]
    bpe = PureBPETokenizer.fit([c for v in train_ids if v in ann for c in ann[v]["sentences"]],
                               vocab_size=args.vocab_size)
    bpe.save(out_dir / "pure_bpe_vocab.json")
    dev_ann = {v: ann[v] for v in dev_ids if v in ann and v in bank}
    (out_dir / "dev_gt.json").write_text(json.dumps(dev_ann), encoding="utf-8")
    print(f"[C1] train {len(train)} points / {len({s.vid for s in train})} videos, dev {len(dev)} points / "
          f"{len(dev_ann)} videos, bpe {len(bpe)}", flush=True)
    return Data(bank, train, dev, dev_ann, bpe, {})


def _tokens(data: Data, sentence: str, max_len: int) -> list[int]:
    if sentence not in data.tok_cache:
        data.tok_cache[sentence] = data.bpe.encode(sentence, max_len=max_len)
    return data.tok_cache[sentence]


def _prefix_tokens(data: Data, samples: list[Sample], args: argparse.Namespace, rng: random.Random, drop: float
                   ) -> list[list[int]]:
    """One previous-segment reference per sample, or [] (first segment, no previous event, or dropped). The rng
    is consumed the same way for every `drop`, so with/without-prefix batches pick the same target captions."""
    out = []
    for s in samples:
        if not s.prev_refs:
            out.append([])
            continue
        coin, prev = rng.random(), rng.choice(s.prev_refs)
        out.append([] if coin < drop else _tokens(data, prev, args.max_len))
    return out


def make_batch(data: Data, samples: list[Sample], args: argparse.Namespace, rng: random.Random, device: str,
               prefix_drop: float | None = None) -> dict[str, object]:
    """`prefix_drop` overrides `args.prefix_drop` (dev: 0 = always the previous reference, 1 = never)."""
    wins = [window_features(data.bank, s.vid, s.seg_end, args.window_sec) for s in samples]
    feats, ages, mask = pad_windows(wins, device)
    caps = [rng.choice(s.refs) for s in samples]
    toks = [_tokens(data, c, args.max_len) for c in caps]
    tmax = max(len(t) for t in toks)
    tok = torch.tensor([t + [0] * (tmax - len(t)) for t in toks], dtype=torch.long, device=device)
    pooled = torch.tensor(np.stack([w[0].mean(0) for w in wins]), device=device)
    elapsed = torch.tensor([lattice_elapsed(s.seg_end) for s in samples], dtype=torch.float32, device=device)
    batch = {"feats": feats, "ages": ages, "mask": mask, "elapsed": elapsed, "tok": tok, "caps": caps,
             "vids": [s.vid for s in samples], "pooled": pooled}
    if args.prefix_len > 0:
        drop = args.prefix_drop if prefix_drop is None else prefix_drop
        prefixes = _prefix_tokens(data, samples, args, rng, drop)
        batch["prefix"] = pad_prefixes(prefixes, args.prefix_len, device)
        # diagnostic: share of samples whose prefix IS the target (copy shortcut inside long events)
        batch["prefix_copy"] = sum(bool(p) and p == t for p, t in zip(prefixes, toks)) / len(samples)
    return batch


def decoder_memory(model: C1Captioner, batch: dict, mem: torch.Tensor, rows: torch.Tensor | None = None
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """Visual memory of `rows` (default: own rows) plus, for prefix models, each sample's OWN prefix."""
    vis, mask = (mem, batch["mask"]) if rows is None else (mem[rows], batch["mask"][rows])
    if "prefix" not in batch:
        return vis, mask
    return model.attach_prefix(vis, mask, batch["prefix"])


def train_step(model: C1Captioner, batch: dict, args: argparse.Namespace, gen: torch.Generator,
               amp: torch.dtype | None) -> tuple[torch.Tensor, dict[str, float]]:
    with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
        mem = model.encode(batch["feats"], batch["ages"], batch["mask"], batch["elapsed"])
        own, own_mask = decoder_memory(model, batch, mem)
        tok = batch["tok"]
        tok_in = word_dropout(tok, args.word_dropout, unk_id=3, generator=gen)
        nll_tok = model.token_nll(tok, own, own_mask, tokens_in=tok_in, label_smoothing=args.label_smoothing)
        ce = nll_tok.sum() / (tok[:, 1:] != 0).sum().clamp(min=1)
        loss, stats = ce, {"ce": float(ce.detach())}
        if "prefix_copy" in batch:
            stats["prefix_copy"] = batch["prefix_copy"]
        if args.margin_weight > 0:
            neg = pick_negatives(batch["pooled"], batch["caps"], batch["vids"], args.hard_fraction,
                                 jaccard_max=args.neg_jaccard_max, generator=gen).to(tok.device)
            pos = model.sequence_nll(tok, own, own_mask)
            negn = model.sequence_nll(tok, *decoder_memory(model, batch, mem, neg))
            gm = grounding_margin(pos, negn, args.margin)
            loss = loss + args.margin_weight * gm
            stats.update(margin=float(gm.detach()), nll_gap=float((negn - pos).mean().detach()))
    return loss, stats


@torch.no_grad()
def dev_nll_gap(model: C1Captioner, data: Data, args: argparse.Namespace, device: str, amp,
                prefix_drop: float = 0.0) -> float:
    """Teacher-forced NLL(caption | shuffled window) - NLL(caption | own window) on a fixed dev subset. Prefix
    models keep each sample's own prefix (`prefix_drop` 0 = previous reference always shown, 1 = never)."""
    model.eval()
    rng = random.Random(0)
    pts = random.Random(1).sample(data.dev, min(len(data.dev), args.gap_samples))
    gaps = []
    for i in range(0, len(pts), args.batch_size):
        b = make_batch(data, pts[i:i + args.batch_size], args, rng, device, prefix_drop=prefix_drop)
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
            mem = model.encode(b["feats"], b["ages"], b["mask"], b["elapsed"])
            roll = torch.roll(torch.arange(len(pts[i:i + args.batch_size]), device=device), 1)
            pos = model.sequence_nll(b["tok"], *decoder_memory(model, b, mem))
            neg = model.sequence_nll(b["tok"], *decoder_memory(model, b, mem, roll))
        gaps.append((neg - pos).float().cpu())
    return float(torch.cat(gaps).mean())


def dev_live_score(model: C1Captioner, data: Data, args: argparse.Namespace, out_dir: Path, device: str, amp,
                   use_prefix: bool = True) -> dict[str, float]:
    durations = {v: float(a["duration"]) for v, a in data.dev_ann.items()}
    preds = live_predictions(model, data.bank, durations, data.bpe, args.window_sec, device, amp_dtype=amp,
                             use_prefix=use_prefix)
    sub = {"version": "VERSION 1.0", "external_data": {"used": False}, "results": preds}
    tag = "" if use_prefix else "_noprefix"
    pred_path, shuf_path = out_dir / f"dev_pred{tag}.json", out_dir / f"dev_pred{tag}_shuffled.json"
    pred_path.write_text(json.dumps(sub), encoding="utf-8")
    shuf_path.write_text(json.dumps(shuffle_predictions(sub)), encoding="utf-8")
    own = live_score(pred_path, [out_dir / "dev_gt.json"])["summary_x100"]["LS"]
    shuf = live_score(shuf_path, [out_dir / "dev_gt.json"])["summary_x100"]["LS"]
    sents = [s["sentence"] for segs in preds.values() for s in segs]
    return {"ls_bleu1": own["Bleu_4"], "ls_meteor": own["METEOR"], "ls_rougel": own["ROUGE_L"],
            "gap_meteor": round(own["METEOR"] - shuf["METEOR"], 3),
            "gap_rougel": round(own["ROUGE_L"] - shuf["ROUGE_L"], 3),
            "uniq_ratio": round(len(set(sents)) / max(1, len(sents)), 4)}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ann", nargs="+", default=[str(ANN)])
    ap.add_argument("--split-json", default=str(SPLIT))
    ap.add_argument("--train-ids-file", default=None)
    ap.add_argument("--dev-ids-file", default=None)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--window-sec", type=float, default=32.0)
    ap.add_argument("--max-len", type=int, default=40)
    ap.add_argument("--vocab-size", type=int, default=3072)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--enc-layers", type=int, default=4)
    ap.add_argument("--dec-layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--word-dropout", type=float, default=0.2)
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--margin-weight", type=float, default=1.0)
    ap.add_argument("--hard-fraction", type=float, default=0.5)
    ap.add_argument("--neg-jaccard-max", type=float, default=0.3)
    ap.add_argument("--prefix-len", type=int, default=0, help="E5: previous-caption tokens shown (0 = off)")
    ap.add_argument("--prefix-drop", type=float, default=0.5, help="E5: probability of hiding the prefix")
    ap.add_argument("--min-nll-gap", type=float, default=0.05)
    ap.add_argument("--min-uniq", type=float, default=0.05)
    ap.add_argument("--gap-samples", type=int, default=4096)
    ap.add_argument("--steps-per-epoch", type=int, default=0, help="0 = one pass over the train points")
    ap.add_argument("--seed", type=int, default=20261202)
    return ap


def _amp_dtype() -> torch.dtype | None:
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    return torch.bfloat16 if major >= 8 else torch.float16  # T4 (sm75) has no hardware BF16


def _lr_factor(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def run_epoch(model, opt, scaler, data, args, rng, gen, device, amp, step0: int, total: int) -> tuple[int, dict]:
    model.train()
    n_steps = args.steps_per_epoch or max(1, len(data.train) // args.batch_size)
    order = rng.sample(range(len(data.train)), len(data.train))
    agg: dict[str, float] = {}
    step = step0
    for k in range(n_steps):
        idx = [order[(k * args.batch_size + j) % len(order)] for j in range(args.batch_size)]
        batch = make_batch(data, [data.train[i] for i in idx], args, rng, device)
        for g in opt.param_groups:
            g["lr"] = args.lr * _lr_factor(step, total, args.warmup_steps)
        loss, stats = train_step(model, batch, args, gen, amp)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        for key, v in stats.items():
            agg[key] = agg.get(key, 0.0) + v / n_steps
        step += 1
    return step, agg


def _save(path: Path, model: C1Captioner, extra: dict) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"format": "pbl6-pt-c1-v1", "config": model.cfg.to_dict(), "model": model.state_dict(), **extra}, tmp)
    tmp.replace(path)


def eligible(row: dict, args: argparse.Namespace) -> bool:
    """Selectable only if grounded on dev, both teacher-forced and in the live captions, and not collapsed."""
    return row["dev_nll_gap"] >= args.min_nll_gap and row["gap_meteor"] > 0 and row["uniq_ratio"] >= args.min_uniq


def train(args: argparse.Namespace) -> dict:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = _amp_dtype()
    data = prepare_data(args, out_dir)
    cfg = C1Config(feat_dim=data.bank.dim, d_model=args.d_model, enc_layers=args.enc_layers,
                   dec_layers=args.dec_layers, dropout=args.dropout, vocab_size=len(data.bpe), max_len=args.max_len,
                   prefix_len=args.prefix_len)
    model = C1Captioner(cfg).to(device)
    (out_dir / "best.pt").unlink(missing_ok=True)  # never score a stale best.pt from an earlier run
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=amp == torch.float16)
    logger: RunLogger = start_run(project="pbl6-live-caption", name=out_dir.name, group="pt-c1",
                                  config=safe_config(vars(args)), run_dir=out_dir)
    rng, gen = random.Random(args.seed), torch.Generator().manual_seed(args.seed)
    steps = args.steps_per_epoch or max(1, len(data.train) // args.batch_size)
    total, step, history, best = steps * args.epochs, 0, [], None
    init = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        step, tr = run_epoch(model, opt, scaler, data, args, rng, gen, device, amp, step, total)
        row = {"epoch": epoch, "step": step, **{f"train_{k}": round(v, 4) for k, v in tr.items()},
               "dev_nll_gap": round(dev_nll_gap(model, data, args, device, amp), 4),
               **dev_live_score(model, data, args, out_dir, device, amp), "epoch_min": round((time.monotonic() - t0) / 60, 2)}
        if args.prefix_len > 0:
            row["dev_nll_gap_noprefix"] = round(dev_nll_gap(model, data, args, device, amp, prefix_drop=1.0), 4)
            nop = dev_live_score(model, data, args, out_dir, device, amp, use_prefix=False)
            row.update({f"noprefix_{k}": v for k, v in nop.items()})
        row["eligible"] = eligible(row, args)
        row["is_best"] = row["eligible"] and (best is None or row["ls_meteor"] > best["ls_meteor"])
        history.append(row)
        (out_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        meta = {"epoch": epoch, "row": row, "train_args": safe_config(vars(args))}
        _save(out_dir / "last.pt", model, meta)
        if row["is_best"]:
            best = row
            _save(out_dir / "best.pt", model, meta)
        logger.log_epoch(row, history=history)
        print(f"[C1] ep {epoch}: {json.dumps(row)}", flush=True)
    delta = {k: float((v.float() - init[k].float()).norm()) for k, v in model.state_dict().items()
             if v.is_floating_point()}
    if best is None:
        print("[C1] WARNING: no epoch met the dev grounding gates; best.pt was not written", flush=True)
    result = {"best": best, "no_eligible_epoch": best is None, "history": history, "weight_delta_encoder": sum(v for k, v in delta.items() if k.startswith("encoder")),
              "weight_delta_decoder": sum(v for k, v in delta.items() if k.startswith("decoder")),
              "config": cfg.to_dict(), "args": safe_config(vars(args))}
    (out_dir / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    logger.finish("finished", {"best_epoch": best and best["epoch"]})
    return result


def main(argv: list[str] | None = None) -> int:
    train(build_arg_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
