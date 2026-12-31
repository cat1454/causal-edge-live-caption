"""Evaluate `FastGreedyGPT2Decoder` / `FastBeamGPT2Decoder` vs HF greedy / beam-2 on frozen `N4-Fixed-Val` (`va` only).

Compares quality (`full_report` metrics + exact caption match vs HF greedy) at batch 64 and
single-call batch-9 latency (`encode_prefix + decode + postprocess`, median over 30 reps under
FP16 autocast). Never touches `N4-Locked-Test` (`te`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import GPT2LMHeadModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from online_lvc_pt.c1_person_qwen25 import CausalPersonPrefixLM
from online_lvc_pt.fast_gpt2_decoder import FastBeamGPT2Decoder, FastGreedyGPT2Decoder
from scripts.densevid_eval_py3 import _scorers
from scripts.eval_pt_c1_person_rerank import load_captioner_from_ckpt
from scripts.eval_pt_c1_person_v5_paper_suite import (
    LoadedModel,
    full_report,
    load_split,
)

DEFAULT_CKPT = ROOT / "output/pt_n4_v6/models/c1_person_v6noctx_distilgpt2_s202.pt"
DEFAULT_OUT_DIR = ROOT / "output/pt_n4_v6/fast_decoder"
REPETITION_PENALTY = 1.15
NO_REPEAT_NGRAM_SIZE = 3
MAX_NEW_TOKENS = 32


def _sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _slice_tensors(
    data: dict[str, Any], start: int, end: int, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return tuple(
        torch.from_numpy(np.ascontiguousarray(data[k][start:end]).astype(np.float32)).to(device)
        for k in ("t", "c", "tr", "co", "p")
    )  # type: ignore[return-value]


@torch.no_grad()
def _run_batch(
    loaded: LoadedModel,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    mode: str,
    fast_dec: dict[str, FastGreedyGPT2Decoder],
    use_amp: bool,
) -> list[str]:
    xt, xc, xtr, xco, xp = batch
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp, cache_enabled=True):
        pref, _ = loaded.model.encode_prefix(xt, xc, xtr, xco, xp)
        if mode == "hf_beam2":
            return loaded.model.generate_captions(
                pref,
                loaded.tok,
                num_beams=2,
                max_new_tokens=MAX_NEW_TOKENS,
                repetition_penalty=REPETITION_PENALTY,
                no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
            )
        if mode == "hf_greedy":
            return loaded.model.generate_captions(
                pref,
                loaded.tok,
                num_beams=1,
                max_new_tokens=MAX_NEW_TOKENS,
                repetition_penalty=REPETITION_PENALTY,
                no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
            )
        if mode in fast_dec:
            rows = fast_dec[mode].decode(
                pref,
                eos_token_id=int(loaded.tok.eos_token_id),
                repetition_penalty=REPETITION_PENALTY,
                no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
            )
            return [FastGreedyGPT2Decoder.postprocess(loaded.tok, r) for r in rows]
        raise ValueError(f"Unknown mode: {mode!r}")


@torch.no_grad()
def generate_all(
    loaded: LoadedModel,
    data: dict[str, Any],
    mode: str,
    fast_dec: dict[str, FastGreedyGPT2Decoder],
    device: str,
    batch_size: int = 64,
) -> tuple[list[str], float]:
    n = int(data["t"].shape[0])
    use_amp = device.startswith("cuda") and torch.cuda.is_available()
    preds: list[str] = []
    _sync(device)
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        batch = _slice_tensors(data, start, min(n, start + batch_size), device)
        preds.extend(_run_batch(loaded, batch, mode, fast_dec, use_amp))
    _sync(device)
    ms_per_person = (time.perf_counter() - t0) * 1000.0 / max(1, n)
    return preds, ms_per_person


def bench_latency_batch9(
    fn: Callable[[], list[str]],
    device: str,
    warmup: int = 5,
    reps: int = 30,
) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    _sync(device)
    times_ms: list[float] = []
    for _ in range(reps):
        _sync(device)
        t0 = time.perf_counter()
        fn()
        _sync(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
    }


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    m = report["methods"]
    lat = report["latency_batch9_ms"]
    rows = [
        ("HF generate (beam 2)", m["hf_beam2"], lat["hf_beam2"]),
        ("HF greedy (beam 1)", m["hf_greedy"], lat["hf_greedy"]),
        ("FastGreedyGPT2Decoder", m["fast_greedy"], lat["fast_greedy"]),
        ("FastBeamGPT2Decoder (beam 2)", m["fast_beam2"], lat["fast_beam2"]),
    ]
    lines = [
        f"# Fast Greedy GPT-2 Decoder Eval (`{report['ckpt_stem']}`, N4-Fixed-Val)",
        "",
        f"- Checkpoint: `{report['ckpt']}` | Device: `{report['device']}` | Split: `va` (`n={report['n_samples']}`)",
        f"- Exact caption match (`fast_greedy == hf_greedy`): **{report['exact_match_fast_vs_hf_greedy_pct']:.2f}%**",
        (
            f"- Exact caption match (`fast_beam2 == hf_beam2`): "
            f"**{report['exact_match_fast_beam2_vs_hf_beam2_pct']:.2f}%**, batch-9 speedup vs HF beam-2: "
            f"**{lat['speedup_fast_beam2_vs_hf_beam2']:.2f}x**"
        ),
        (
            f"- Greedy batch-9 median speedup: **{lat['speedup_fast_vs_hf_beam2']:.2f}x** vs HF beam-2, "
            f"**{lat['speedup_fast_vs_hf_greedy']:.2f}x** vs HF greedy"
        ),
        "",
        "| Method | BLEU-4 | METEOR | ROUGE-L | CIDEr | gapM | Halluc (%) | Defect (%) | B=9 median (ms) | B=9 p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, rep, lt in rows:
        lines.append(
            f"| {label} | {rep['Bleu_4']:.2f} | {rep['METEOR']:.2f} | {rep['ROUGE_L']:.2f} | "
            f"{rep['CIDEr']:.2f} | {rep['gap_METEOR']:+.2f} | {rep['halluc_caption_pct']:.2f} | "
            f"{rep['defect_pct']:.2f} | {lt['median_ms']:.2f} | {lt['p95_ms']:.2f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out", type=Path, default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_path: Path = args.out if args.out is not None else DEFAULT_OUT_DIR / f"FAST_DECODER_{args.ckpt.stem}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device.startswith("cuda")

    va = load_split("va")
    loaded = load_captioner_from_ckpt(args.ckpt, device)
    if not isinstance(loaded.model, CausalPersonPrefixLM) or not isinstance(loaded.model.lm, GPT2LMHeadModel):
        raise SystemExit("Checkpoint must be a CausalPersonPrefixLM with a GPT2LMHeadModel backbone.")

    dec_kwargs: dict[str, Any] = {
        "max_prefix": 16,
        "max_new_tokens": MAX_NEW_TOKENS,
        "dtype": torch.float16 if use_amp else torch.float32,
        "use_cuda_graph": use_amp,
    }
    fast_dec = {
        "fast_greedy": FastGreedyGPT2Decoder(loaded.model.lm, **dec_kwargs),
        "fast_beam2": FastBeamGPT2Decoder(loaded.model.lm, num_beams=2, **dec_kwargs),
    }

    preds_beam2, ms_beam2 = generate_all(loaded, va, "hf_beam2", fast_dec, device, batch_size=64)
    preds_greedy, ms_greedy = generate_all(loaded, va, "hf_greedy", fast_dec, device, batch_size=64)
    preds_fast, ms_fast = generate_all(loaded, va, "fast_greedy", fast_dec, device, batch_size=64)

    preds_fbeam, ms_fbeam = generate_all(loaded, va, "fast_beam2", fast_dec, device, batch_size=64)

    scorers = _scorers()
    rep_beam2 = full_report(preds_beam2, va, scorers, ms=ms_beam2)
    rep_greedy = full_report(preds_greedy, va, scorers, ms=ms_greedy)
    rep_fast = full_report(preds_fast, va, scorers, ms=ms_fast)
    rep_fbeam = full_report(preds_fbeam, va, scorers, ms=ms_fbeam)
    beam_matches = sum(a == b for a, b in zip(preds_fbeam, preds_beam2, strict=True))

    exact_matches = sum(a == b for a, b in zip(preds_fast, preds_greedy, strict=True))
    exact_pct = round(100.0 * exact_matches / max(1, len(preds_greedy)), 2)

    batch9 = _slice_tensors(va, 0, min(9, int(va["t"].shape[0])), device)
    lat_beam2 = bench_latency_batch9(lambda: _run_batch(loaded, batch9, "hf_beam2", fast_dec, use_amp), device)
    lat_greedy = bench_latency_batch9(lambda: _run_batch(loaded, batch9, "hf_greedy", fast_dec, use_amp), device)
    lat_fast = bench_latency_batch9(lambda: _run_batch(loaded, batch9, "fast_greedy", fast_dec, use_amp), device)

    lat_fbeam = bench_latency_batch9(lambda: _run_batch(loaded, batch9, "fast_beam2", fast_dec, use_amp), device)

    report: dict[str, Any] = {
        "ckpt": str(args.ckpt),
        "ckpt_stem": args.ckpt.stem,
        "split": "va",
        "n_samples": len(va["caps"]),
        "device": torch.cuda.get_device_name(0) if use_amp else "cpu",
        "exact_match_fast_vs_hf_greedy_pct": exact_pct,
        "exact_match_count": exact_matches,
        "exact_match_fast_beam2_vs_hf_beam2_pct": round(100.0 * beam_matches / max(1, len(preds_beam2)), 2),
        "methods": {
            "hf_beam2": rep_beam2,
            "hf_greedy": rep_greedy,
            "fast_greedy": rep_fast,
            "fast_beam2": rep_fbeam,
        },
        "latency_batch9_ms": {
            "reps": 30,
            "hf_beam2": lat_beam2,
            "hf_greedy": lat_greedy,
            "fast_greedy": lat_fast,
            "fast_beam2": lat_fbeam,
            "speedup_fast_beam2_vs_hf_beam2": round(lat_beam2["median_ms"] / max(lat_fbeam["median_ms"], 1e-6), 2),
            "speedup_fast_vs_hf_beam2": round(lat_beam2["median_ms"] / max(lat_fast["median_ms"], 1e-6), 2),
            "speedup_fast_vs_hf_greedy": round(lat_greedy["median_ms"] / max(lat_fast["median_ms"], 1e-6), 2),
        },
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(out_path.with_suffix(".md"), report)
    print(f"Saved {out_path} and {out_path.with_suffix('.md')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
