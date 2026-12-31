"""Compare `fast_beam` widths on `N4-Fixed-Val` (`va` only) over several C1-Person checkpoints.

Reports quality per checkpoint, the mean paired difference against the first width, and interleaved
single-call batch-9 latency. Never touches `N4-Locked-Test` (`te`).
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from online_lvc_pt.fast_gpt2_decoder import FastBeamGPT2Decoder
from scripts.densevid_eval_py3 import _scorers
from scripts.eval_pt_c1_fast_decoder import (
    MAX_NEW_TOKENS,
    _run_batch,
    _slice_tensors,
    _sync,
    generate_all,
)
from scripts.eval_pt_c1_person_rerank import load_captioner_from_ckpt
from scripts.eval_pt_c1_person_v5_paper_suite import full_report, load_split

LIVE_BATCH = 9
WARMUP_CALLS = 5
LATENCY_REPS = 30


def scalar_metrics(report: dict[str, Any], preds: list[str]) -> dict[str, float]:
    out = {k: float(v) for k, v in report.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    out["mean_words"] = float(np.mean([len(p.split()) for p in preds]))
    out["distinct_caption_ratio"] = len(set(preds)) / max(1, len(preds))
    return out


def eval_ckpt(ckpt: Path, beams: list[int], va: dict[str, Any], device: str) -> dict[str, Any]:
    use_amp = device == "cuda"
    loaded = load_captioner_from_ckpt(ckpt, device)
    decoders = {
        f"beam{b}": FastBeamGPT2Decoder(
            loaded.model.lm,
            num_beams=b,
            max_prefix=16,
            max_new_tokens=MAX_NEW_TOKENS,
            dtype=torch.float16 if use_amp else torch.float32,
            use_cuda_graph=use_amp,
        )
        for b in beams
    }
    gen_ms, preds = {}, {}
    for mode in decoders:
        preds[mode], ms = generate_all(loaded, va, mode, decoders, device)
        gen_ms[mode] = ms

    batch = _slice_tensors(va, 0, LIVE_BATCH, device)
    times: dict[str, list[float]] = {m: [] for m in decoders}
    for rep in range(-WARMUP_CALLS, LATENCY_REPS):
        for mode in list(decoders)[:: -1 if rep % 2 else 1]:  # alternate order so clock drift hits all widths
            _sync(device)
            t0 = time.perf_counter()
            _run_batch(loaded, batch, mode, decoders, use_amp)
            _sync(device)
            if rep >= 0:
                times[mode].append((time.perf_counter() - t0) * 1000.0)
    latency = {
        m: {"median_ms": float(np.median(t)), "p95_ms": float(np.percentile(t, 95))} for m, t in times.items()
    }
    # Start the METEOR Java process only after GPU work: starting it first hung this script on Windows.
    scorers = _scorers()
    metrics = {m: scalar_metrics(full_report(preds[m], va, scorers, ms=gen_ms[m]), preds[m]) for m in decoders}
    return {"ckpt": ckpt.stem, "metrics": metrics, "latency_batch9": latency, "preds": preds}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", type=Path, nargs="+", required=True)
    ap.add_argument("--beams", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    va = load_split("va")
    results = []
    for ckpt in args.ckpts:
        results.append(eval_ckpt(ckpt, args.beams, va, device))
        torch.cuda.empty_cache()
        args.out.write_text(
            json.dumps({"split": "va", "n": len(va["caps"]), "results": results}, indent=1, ensure_ascii=False),
            encoding="utf-8",
        )
        r = results[-1]
        for mode, m in r["metrics"].items():
            shown = {k: round(v, 3) for k, v in m.items()}
            print(r["ckpt"], mode, shown, {k: round(v, 1) for k, v in r["latency_batch9"][mode].items()}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
