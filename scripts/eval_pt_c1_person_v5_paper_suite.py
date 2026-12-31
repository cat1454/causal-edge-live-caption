"""Paper evaluation suite for `C1-Person v5` (0 CU, local RTX 4060). Inference only: no training, no model selection.

Produces, on the FROZEN `N4-Fixed-Val` (1,203 tubes) and, for the already-selected winner only, the
`N4-Locked-Test` (249 AVA tubes; deterministic re-inference to store predictions and add metrics):

  1. Standard coco-caption metrics (BLEU-1..4, Java METEOR 1.5, ROUGE-L, CIDEr-D) for legacy v3, v4 and
     all six v5 runs, plus a per-domain breakdown for the winner.
  2. Prefix Live Score: for every tube the model is fed only the first k of its T=8 causal steps
     (left-padded by repeating the first step, exactly as `LivePerPersonPipeline._left_pad_window`), for
     k = 1..8. Instant scores s_k feed LS(K) = mean_{k<=K} s_k, hLS (window w) and the hallucination-weighted
     wLS / whLS = LS * exp(-gamma), gamma = mean number of hallucinated mentions per emitted caption.
  3. Input ablation at inference (winner, Fixed-Val): drop pose / context crop / COCO token / trajectory,
     and a "no temporal context" variant that repeats the newest step 8 times.

Selection of the winner is untouched (it stays `distilgpt2` seed 102, chosen on Fixed-Val in
`train_pt_c1_person_v5.py`). Nothing here feeds back into training or checkpoint choice.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from online_lvc_pt.c1_person_gpt2 import (
    C1PersonGPT2Captioner,
    C1PersonGPT2Config,
)
from online_lvc_pt.c1_person_qwen25 import CausalPersonPrefixLM
from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone
from online_lvc_pt.infra.lm_qwen25 import load_qwen25_05b_backbone
from scripts.densevid_eval_py3 import _scorers, _tokenize
from scripts.train_pt_c1_person_gpt2 import grammar_defect_diagnostics

MODELS_DIR = ROOT / "output/pt_n4_v5/models"
T_STEPS = 8
SMALL_OBJS = ("handbag", "phone", "cup", "pen", "book", "laptop", "bottle", "bowl", "mug", "glass", "utensil")
COLOR_WORDS = ("red", "blue", "green", "yellow", "orange", "purple", "pink")
WINNER = ("distilgpt2", 102)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------- data


def load_split(split: str) -> dict[str, Any]:
    """Load one frozen split (`va` or `te`) from the packed v5 cache, with raw features for legacy models."""
    meta = json.loads((MODELS_DIR / "n4_v5_packed_meta.json").read_text(encoding="utf-8"))
    man_name = "n4_fixed_val_manifest.jsonl" if split == "va" else "n4_locked_test_manifest.jsonl"
    rows = [json.loads(line) for line in (MODELS_DIR / man_name).read_text(encoding="utf-8").splitlines() if line.strip()]
    with np.load(MODELS_DIR / "n4_v5_packed_cache.npz", allow_pickle=False) as d:
        out: dict[str, Any] = {k: d[f"{split}_{k}"] for k in ("t", "c", "p", "tr", "co", "cl")}
        ns = {k: d[f"ns_{k}"] for k in ("tight_mean", "tight_std", "ctx_mean", "ctx_std", "pose_mean", "pose_std")}
        if split == "va":
            out["t_raw"], out["c_raw"], out["p_raw"] = d["va_t_raw"], d["va_c_raw"], d["va_p_raw"]
        else:
            # Locked-Test is stored normalised only: invert the v5 train normalisation for legacy models.
            out["t_raw"] = out["t"].astype(np.float32) * ns["tight_std"][0] + ns["tight_mean"][0]
            out["c_raw"] = out["c"].astype(np.float32) * ns["ctx_std"][0] + ns["ctx_mean"][0]
            out["p_raw"] = out["p"].astype(np.float32) * ns["pose_std"][0] + ns["pose_mean"][0]
    caps = meta["va_caps" if split == "va" else "te_caps"]
    if len(caps) != len(rows) or len(caps) != out["t"].shape[0]:
        raise ValueError(f"Split {split}: caps={len(caps)} manifest={len(rows)} feats={out['t'].shape[0]} mismatch")
    n_match = sum(1 for c, r in zip(caps, rows, strict=True) if c.strip() == str(r.get("caption", "")).strip())
    if n_match != len(caps):
        raise ValueError(f"Split {split}: manifest order differs from cache order ({n_match}/{len(caps)} captions match)")
    out["caps"] = caps
    out["domains"] = [r["domain"] for r in rows]
    out["coco_names"] = [list(r.get("coco_nearby") or []) for r in rows]
    out["tube_ids"] = [r["tube_id"] for r in rows]
    return out


def prefix_view(arr: np.ndarray, k: int) -> np.ndarray:
    """First k causal steps, left-padded by repeating step 0 (live pipeline behaviour). Shape kept [N, 8, D]."""
    if k >= T_STEPS:
        return arr
    head = np.repeat(arr[:, :1], T_STEPS - k, axis=1)
    return np.concatenate([head, arr[:, :k]], axis=1)


def traj_prefix_view(tr: np.ndarray, k: int) -> np.ndarray:
    """Trajectory prefix: padded rows repeat box 0 with zero velocity (equal boxes => zero backward diff)."""
    if k >= T_STEPS:
        return tr
    first = tr[:, :1].copy()
    first[..., 4:8] = 0.0
    body = tr[:, :k].copy()
    body[:, 0, 4:8] = 0.0
    return np.concatenate([np.repeat(first, T_STEPS - k, axis=1), body], axis=1)


# ---------------------------------------------------------------------------------------------- models


class LoadedModel:
    def __init__(self, label: str, model: torch.nn.Module, tok: Any, legacy_norm: dict[str, np.ndarray] | None) -> None:
        self.label, self.model, self.tok, self.legacy_norm = label, model, tok, legacy_norm


def load_v5(backbone: str, seed: int, device: str) -> LoadedModel:
    ck = torch.load(MODELS_DIR / f"c1_person_v5_{backbone}_s{seed}.pt", map_location="cpu", weights_only=False)
    if backbone == "qwen25_05b":
        lm, tok, _ = load_qwen25_05b_backbone(device=device, verify=False, unfreeze_top_blocks=4)
    else:
        lm, tok, _ = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=2)
    m = CausalPersonPrefixLM(lm, d_vis=384, n_heads=6, enc_layers=2, pose_dim=93).to(device)
    sd = m.state_dict()
    for k, v in ck["state_dict_trainable"].items():
        sd[k] = v.to(device)
    m.load_state_dict(sd)
    m.eval()
    return LoadedModel(f"v5_{backbone}_s{seed}", m, tok, None)


def load_legacy(label: str, ckpt: Path, device: str) -> LoadedModel:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = C1PersonGPT2Config(**ck["config"])
    lm, tok, _ = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=cfg.unfreeze_top_blocks)
    m = C1PersonGPT2Captioner(cfg, lm).to(device)
    sd = m.state_dict()
    for k, v in ck["state_dict_trainable"].items():
        sd[k] = v.to(device)
    m.load_state_dict(sd)
    m.eval()
    norm = {k: np.asarray(ck[k], dtype=np.float32) for k in ("tight_mean", "tight_std", "ctx_mean", "ctx_std", "pose_mean", "pose_std")}
    return LoadedModel(label, m, tok, norm)


def free(lm: LoadedModel) -> None:
    del lm.model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def model_inputs(lm: LoadedModel, data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (tight, ctx, pose) normalised the way this model was trained."""
    if lm.legacy_norm is None:
        return data["t"], data["c"], data["p"]
    n = lm.legacy_norm
    t = (data["t_raw"].astype(np.float32) - n["tight_mean"]) / n["tight_std"]
    c = (data["c_raw"].astype(np.float32) - n["ctx_mean"]) / n["ctx_std"]
    p = (data["p_raw"].astype(np.float32) - n["pose_mean"]) / n["pose_std"]
    return t, c, p


@torch.no_grad()
def generate(lm: LoadedModel, t: np.ndarray, c: np.ndarray, tr: np.ndarray, co: np.ndarray, p: np.ndarray,
             device: str, batch_size: int = 64) -> tuple[list[str], float]:
    preds: list[str] = []
    n = t.shape[0]
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(0, n, batch_size):
        xt, xc, xtr, xco, xp = (
            torch.from_numpy(np.ascontiguousarray(a[s : s + batch_size]).astype(np.float32)).to(device)
            for a in (t, c, tr, co, p)
        )
        pref, _ = lm.model.encode_prefix(xt, xc, xtr, xco, xp)
        preds.extend(lm.model.generate_captions(pref, lm.tok, num_beams=2, max_new_tokens=32))
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return preds, (time.perf_counter() - t0) * 1000.0 / max(1, n)


# --------------------------------------------------------------------------------------------- metrics


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def hallucinated_mentions(pred: str, ref: str, coco_names: list[str]) -> int:
    """Count small objects / bright colours named in `pred` but absent from the reference and detector hints."""
    pw, rw = _words(pred), _words(ref)
    hints = {w for name in coco_names for w in _words(name)}
    n = 0
    for obj in SMALL_OBJS:
        named = obj in pw or f"{obj}s" in pw
        if named and obj not in rw and f"{obj}s" not in rw and obj not in hints:
            n += 1
    n += sum(1 for col in COLOR_WORDS if col in pw and col not in rw)
    return n


def coco_scores(preds: list[str], refs: list[str], scorers: list) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Corpus scores (x100) and per-sample arrays for BLEU-1..4, METEOR, ROUGE-L, CIDEr-D."""
    res = {i: [{"caption": p if p.strip() else "empty"}] for i, p in enumerate(preds)}
    gts = {i: [{"caption": r}] for i, r in enumerate(refs)}
    tok_res, tok_gts = _tokenize(res), _tokenize(gts)
    corpus: dict[str, float] = {}
    per: dict[str, np.ndarray] = {}
    for scorer, method in scorers:
        score, scores = scorer.compute_score(tok_gts, tok_res)
        if isinstance(method, list):
            for m, sc, arr in zip(method, score, scores, strict=True):
                corpus[m] = round(100.0 * float(sc), 2)
                per[m] = np.asarray(arr, dtype=np.float64)
        else:
            corpus[method] = round(100.0 * float(score), 2)
            per[method] = np.asarray(scores, dtype=np.float64)
    return corpus, per


def full_report(preds: list[str], data: dict[str, Any], scorers: list, ms: float) -> dict[str, Any]:
    refs = data["caps"]
    corpus, _ = coco_scores(preds, refs, scorers)
    rng = np.random.default_rng(1234)
    shuf = rng.permutation(len(refs))
    shuf_corpus, _ = coco_scores(preds, [refs[int(i)] for i in shuf], scorers)
    hall = [hallucinated_mentions(p, r, c) for p, r, c in zip(preds, refs, data["coco_names"], strict=True)]
    defects = grammar_defect_diagnostics(preds)
    return {
        **corpus,
        "gap_METEOR": round(corpus["METEOR"] - shuf_corpus["METEOR"], 2),
        "gap_ROUGE_L": round(corpus["ROUGE_L"] - shuf_corpus["ROUGE_L"], 2),
        "gap_CIDEr": round(corpus["CIDEr"] - shuf_corpus["CIDEr"], 2),
        "halluc_caption_pct": round(100.0 * float(np.mean([h > 0 for h in hall])), 2),
        "defect_pct": round(float(defects["any_defect_rate_pct"]), 2),
        "unique_ratio": round(len({p.lower() for p in preds}) / max(1, len(preds)), 4),
        "ms_per_person_batched": round(ms, 2),
    }


def live_score_curves(inst: dict[str, np.ndarray], fp: np.ndarray, window: int) -> dict[str, Any]:
    """inst[m]: [N, K] instant scores; fp: [N, K] hallucinated mentions. Returns mean curves over tubes (x100)."""
    out: dict[str, Any] = {}
    k_len = fp.shape[1]
    cum_fp = np.cumsum(fp, axis=1) / np.arange(1, k_len + 1)[None, :]
    win_fp = np.stack([fp[:, max(0, k - window + 1) : k + 1].mean(axis=1) for k in range(k_len)], axis=1)
    for m, s in inst.items():
        ls = np.cumsum(s, axis=1) / np.arange(1, k_len + 1)[None, :]
        hls = np.stack([s[:, max(0, k - window + 1) : k + 1].mean(axis=1) for k in range(k_len)], axis=1)
        out[m] = {
            "instant": (100.0 * s.mean(axis=0)).round(2).tolist(),
            "LS": (100.0 * ls.mean(axis=0)).round(2).tolist(),
            "wLS": (100.0 * (ls * np.exp(-cum_fp)).mean(axis=0)).round(2).tolist(),
            "hLS": (100.0 * hls.mean(axis=0)).round(2).tolist(),
            "whLS": (100.0 * (hls * np.exp(-win_fp)).mean(axis=0)).round(2).tolist(),
        }
    out["mean_fp_per_caption"] = fp.mean(axis=0).round(4).tolist()
    return out


def prefix_live_eval(lm: LoadedModel, data: dict[str, Any], scorers: list, device: str, window: int) -> dict[str, Any]:
    t, c, p = model_inputs(lm, data)
    keys = ("METEOR", "Bleu_4", "ROUGE_L", "CIDEr")
    inst = {m: np.zeros((len(data["caps"]), T_STEPS)) for m in keys}
    fp = np.zeros((len(data["caps"]), T_STEPS))
    preds_by_k: dict[int, list[str]] = {}
    for k in range(1, T_STEPS + 1):
        preds, _ = generate(lm, prefix_view(t, k), prefix_view(c, k), traj_prefix_view(data["tr"], k), data["co"],
                            prefix_view(p, k), device)
        _, per = coco_scores(preds, data["caps"], scorers)
        for m in keys:
            inst[m][:, k - 1] = per[m]
        fp[:, k - 1] = [hallucinated_mentions(a, b, cn) for a, b, cn in zip(preds, data["caps"], data["coco_names"], strict=True)]
        preds_by_k[k] = preds
        log(f"  [{lm.label}] prefix k={k}: METEOR={100 * inst['METEOR'][:, k - 1].mean():.2f} "
            f"ROUGE-L={100 * inst['ROUGE_L'][:, k - 1].mean():.2f} fp/cap={fp[:, k - 1].mean():.3f}")
    curves = live_score_curves(inst, fp, window)
    return {"curves": curves, "preds_by_k": preds_by_k}


# -------------------------------------------------------------------------------------------- ablation


def ablation_inputs(name: str, t: np.ndarray, c: np.ndarray, tr: np.ndarray, co: np.ndarray, p: np.ndarray):
    t, c, tr, co, p = t.copy(), c.copy(), tr.copy(), co.copy(), p.copy()
    if name == "no_pose":
        p[:] = 0.0
    elif name == "no_context":
        c = t.copy()
    elif name == "no_coco":
        co[:] = 0.0
    elif name == "no_traj":
        tr[:] = 0.0
    elif name == "no_temporal":
        t = np.repeat(t[:, -1:], T_STEPS, axis=1)
        c = np.repeat(c[:, -1:], T_STEPS, axis=1)
        p = np.repeat(p[:, -1:], T_STEPS, axis=1)
        last = tr[:, -1:].copy()
        last[..., 4:8] = 0.0
        tr = np.repeat(last, T_STEPS, axis=1)
    elif name != "full":
        raise ValueError(name)
    return t, c, tr, co, p


# ------------------------------------------------------------------------------------------------ main


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/pt_n4_v5/paper_suite")
    ap.add_argument("--window", type=int, default=3, help="History window w (steps) for hLS / whLS")
    ap.add_argument("--skip-test", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    scorers = _scorers()
    t_start = time.monotonic()

    va = load_split("va")
    log(f"Fixed-Val loaded: {len(va['caps'])} tubes")
    report: dict[str, Any] = {"window": args.window, "fixed_val": {}, "prefix_live_val": {}, "ablation_val": {},
                              "per_domain_val": {}, "locked_test": {}}
    preds_dump: dict[str, Any] = {"fixed_val": {}, "locked_test": {}}

    specs: list[tuple[str, Any]] = [
        ("v3_distilgpt2", lambda: load_legacy("v3_distilgpt2", ROOT / "output/pt_n4_v3/c1_person_gpt2_v3/best.pt", device)),
        ("v4_distilgpt2", lambda: load_legacy("v4_distilgpt2", ROOT / "output/pt_n4_v4/c1_person_gpt2_v4/best.pt", device)),
    ]
    for bb in ("distilgpt2", "qwen25_05b"):
        for sd in (42, 102, 202):
            specs.append((f"v5_{bb}_s{sd}", lambda bb=bb, sd=sd: load_v5(bb, sd, device)))
    live_models = {"v3_distilgpt2", "v4_distilgpt2", f"v5_{WINNER[0]}_s{WINNER[1]}", "v5_qwen25_05b_s42"}

    for label, loader in specs:
        lm = loader()
        t, c, p = model_inputs(lm, va)
        preds, ms = generate(lm, t, c, va["tr"], va["co"], p, device)
        rep = full_report(preds, va, scorers, ms)
        report["fixed_val"][label] = rep
        preds_dump["fixed_val"][label] = preds
        log(f"[{label}] Fixed-Val B4={rep['Bleu_4']} M={rep['METEOR']} RL={rep['ROUGE_L']} C={rep['CIDEr']} "
            f"gapM={rep['gap_METEOR']:+.2f} hall={rep['halluc_caption_pct']}%")
        if label == f"v5_{WINNER[0]}_s{WINNER[1]}":
            for dom in sorted(set(va["domains"])):
                idx = [i for i, d in enumerate(va["domains"]) if d == dom]
                corpus, _ = coco_scores([preds[i] for i in idx], [va["caps"][i] for i in idx], scorers)
                report["per_domain_val"][dom] = {"n": len(idx), **corpus}
            for ab in ("full", "no_pose", "no_context", "no_coco", "no_traj", "no_temporal"):
                a_t, a_c, a_tr, a_co, a_p = ablation_inputs(ab, t, c, va["tr"], va["co"], p)
                a_preds, a_ms = generate(lm, a_t, a_c, a_tr, a_co, a_p, device)
                report["ablation_val"][ab] = full_report(a_preds, va, scorers, a_ms)
                log(f"  [ablation {ab}] M={report['ablation_val'][ab]['METEOR']} RL={report['ablation_val'][ab]['ROUGE_L']} "
                    f"C={report['ablation_val'][ab]['CIDEr']} gapM={report['ablation_val'][ab]['gap_METEOR']:+.2f}")
        if label in live_models:
            live = prefix_live_eval(lm, va, scorers, device, args.window)
            report["prefix_live_val"][label] = live["curves"]
            preds_dump.setdefault("prefix_val", {})[label] = {str(k): v[:40] for k, v in live["preds_by_k"].items()}
        if label == f"v5_{WINNER[0]}_s{WINNER[1]}" and not args.skip_test:
            te = load_split("te")
            log(f"Locked-Test loaded: {len(te['caps'])} tubes (deterministic re-inference of the fixed winner)")
            te_preds, te_ms = generate(lm, te["t"], te["c"], te["tr"], te["co"], te["p"], device)
            report["locked_test"]["full"] = full_report(te_preds, te, scorers, te_ms)
            te_live = prefix_live_eval(lm, te, scorers, device, args.window)
            report["locked_test"]["prefix_live"] = te_live["curves"]
            preds_dump["locked_test"] = {"tube_ids": te["tube_ids"], "refs": te["caps"], "preds": te_preds,
                                         "prefix_preds": {str(k): v for k, v in te_live["preds_by_k"].items()}}
            log(f"[LOCKED-TEST] {report['locked_test']['full']}")
        free(lm)

    preds_dump["fixed_val_refs"] = va["caps"]
    preds_dump["fixed_val_domains"] = va["domains"]
    preds_dump["fixed_val_tube_ids"] = va["tube_ids"]
    report["elapsed_min"] = round((time.monotonic() - t_start) / 60.0, 2)
    (args.out_dir / "PAPER_SUITE_V5.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "PAPER_SUITE_V5_PREDS.json").write_text(json.dumps(preds_dump, ensure_ascii=False), encoding="utf-8")
    log(f"Done in {report['elapsed_min']} min -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
