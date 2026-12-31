"""CPU scorer and report builder for Stage-1 architecture comparison (`STAGE1.json` + `STAGE1.md`).

Reads Kaggle runner outputs (`--runs`), scores Fixed-Val captions with `full_report` / `coco_scores` (`_scorers`),
computes session_key bootstrap contrasts (2000 draws), prefix Live Score curves, data-amount table, and nats/word
curves. Never opens the Locked-Test manifest.

  python -m scripts.compare_pt_c1_arch --runs output/pt_c1_arch/kaggle_out/out
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from scripts.densevid_eval_py3 import _scorers
from scripts.eval_pt_c1_person_v5_paper_suite import (
    T_STEPS,
    coco_scores,
    full_report,
    hallucinated_mentions,
    live_score_curves,
)
from scripts.kaggle_pt_c1_arch_runner import FRACTIONS, SEEDS, WAVE1_ARMS, run_stem

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("A_gru", "B_transformer", "C_gpt2_top2", "C_gpt2_all6")
CONTRASTS = (
    ("B_minus_A", "B_transformer", "A_gru"),
    ("C_top2_minus_B", "C_gpt2_top2", "B_transformer"),
    ("C_all6_minus_C_top2", "C_gpt2_all6", "C_gpt2_top2"),
)
PREFIX_KEYS = ("METEOR", "Bleu_4", "ROUGE_L", "CIDEr")


def load_fixed_val_meta(models_dir: Path) -> dict[str, Any]:
    """Load Fixed-Val captions, COCO hints, and session_keys; verify manifest order against cache."""
    man_path = models_dir / "n4_fixed_val_manifest.jsonl"
    meta_path = models_dir / "n4_v5_packed_meta.json"
    rows = [json.loads(ln) for ln in man_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    va_caps = json.loads(meta_path.read_text(encoding="utf-8"))["va_caps"]
    if len(va_caps) != len(rows):
        raise ValueError(f"Fixed-Val count mismatch: cache={len(va_caps)} manifest={len(rows)}")
    for idx, (cap, row) in enumerate(zip(va_caps, rows, strict=True)):
        if cap.strip() != str(row.get("caption", "")).strip():
            raise ValueError(f"Fixed-Val order mismatch at row {idx}")
    return {
        "caps": va_caps,
        "coco_names": [list(r.get("coco_nearby") or []) for r in rows],
        "session_keys": [str(r["session_key"]) for r in rows],
    }


def session_bootstrap_ci(
    diff: np.ndarray,
    session_keys: list[str],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> list[float]:
    """95% cluster bootstrap interval over `session_key` for mean per-tube difference."""
    arr = np.asarray(diff, dtype=np.float64)
    if len(arr) != len(session_keys):
        raise ValueError(f"diff len {len(arr)} != session_keys len {len(session_keys)}")
    members: dict[str, list[int]] = defaultdict(list)
    for idx, sk in enumerate(session_keys):
        members[sk].append(idx)
    blocks = [np.asarray(members[k], dtype=np.int64) for k in sorted(members)]
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot, dtype=np.float64)
    n_blk = len(blocks)
    for b in range(n_boot):
        picks = rng.integers(0, n_blk, size=n_blk)
        idx = np.concatenate([blocks[j] for j in picks])
        stats[b] = float(arr[idx].mean())
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def evaluate_contrast(
    per_seed_a: np.ndarray,
    per_seed_b: np.ndarray,
    corpus_a: list[float],
    corpus_b: list[float],
    session_keys: list[str],
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """CRITERIA.json contrast: CI95 over session_key on seed-averaged per-tube METEOR + 3/3 seed sign agreement."""
    diff_tube = 100.0 * (np.asarray(per_seed_b, dtype=np.float64) - np.asarray(per_seed_a, dtype=np.float64)).mean(axis=0)
    ci95 = session_bootstrap_ci(diff_tube, session_keys, n_boot=n_boot, seed=seed)
    seed_deltas = [round(float(b - a), 3) for a, b in zip(corpus_a, corpus_b, strict=True)]
    ci_sign = 1 if ci95[0] > 0.0 else (-1 if ci95[1] < 0.0 else 0)
    all_pos = len(seed_deltas) == 3 and all(d > 0.0 for d in seed_deltas)
    all_neg = len(seed_deltas) == 3 and all(d < 0.0 for d in seed_deltas)
    seed_sign = 1 if all_pos else (-1 if all_neg else 0)
    return {
        "mean_delta": round(float(np.mean(seed_deltas)), 3),
        "tube_mean_delta": round(float(diff_tube.mean()), 3),
        "seed_deltas": seed_deltas,
        "ci95": ci95,
        "ci_excludes_zero": bool(ci_sign != 0),
        "all_seeds_agree": bool(seed_sign != 0),
        "claimed": bool(ci_sign != 0 and ci_sign == seed_sign),
    }


def _mean_sd(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": round(float(arr.mean()), 3), "sd": round(sd, 3)}


def _summarize_metrics(reports: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    keys = [k for k, v in reports[0].items() if isinstance(v, int | float)]
    return {k: _mean_sd([float(r[k]) for r in reports]) for k in keys}


def _score_prefixes(
    prefixes: dict[str, list[str]],
    va: dict[str, Any],
    scorers: list[Any],
    window: int,
) -> dict[str, Any]:
    n = len(va["caps"])
    inst = {m: np.zeros((n, T_STEPS), dtype=np.float64) for m in PREFIX_KEYS}
    fp = np.zeros((n, T_STEPS), dtype=np.float64)
    for k in range(1, T_STEPS + 1):
        preds = prefixes[str(k)]
        _, per = coco_scores(preds, va["caps"], scorers)
        for m in PREFIX_KEYS:
            inst[m][:, k - 1] = per[m]
        fp[:, k - 1] = [hallucinated_mentions(p, r, c) for p, r, c in zip(preds, va["caps"], va["coco_names"], strict=True)]
    return live_score_curves(inst, fp, window)


def _average_prefix_curves(per_seed_curves: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in PREFIX_KEYS:
        out[m] = {
            sub: np.mean([c[m][sub] for c in per_seed_curves], axis=0).round(2).tolist()
            for sub in ("instant", "LS", "wLS", "hLS", "whLS")
        }
    out["mean_fp_per_caption"] = np.mean([c["mean_fp_per_caption"] for c in per_seed_curves], axis=0).round(4).tolist()
    return out


def _find_run_json(runs_dir: Path, arch: str, seed: int, lr_mult: float | None, fraction: float) -> dict[str, Any] | None:
    if lr_mult is not None:
        p = runs_dir / f"{run_stem(arch, seed, lr_mult, fraction)}.json"
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    hits = sorted(runs_dir.glob(f"{arch}_s{seed}_lr*_f{fraction:g}.json"))
    return json.loads(hits[0].read_text(encoding="utf-8")) if hits else None


def _collect_data_amount(runs_dir: Path, chosen_lr: dict[str, float]) -> dict[str, list[dict[str, Any]]]:
    table: dict[str, list[dict[str, Any]]] = {}
    for arm in WAVE1_ARMS:
        lr_m = chosen_lr.get(arm)
        rows: list[dict[str, Any]] = []
        for frac in (*FRACTIONS, 1.0):
            js = _find_run_json(runs_dir, arm, 42, lr_m, frac)
            if js is None:
                continue
            vm = js["val_metrics"]
            rows.append({
                "fraction": frac,
                "n_train_rows": js.get("n_train_rows"),
                "best_epoch": js["best_epoch"],
                "selection_score": js["selection_score"],
                "rouge_l": vm["rouge_l"],
                "grounding_gap_rl": vm["grounding_gap_rl"],
                "defect_pct": vm["defect_pct"],
                "val_nats_per_word": js.get("val_nats_per_word"),
                "train_nats_per_word": js.get("train_nats_per_word"),
            })
        if rows:
            table[arm] = rows
    return table


def _collect_nats_by_epoch(run_jsons: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm, js_list in run_jsons.items():
        by_ep: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for js in js_list:
            for row in js.get("history", []):
                if "val_nats_per_word" in row and "train_nats_per_word" in row:
                    by_ep[int(row["epoch"])].append((float(row["train_nats_per_word"]), float(row["val_nats_per_word"])))
        out[arm] = [
            {
                "epoch": ep,
                "train_nats": round(float(np.mean([p[0] for p in pairs])), 4),
                "val_nats": round(float(np.mean([p[1] for p in pairs])), 4),
            }
            for ep, pairs in sorted(by_ep.items())
        ]
    return out


def _score_arm(
    arm: str,
    runs_dir: Path,
    chosen_lr: dict[str, float],
    va: dict[str, Any],
    scorers: list[Any],
    window: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[np.ndarray], list[dict[str, Any]]]:
    per_run, run_js, meteor_rows, pref_curves = [], [], [], []
    for seed in SEEDS:
        cp = runs_dir / f"captions_{arm}_s{seed}.json"
        if not cp.is_file():
            continue
        cap_obj = json.loads(cp.read_text(encoding="utf-8"))
        preds = cap_obj["fixed_val"]
        rep = full_report(preds, va, scorers, float(cap_obj["ms_per_person"]))
        _, per = coco_scores(preds, va["caps"], scorers)
        js = _find_run_json(runs_dir, arm, seed, chosen_lr.get(arm), 1.0)
        entry = {"seed": seed, **rep}
        if js is not None:
            entry["selection_score"] = js["selection_score"]
            entry["best_epoch"] = js["best_epoch"]
            entry["trained_params"] = js["trained_params"]
            entry["total_params"] = js["total_params"]
            run_js.append(js)
        per_run.append(entry)
        meteor_rows.append(per["METEOR"])
        if "prefixes" in cap_obj:
            pref_curves.append(_score_prefixes(cap_obj["prefixes"], va, scorers, window))
    return per_run, run_js, meteor_rows, pref_curves


def _compute_contrasts(
    per_run: dict[str, list[dict[str, Any]]],
    per_tube_meteor: dict[str, np.ndarray],
    session_keys: list[str],
    n_boot: int,
    boot_seed: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, arm_b, arm_a in CONTRASTS:
        if arm_a in per_tube_meteor and arm_b in per_tube_meteor:
            out[name] = evaluate_contrast(
                per_tube_meteor[arm_a],
                per_tube_meteor[arm_b],
                [float(r["METEOR"]) for r in per_run[arm_a]],
                [float(r["METEOR"]) for r in per_run[arm_b]],
                session_keys,
                n_boot=n_boot,
                seed=boot_seed,
            )
    return out


def build_stage1_report(
    runs_dir: Path,
    models_dir: Path,
    *,
    window: int = 3,
    n_boot: int = 2000,
    boot_seed: int = 0,
    scorers: list[Any] | None = None,
) -> dict[str, Any]:
    """Score all Stage-1 runs and assemble the full `STAGE1.json` structure."""
    va = load_fixed_val_meta(models_dir)
    sc = scorers if scorers is not None else _scorers()
    lr_path = runs_dir / "LR_CHOICE.json"
    lr_choice = json.loads(lr_path.read_text(encoding="utf-8")) if lr_path.is_file() else {}
    chosen_lr = {k: float(v) for k, v in lr_choice.get("chosen_lr", {}).items()}
    per_run, arm_summary, per_tube, prefix_curves, run_jsons, params_lat = {}, {}, {}, {}, {}, {}
    for arm in ARMS:
        runs, rjs, m_rows, p_curves = _score_arm(arm, runs_dir, chosen_lr, va, sc, window)
        if not runs:
            continue
        per_run[arm], arm_summary[arm], per_tube[arm] = runs, _summarize_metrics(runs), np.stack(m_rows, axis=0)
        if p_curves:
            prefix_curves[arm] = _average_prefix_curves(p_curves)
        if rjs:
            run_jsons[arm] = rjs
            params_lat[arm] = {
                "trained_params": int(rjs[0]["trained_params"]),
                "total_params": int(rjs[0]["total_params"]),
                "ms_per_person_batched": _mean_sd([float(r["ms_per_person_batched"]) for r in runs]),
            }
    return {
        "n_fixed_val": len(va["caps"]),
        "n_sessions": len(set(va["session_keys"])),
        "lr_choice": lr_choice,
        "arm_summary": arm_summary,
        "per_run": per_run,
        "contrasts": _compute_contrasts(per_run, per_tube, va["session_keys"], n_boot, boot_seed),
        "prefix_curves": prefix_curves,
        "data_amount": _collect_data_amount(runs_dir, chosen_lr),
        "nats_by_epoch": _collect_nats_by_epoch(run_jsons),
        "params_latency": params_lat,
    }


def _fmt_msd(d: dict[str, float]) -> str:
    return f"{d['mean']:.2f} ± {d['sd']:.2f}"


def _md_arm_and_contrasts(rep: dict[str, Any]) -> list[str]:
    lines = ["# Stage 1: Architecture Comparison (N4-Fixed-Val)", ""]
    lines.append(f"Fixed-Val tubes: {rep['n_fixed_val']} across {rep['n_sessions']} sessions.")
    lines += ["", "## Arm Summary (mean ± sd)", "",
              "| Arm | METEOR | BLEU-4 | ROUGE-L | CIDEr | gap_M | Halluc% | Defect% | Uniq | ms/p |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    arm_cols = (
        "METEOR", "Bleu_4", "ROUGE_L", "CIDEr", "gap_METEOR",
        "halluc_caption_pct", "defect_pct", "unique_ratio", "ms_per_person_batched",
    )
    for arm, s in rep["arm_summary"].items():
        lines.append(f"| {arm} | " + " | ".join(_fmt_msd(s[k]) for k in arm_cols) + " |")
    lines += ["", "## Primary Contrasts (METEOR, session_key bootstrap 95% CI)", "",
              "| Contrast | Mean Δ | Seed Δs | 95% CI | Claimed |", "|---|---:|---|---|---|"]
    for name, c in rep["contrasts"].items():
        ci = f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]"
        lines.append(f"| {name} | {c['mean_delta']:+.3f} | {c['seed_deltas']} | {ci} | {c['claimed']} |")
    return lines


def render_markdown(rep: dict[str, Any]) -> str:
    lines = _md_arm_and_contrasts(rep)
    lines += [
        "", "## Per-Run Fixed-Val Metrics", "",
        "| Arm | Seed | METEOR | BLEU-4 | ROUGE-L | CIDEr | Defect% | ms/p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, runs in rep["per_run"].items():
        for r in runs:
            vals = f"{r['METEOR']:.2f} | {r['Bleu_4']:.2f} | {r['ROUGE_L']:.2f} | {r['CIDEr']:.2f}"
            lines.append(f"| {arm} | {r['seed']} | {vals} | {r['defect_pct']:.2f} | {r['ms_per_person_batched']:.2f} |")
    lines += [
        "", "## Parameters and Latency", "",
        "| Arm | Trained Params | Total Params | Batched ms/person |",
        "|---|---:|---:|---:|",
    ]
    for arm, pl in rep["params_latency"].items():
        lines.append(f"| {arm} | {pl['trained_params']:,} | {pl['total_params']:,} | {_fmt_msd(pl['ms_per_person_batched'])} |")
    lines += ["", "## Prefix Live Score (METEOR LS / wLS at k=1..8)", "", "| Arm | k=1..8 LS | k=1..8 wLS |", "|---|---|---|"]
    for arm, pc in rep["prefix_curves"].items():
        lines.append(f"| {arm} | {pc['METEOR']['LS']} | {pc['METEOR']['wLS']} |")
    lines += [
        "", "## Data-Amount Table (seed 42, chosen LR)", "",
        "| Arm | Frac | Rows | Sel Score | ROUGE-L | Gap RL | Val nats/w |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, rows in rep["data_amount"].items():
        for r in rows:
            vals = f"{r['selection_score']:.2f} | {r['rouge_l']:.2f} | {r['grounding_gap_rl']:+.2f}"
            lines.append(f"| {arm} | {r['fraction']:g} | {r['n_train_rows']} | {vals} | {r['val_nats_per_word']} |")
    lines += ["", "## Train / Val Nats per Word by Epoch", ""]
    for arm, pts in rep["nats_by_epoch"].items():
        summary = ", ".join(f"ep{p['epoch']}:{p['train_nats']:.2f}/{p['val_nats']:.2f}" for p in pts)
        lines.append(f"- **{arm}**: {summary}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True, help="Kaggle runner output directory")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/pt_c1_arch")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "output/pt_n4_v5/models")
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=0)
    args = ap.parse_args()
    rep = build_stage1_report(args.runs, args.models_dir, window=args.window, n_boot=args.n_boot, boot_seed=args.boot_seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "STAGE1.json").write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    (args.out_dir / "STAGE1.md").write_text(render_markdown(rep), encoding="utf-8", newline="\n")
    print(f"wrote {args.out_dir / 'STAGE1.json'} and {args.out_dir / 'STAGE1.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
