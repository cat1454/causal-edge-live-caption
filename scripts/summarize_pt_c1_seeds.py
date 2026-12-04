"""Seed repeats of the two leading C1 configs (handoff 02/12 §7.1): mean ± std of the selected dev row over 3 seeds
and the final config choice.

Choice rule (fixed before the seeds were read): keep the simpler config without the grounding margin unless the
main config beats it by more than one pooled standard deviation on dev LS-METEOR or on the dev METEOR grounding gap.

  python -m scripts.summarize_pt_c1_seeds            # writes output/pt_c1/SEEDS_SUMMARY.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"nomargin": ["e4a_no_margin", "nomargin_s11", "nomargin_s22"], "main": ["run02_ep4", "main_s11", "main_s22"]}
METRICS = ("ls_bleu1", "ls_meteor", "ls_rougel", "gap_meteor", "gap_rougel", "dev_nll_gap", "uniq_ratio")
FLAGS = {"nomargin": ["--epochs", "4", "--margin-weight", "0"], "main": ["--epochs", "4"]}
IGNORED_ARGS = {"seed", "out_dir"}


def _with_defaults(args: dict) -> dict:
    """Run args with trainer defaults filled in: runs started before a flag existed (e.g. the E5 prefix flags,
    off by default) did not record it, but trained with its default value."""
    from scripts.train_pt_c1 import build_arg_parser

    defaults = {a.dest: a.default for a in build_arg_parser()._actions if a.dest != "help"}
    return {k: v for k, v in {**defaults, **args}.items() if k not in IGNORED_ARGS}


def load_runs(root: Path, names: list[str]) -> list[dict]:
    out = []
    for name in names:
        path = root / name / "result.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing (seed run not finished?)")
        res = json.loads(path.read_text(encoding="utf-8"))
        if res.get("best") is None:
            raise ValueError(f"{name}: no eligible epoch")
        out.append({"name": name, "best": res["best"], "args": res["args"]})
    base = _with_defaults(out[0]["args"])
    for run in out[1:]:
        other = _with_defaults(run["args"])
        diff = sorted(k for k in base.keys() | other.keys() if base.get(k) != other.get(k))
        if diff:
            raise ValueError(f"{run['name']} differs from {out[0]['name']} beyond the seed: {diff}")
    return out


def mean_std(values: list[float]) -> dict[str, float]:
    return {"mean": round(statistics.fmean(values), 3), "std": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
            "values": values}


def summarize(runs: list[dict]) -> dict[str, dict]:
    return {m: mean_std([float(r["best"][m]) for r in runs]) for m in METRICS}


def choose(stats: dict[str, dict[str, dict]]) -> tuple[str, dict[str, float]]:
    """'main' only if it beats 'nomargin' by more than the pooled std on LS-METEOR or on gap METEOR."""
    margins = {}
    for m in ("ls_meteor", "gap_meteor"):
        a, b = stats["main"][m], stats["nomargin"][m]
        pooled = ((a["std"] ** 2 + b["std"] ** 2) / 2) ** 0.5
        margins[m] = round((a["mean"] - b["mean"]) - pooled, 3)
    return ("main" if any(v > 0 for v in margins.values()) else "nomargin"), margins


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT / "output/pt_c1")
    args = ap.parse_args(argv)
    runs = {cfg: load_runs(args.root, names) for cfg, names in RUNS.items()}
    stats = {cfg: summarize(r) for cfg, r in runs.items()}
    chosen, margins = choose(stats)
    report = {"runs": {cfg: [{"name": r["name"], "seed": r["args"]["seed"], "epoch": r["best"]["epoch"]} for r in rs]
                       for cfg, rs in runs.items()},
              "dev_best_row": stats, "main_minus_nomargin_minus_pooled_std": margins, "chosen": chosen,
              "chosen_flags": FLAGS[chosen], "canonical_run": RUNS[chosen][0]}
    (args.root / "SEEDS_SUMMARY.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    (args.root / "SEEDS_CHOSEN_FLAGS.txt").write_text(" ".join(FLAGS[chosen]) + "\n", encoding="utf-8")
    for cfg in RUNS:
        s = stats[cfg]
        print(f"[seeds] {cfg}: LS-METEOR {s['ls_meteor']['mean']} ± {s['ls_meteor']['std']}, "
              f"gap METEOR {s['gap_meteor']['mean']} ± {s['gap_meteor']['std']}", flush=True)
    print(f"[seeds] chosen: {chosen} {margins}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
