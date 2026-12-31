"""Hypothesis `v6-noctx` — Train & compare `C1-Person` (`DistilGPT-2`) without the 1024-d context CLIP branch.

Trains on the exact same frozen `N4-v5` stratified train split and evaluates strictly on frozen `N4-Fixed-Val`
across seeds `42, 102, 202` for seed-for-seed comparison against `C1-Person v5 (distilgpt2)`.
NEVER touches the Locked-Test split (`te_*`).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from torch import nn

from online_lvc_pt.c1_person_qwen25 import CausalPersonPrefixLM
from scripts.train_pt_c1_person_v5 import load_packed_cache, log, train_one_backbone

ROOT = Path(__file__).resolve().parents[1]
BACKBONE_TAG = "distilgpt2"
CKPT_STEM = "c1_person_v6noctx"
DISTILGPT2_HIDDEN_SIZE = 768
DELTA_KEYS = ("rouge_l", "grounding_gap_rl", "defect_pct", "selection_score")
METRIC_KEYS = (
    "rouge_l",
    "grounding_gap_rl",
    "unique_ratio",
    "clarity_acc",
    "defect_pct",
    "red_mention_pct",
    "small_obj_pct",
    "ms_per_person",
    "selection_score",
)


class _StubLM(nn.Module):
    """Minimal LM stub exposing `config.hidden_size` for offline adapter parameter counting."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)


def selection_score(metrics: dict[str, Any]) -> float:
    """Fixed-Val selection score matching `train_pt_c1_person_v5.py`."""
    return float(metrics["rouge_l"]) + 0.5 * float(metrics["grounding_gap_rl"]) - 0.5 * float(metrics["defect_pct"])


def adapter_param_count(*, use_ctx: bool, lm_hidden_size: int = DISTILGPT2_HIDDEN_SIZE) -> int:
    """Count trainable non-LM adapter parameters for `CausalPersonPrefixLM`."""
    model = CausalPersonPrefixLM(
        _StubLM(lm_hidden_size),
        d_vis=384,
        n_heads=6,
        enc_layers=2,
        pose_dim=93,
        use_ctx=use_ctx,
    )
    return sum(p.numel() for n, p in model.named_parameters() if not n.startswith("lm.") and p.requires_grad)


def load_v5_distilgpt2_runs(data_dir: Path) -> dict[int, dict[str, Any]]:
    """Read v5 `distilgpt2` Fixed-Val runs indexed by seed from `C1_PERSON_V5_REPORT.json`."""
    report_path = data_dir / "C1_PERSON_V5_REPORT.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing v5 report: {report_path}")
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    by_seed: dict[int, dict[str, Any]] = {}
    for run in raw.get("runs", []):
        if run.get("backbone_tag") == BACKBONE_TAG:
            by_seed[int(run["seed"])] = run
    return by_seed


def _load_saved_v6_run(out_dir: Path, seed: int) -> dict[str, Any]:
    """Load run summary from an existing `v6-noctx` checkpoint without loading training data."""
    ckpt_path = out_dir / f"{CKPT_STEM}_{BACKBONE_TAG}_s{seed}.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing v6-noctx checkpoint for seed={seed}: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return {
        "backbone_tag": str(ck["backbone_tag"]),
        "seed": int(ck["seed"]),
        "best_epoch": int(ck["best_epoch"]),
        "causality_diff": float(ck["causality_diff"]),
        "weight_delta": float(ck["weight_delta"]),
        "val_metrics": dict(ck["val_metrics"]),
        "ckpt_path": str(ckpt_path),
    }


def _load_train_val_data(data_dir: Path) -> dict[str, Any]:
    """Load packed `N4-v5` cache and drop Locked-Test (`te_*`) arrays immediately."""
    cached = load_packed_cache(data_dir)
    return {k: v for k, v in cached.items() if not k.startswith("te_")}


def _mean_metrics(items: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, float]:
    if not items:
        return {}
    out: dict[str, float] = {}
    for key in keys:
        vals = [float(item[key]) for item in items if key in item]
        if vals:
            out[key] = round(float(np.mean(vals)), 4)
    return out


def _with_selection_score(metrics: dict[str, Any]) -> dict[str, Any]:
    return {**metrics, "selection_score": round(selection_score(metrics), 4)}


def build_comparison_report(
    v6_runs: list[dict[str, Any]],
    v5_by_seed: dict[int, dict[str, Any]],
    *,
    elapsed_min: float,
) -> dict[str, Any]:
    """Assemble seed-for-seed comparison JSON against `v5` `distilgpt2` on `N4-Fixed-Val`."""
    params_v5 = adapter_param_count(use_ctx=True)
    params_v6 = adapter_param_count(use_ctx=False)

    per_seed: list[dict[str, Any]] = []
    v6_metrics_list: list[dict[str, Any]] = []
    v5_metrics_list: list[dict[str, Any]] = []
    deltas_list: list[dict[str, float]] = []

    for run in v6_runs:
        seed = int(run["seed"])
        v6_m = _with_selection_score(run["val_metrics"])
        v6_metrics_list.append(v6_m)

        v5_run = v5_by_seed.get(seed)
        if v5_run is not None:
            v5_m = _with_selection_score(v5_run["val_metrics"])
            v5_metrics_list.append(v5_m)
            delta = {k: round(float(v6_m[k]) - float(v5_m[k]), 4) for k in DELTA_KEYS}
            deltas_list.append(delta)
            v5_entry: dict[str, Any] | None = {
                "best_epoch": int(v5_run["best_epoch"]),
                "causality_diff": float(v5_run["causality_diff"]),
                "weight_delta": float(v5_run["weight_delta"]),
                "val_metrics": v5_m,
            }
        else:
            v5_entry = None
            delta = None

        per_seed.append(
            {
                "seed": seed,
                "v6_noctx": {
                    "best_epoch": int(run["best_epoch"]),
                    "causality_diff": float(run["causality_diff"]),
                    "weight_delta": float(run["weight_delta"]),
                    "ckpt_path": run["ckpt_path"],
                    "val_metrics": v6_m,
                },
                "v5_distilgpt2": v5_entry,
                "delta_v6_minus_v5": delta,
            }
        )

    return {
        "hypothesis": "v6-noctx",
        "backbone_tag": BACKBONE_TAG,
        "ckpt_stem": CKPT_STEM,
        "model_kwargs": {"use_ctx": False},
        "eval_split": "N4-Fixed-Val",
        "locked_test_touched": False,
        "elapsed_min": round(elapsed_min, 2),
        "trainable_adapter_params": {
            "v5_use_ctx_true": params_v5,
            "v6_noctx_use_ctx_false": params_v6,
            "delta": params_v6 - params_v5,
        },
        "per_seed": per_seed,
        "mean_over_seeds": {
            "v6_noctx": _mean_metrics(v6_metrics_list, METRIC_KEYS),
            "v5_distilgpt2": _mean_metrics(v5_metrics_list, METRIC_KEYS),
            "delta_v6_minus_v5": _mean_metrics(deltas_list, DELTA_KEYS),
        },
    }


def _fmt_metric_row(variant: str, seed_lbl: str, ep_lbl: str, m: dict[str, Any]) -> str:
    return (
        f"| `{variant}` | {seed_lbl} | {ep_lbl} | {m['rouge_l']:.2f} | {m['grounding_gap_rl']:+.2f} "
        f"| {m['unique_ratio']:.3f} | {m['clarity_acc']:.1f}% | {m['defect_pct']:.2f}% "
        f"| {m['red_mention_pct']:.1f}% | {m['small_obj_pct']:.1f}% | {m['ms_per_person']:.1f} "
        f"| {m['selection_score']:.2f} |"
    )


def format_report_markdown(report: dict[str, Any]) -> str:
    """Render Markdown comparison table for `C1_PERSON_V6_NOCTX_REPORT.md`."""
    ap = report["trainable_adapter_params"]
    lines = [
        "# Hypothesis `v6-noctx` vs `v5` (`DistilGPT-2`) — Frozen `N4-Fixed-Val` Comparison",
        "",
        "- **Selection score:** `rouge_l + 0.5 * grounding_gap_rl - 0.5 * defect_pct`",
        (
            f"- **Trainable adapter params:** `v5` (`use_ctx=True`) = `{ap['v5_use_ctx_true']:,}` | "
            f"`v6-noctx` (`use_ctx=False`) = `{ap['v6_noctx_use_ctx_false']:,}` | "
            f"delta = `{ap['delta']:+,}`"
        ),
        "- **Locked-Test (`te_*`):** untouched (`False`).",
        "",
        "## 1. Per-Seed & Mean Results on Frozen `N4-Fixed-Val`",
        "",
        "| Variant | Seed | Ep | RL | Gap RL | Uniq | Clarity% | Defect% | Red% | SmallObj% | ms/person | SelScore |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["per_seed"]:
        sd = str(row["seed"])
        if row["v5_distilgpt2"] is not None:
            v5 = row["v5_distilgpt2"]
            lines.append(_fmt_metric_row("v5 (use_ctx=True)", sd, str(v5["best_epoch"]), v5["val_metrics"]))
        v6 = row["v6_noctx"]
        lines.append(_fmt_metric_row("v6-noctx (use_ctx=False)", sd, str(v6["best_epoch"]), v6["val_metrics"]))

    means = report["mean_over_seeds"]
    if means["v5_distilgpt2"]:
        lines.append(_fmt_metric_row("v5 MEAN", "mean", "—", means["v5_distilgpt2"]))
    if means["v6_noctx"]:
        lines.append(_fmt_metric_row("v6-noctx MEAN", "mean", "—", means["v6_noctx"]))

    lines.extend(
        [
            "",
            "## 2. Per-Seed Delta (`v6-noctx` minus `v5`)",
            "",
            "| Seed | Δ ROUGE-L | Δ Grounding Gap RL | Δ Defect% | Δ Selection Score |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["per_seed"]:
        d = row["delta_v6_minus_v5"]
        if d is None:
            lines.append(f"| {row['seed']} | — | — | — | — |")
        else:
            lines.append(
                f"| {row['seed']} | {d['rouge_l']:+.2f} | {d['grounding_gap_rl']:+.2f} "
                f"| {d['defect_pct']:+.2f} | {d['selection_score']:+.2f} |"
            )
    md_mean = means["delta_v6_minus_v5"]
    if md_mean:
        lines.append(
            f"| **mean** | **{md_mean['rouge_l']:+.2f}** | **{md_mean['grounding_gap_rl']:+.2f}** "
            f"| **{md_mean['defect_pct']:+.2f}** | **{md_mean['selection_score']:+.2f}** |"
        )
    return "\n".join(lines) + "\n"


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train & compare C1-Person v6-noctx (DistilGPT-2) on frozen N4-v5 data.")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "output/pt_n4_v5/models")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/pt_n4_v6/models")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 102, 202])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--only-seed", type=int, default=None, help="Train one seed in this process and exit")
    ap.add_argument("--report-only", action="store_true", help="Assemble comparison report from saved checkpoints")
    args = ap.parse_args()
    if args.only_seed is not None and args.report_only:
        ap.error("--only-seed and --report-only cannot be used together")
    return args


def main() -> int:
    args = _parse_args()
    t0 = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.only_seed is not None:
        data = _load_train_val_data(args.data_dir)
        train_one_backbone(
            BACKBONE_TAG,
            args.only_seed,
            data,
            args.out_dir,
            epochs=args.epochs,
            device=device,
            model_kwargs={"use_ctx": False},
            ckpt_stem=CKPT_STEM,
        )
        return 0

    if args.report_only:
        v6_runs = [_load_saved_v6_run(args.out_dir, seed) for seed in args.seeds]
    else:
        data = _load_train_val_data(args.data_dir)
        v6_runs = [
            train_one_backbone(
                BACKBONE_TAG,
                seed,
                data,
                args.out_dir,
                epochs=args.epochs,
                device=device,
                model_kwargs={"use_ctx": False},
                ckpt_stem=CKPT_STEM,
            )
            for seed in args.seeds
        ]

    v5_by_seed = load_v5_distilgpt2_runs(args.data_dir)
    report = build_comparison_report(v6_runs, v5_by_seed, elapsed_min=(time.monotonic() - t0) / 60.0)
    json_path = args.out_dir / "C1_PERSON_V6_NOCTX_REPORT.json"
    md_path = args.out_dir / "C1_PERSON_V6_NOCTX_REPORT.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(format_report_markdown(report), encoding="utf-8")
    log(f"[C1P-V6-NOCTX DONE] Wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
