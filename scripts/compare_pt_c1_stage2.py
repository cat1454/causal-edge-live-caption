"""CPU scorer and report builder for Stage-2 CLIP top-2 fine-tuning (`STAGE2.json` + `STAGE2.md`).

Reuses `scripts/compare_pt_c1_arch.py` (scoring, session_key bootstrap 2000 draws, seed sign rule),
applies all four adopt rules of `CRITERIA_STAGE2.json`, and emits ADOPT or REJECT plus per-source
METEOR (`ava`/`charades`/`meva`/`local`) and the Part-1 crop check table. Never opens Locked-Test.

  CUDA_VISIBLE_DEVICES=-1 python -m scripts.compare_pt_c1_stage2 --runs output/pt_c1_stage2/kaggle_out/out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from online_lvc_pt.c1_crop_recut import SOURCES
from scripts.compare_pt_c1_arch import (
    SEEDS,
    _average_prefix_curves,
    _fmt_msd,
    _mean_sd,
    _score_prefixes,
    _summarize_metrics,
    evaluate_contrast,
    load_fixed_val_meta,
)
from scripts.densevid_eval_py3 import _scorers
from scripts.eval_pt_c1_person_v5_paper_suite import coco_scores, full_report

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("D_cliptune", "D_control")
MAX_HALLUC_INCREASE = 1.0
MAX_CAUSALITY_DIFF = 1e-5


def canonical_source(row: dict[str, Any]) -> str:
    """Map a Fixed-Val manifest row to one of `ava`, `charades`, `meva`, `local`."""
    src = str(row.get("source", "")).lower()
    dom = str(row.get("domain", "")).lower()
    if src in SOURCES:
        return src
    if src.startswith("ava") or dom.startswith("ava"):
        return "ava"
    if src.startswith("charades") or dom.startswith("charades"):
        return "charades"
    if src.startswith("local") or dom in ("kitchen_cctv", "meva_open", "cafe_pilot"):
        return "local"
    if src.startswith("meva") or dom.startswith("meva"):
        return "meva"
    return src or dom or "unknown"


def load_fixed_val_sources(models_dir: Path) -> list[str]:
    """Read canonical source labels from `n4_fixed_val_manifest.jsonl` (never touches Locked-Test)."""
    man_path = models_dir / "n4_fixed_val_manifest.jsonl"
    rows = [json.loads(ln) for ln in man_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [canonical_source(r) for r in rows]


def evaluate_stage2_verdict(
    per_tube_ctrl: np.ndarray, per_tube_tune: np.ndarray, corpus_ctrl: list[float], corpus_tune: list[float],
    session_keys: list[str], *, halluc_ctrl: list[float], halluc_tune: list[float],
    causality_ctrl: list[float], causality_tune: list[float], clip_delta_ctrl: list[float],
    clip_delta_tune: list[float], n_boot: int = 2000, boot_seed: int = 0,
) -> dict[str, Any]:
    """Apply all four `CRITERIA_STAGE2.json` adopt rules and return `ADOPT` or `REJECT` with details."""
    contrast = evaluate_contrast(
        per_tube_ctrl, per_tube_tune, corpus_ctrl, corpus_tune, session_keys, n_boot=n_boot, seed=boot_seed
    )
    all_pos = len(contrast["seed_deltas"]) == 3 and all(d > 0.0 for d in contrast["seed_deltas"])
    ci_pos = float(contrast["ci95"][0]) > 0.0
    halluc_diff = round(float(np.mean(halluc_tune) - np.mean(halluc_ctrl)), 3)
    all_caus = [*causality_ctrl, *causality_tune]
    max_caus = float(max(all_caus)) if all_caus else float("inf")
    rules = {
        "better_than_control": {
            "pass": bool(all_pos and ci_pos), "all_3_seeds_positive": all_pos, "ci95_above_zero": ci_pos,
            "mean_delta": contrast["mean_delta"], "seed_deltas": contrast["seed_deltas"], "ci95": contrast["ci95"],
        },
        "no_more_hallucination": {
            "pass": bool(len(halluc_tune) == 3 and len(halluc_ctrl) == 3 and halluc_diff <= MAX_HALLUC_INCREASE),
            "halluc_diff_pts": halluc_diff, "limit_pts": MAX_HALLUC_INCREASE,
            "D_cliptune_mean": round(float(np.mean(halluc_tune)), 3), "D_control_mean": round(float(np.mean(halluc_ctrl)), 3),
        },
        "causal": {
            "pass": bool(len(causality_tune) == 3 and len(causality_ctrl) == 3 and all(c < MAX_CAUSALITY_DIFF for c in all_caus)),
            "max_diff": max_caus, "limit": MAX_CAUSALITY_DIFF,
            "D_cliptune": [float(x) for x in causality_tune], "D_control": [float(x) for x in causality_ctrl],
        },
        "really_tuned": {
            "pass": bool(
                len(clip_delta_tune) == 3 and all(float(d) > 0.0 for d in clip_delta_tune)
                and len(clip_delta_ctrl) == 3 and all(float(d) == 0.0 for d in clip_delta_ctrl)
            ),
            "D_cliptune_deltas": [float(x) for x in clip_delta_tune], "D_control_deltas": [float(x) for x in clip_delta_ctrl],
        },
    }
    return {"verdict": "ADOPT" if all(r["pass"] for r in rules.values()) else "REJECT", "rules": rules, "contrast": contrast}


def _score_arm(
    arm: str, runs_dir: Path, va: dict[str, Any], sources: list[str], scorers: list[Any], window: int
) -> tuple[list[dict[str, Any]], list[np.ndarray], list[dict[str, Any]], dict[str, list[float]]]:
    per_run, meteor_rows, pref_curves = [], [], []
    src_meteors: dict[str, list[float]] = {s: [] for s in SOURCES}
    for seed in SEEDS:
        cp, jp = runs_dir / f"captions_{arm}_s{seed}.json", runs_dir / f"{arm}_s{seed}.json"
        if not (cp.is_file() and jp.is_file()):
            continue
        cap_obj = json.loads(cp.read_text(encoding="utf-8"))
        js = json.loads(jp.read_text(encoding="utf-8"))
        preds = cap_obj["fixed_val"]
        rep = full_report(preds, va, scorers, float(cap_obj["ms_per_person"]))
        _, per = coco_scores(preds, va["caps"], scorers)
        epochs = max(1, int(js.get("settings", {}).get("epochs", 6)))
        entry = {
            "seed": seed, **rep, "selection_score": float(js["selection_score"]), "best_epoch": int(js["best_epoch"]),
            "causality_diff": float(js["causality_diff"]), "clip_weight_delta": float(js["clip_weight_delta"]),
            "captioner_weight_delta": float(js["captioner_weight_delta"]), "minutes": float(js["minutes"]),
            "minutes_per_epoch": round(float(js["minutes"]) / epochs, 3),
            "peak_mem_mb": float(js.get("peak_mem_mb", 0.0)), "dropped_train_tubes": int(js.get("dropped_train_tubes", 0)),
            "ms_per_person_clip": float(cap_obj.get("ms_per_person_clip", js.get("ms_per_person_clip", 0.0))),
            "ms_per_person_captioner": float(cap_obj.get("ms_per_person_captioner", js.get("ms_per_person_captioner", 0.0))),
        }
        per_run.append(entry)
        meteor_rows.append(per["METEOR"])
        if "prefixes" in cap_obj:
            pref_curves.append(_score_prefixes(cap_obj["prefixes"], va, scorers, window))
        for src in SOURCES:
            idxs = [i for i, s in enumerate(sources) if s == src]
            if idxs:
                sc_sub, _ = coco_scores([preds[i] for i in idxs], [va["caps"][i] for i in idxs], scorers)
                src_meteors[src].append(float(sc_sub["METEOR"]))
    return per_run, meteor_rows, pref_curves, src_meteors


def _summarize_per_source(src_by_arm: dict[str, dict[str, list[float]]], sources: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for src in SOURCES:
        n_src = sum(1 for s in sources if s == src)
        entry: dict[str, Any] = {"n_tubes": n_src}
        for arm in ARMS:
            vals = src_by_arm.get(arm, {}).get(src, [])
            if vals:
                entry[arm] = _mean_sd(vals)
        if "D_cliptune" in entry and "D_control" in entry:
            entry["delta"] = round(entry["D_cliptune"]["mean"] - entry["D_control"]["mean"], 3)
        out[src] = entry
    return out


def build_stage2_report(
    runs_dir: Path,
    models_dir: Path,
    *,
    crop_check_path: Path | None = None,
    window: int = 3,
    n_boot: int = 2000,
    boot_seed: int = 0,
    scorers: list[Any] | None = None,
) -> dict[str, Any]:
    """Score Stage-2 runs on Fixed-Val, apply `CRITERIA_STAGE2.json` adopt rules, and build `STAGE2.json`."""
    va = load_fixed_val_meta(models_dir)
    sources = load_fixed_val_sources(models_dir)
    if len(sources) != len(va["caps"]):
        raise ValueError(f"Source len {len(sources)} != Fixed-Val len {len(va['caps'])}")
    sc = scorers if scorers is not None else _scorers()
    per_run, arm_summary, per_tube, prefix_curves, src_by_arm = {}, {}, {}, {}, {}
    for arm in ARMS:
        runs, m_rows, p_curves, sm = _score_arm(arm, runs_dir, va, sources, sc, window)
        if runs:
            per_run[arm], arm_summary[arm], per_tube[arm] = runs, _summarize_metrics(runs), np.stack(m_rows, axis=0)
            src_by_arm[arm] = sm
            if p_curves:
                prefix_curves[arm] = _average_prefix_curves(p_curves)

    if "D_cliptune" not in per_run or "D_control" not in per_run:
        raise FileNotFoundError(f"Missing completed runs for one or both arms in {runs_dir}: found {list(per_run)}")
    decision = evaluate_stage2_verdict(
        per_tube["D_control"], per_tube["D_cliptune"],
        [float(r["METEOR"]) for r in per_run["D_control"]], [float(r["METEOR"]) for r in per_run["D_cliptune"]],
        va["session_keys"],
        halluc_ctrl=[float(r["halluc_caption_pct"]) for r in per_run["D_control"]],
        halluc_tune=[float(r["halluc_caption_pct"]) for r in per_run["D_cliptune"]],
        causality_ctrl=[float(r["causality_diff"]) for r in per_run["D_control"]],
        causality_tune=[float(r["causality_diff"]) for r in per_run["D_cliptune"]],
        clip_delta_ctrl=[float(r["clip_weight_delta"]) for r in per_run["D_control"]],
        clip_delta_tune=[float(r["clip_weight_delta"]) for r in per_run["D_cliptune"]],
        n_boot=n_boot, boot_seed=boot_seed,
    )
    chk_p = crop_check_path or (runs_dir / "CROP_CHECK.json")
    crop_check = json.loads(chk_p.read_text(encoding="utf-8")) if chk_p.is_file() else {}
    return {
        "verdict": decision["verdict"], "rules": decision["rules"], "contrast": decision["contrast"],
        "n_fixed_val": len(va["caps"]), "n_sessions": len(set(va["session_keys"])),
        "arm_summary": arm_summary, "per_run": per_run, "prefix_curves": prefix_curves,
        "per_source_meteor": _summarize_per_source(src_by_arm, sources), "crop_check": crop_check,
    }


def _md_header_and_rules(rep: dict[str, Any]) -> list[str]:
    lines = [
        f"# Stage 2: CLIP Top-2 Fine-Tuning vs Frozen Control — Verdict: **{rep['verdict']}**", "",
        f"Fixed-Val tubes: {rep['n_fixed_val']} across {rep['n_sessions']} sessions.", "",
        "## Adopt Rules (`CRITERIA_STAGE2.json`)", "", "| Rule | Pass | Details |", "|---|---|---|",
    ]
    r = rep["rules"]
    b = r["better_than_control"]
    ci = f"[{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]"
    lines.append(f"| better_than_control | {b['pass']} | mean Δ={b['mean_delta']:+.3f}, seeds={b['seed_deltas']}, CI95={ci} |")
    h = r["no_more_hallucination"]
    lines.append(f"| no_more_hallucination | {h['pass']} | Δ={h['halluc_diff_pts']:+.3f} pts (limit ≤ +{h['limit_pts']:.1f}) |")
    c = r["causal"]
    lines.append(f"| causal | {c['pass']} | max diff={c['max_diff']:.2e} (limit < {c['limit']:.0e}) |")
    t = r["really_tuned"]
    lines.append(f"| really_tuned | {t['pass']} | D_cliptune={t['D_cliptune_deltas']}, D_control={t['D_control_deltas']} |")
    return lines


def _md_tables(rep: dict[str, Any]) -> list[str]:
    lines = [
        "", "## Arm Summary (mean ± sd, Report-Only Metrics)", "",
        "| Arm | METEOR | BLEU-4 | ROUGE-L | CIDEr | gap_M | Halluc% | Defect% | Uniq | ms/p | min/ep |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    cols = (
        "METEOR", "Bleu_4", "ROUGE_L", "CIDEr", "gap_METEOR",
        "halluc_caption_pct", "defect_pct", "unique_ratio", "ms_per_person_batched", "minutes_per_epoch",
    )
    for arm, s in rep["arm_summary"].items():
        lines.append(f"| {arm} | " + " | ".join(_fmt_msd(s[k]) for k in cols) + " |")
    lines += [
        "", "## METEOR by Source (Fixed-Val)", "",
        "| Source | Tubes | D_cliptune | D_control | Δ |", "|---|---:|---:|---:|---:|",
    ]
    for src, row in rep["per_source_meteor"].items():
        t_s = _fmt_msd(row["D_cliptune"]) if "D_cliptune" in row else "-"
        c_s = _fmt_msd(row["D_control"]) if "D_control" in row else "-"
        d_s = f"{row['delta']:+.3f}" if "delta" in row else "-"
        lines.append(f"| {src} | {row['n_tubes']} | {t_s} | {c_s} | {d_s} |")
    lines += ["", "## Prefix Live Score (METEOR LS / wLS at k=1..8)", "", "| Arm | k=1..8 LS | k=1..8 wLS |", "|---|---|---|"]
    for arm, pc in rep["prefix_curves"].items():
        lines.append(f"| {arm} | {pc['METEOR']['LS']} | {pc['METEOR']['wLS']} |")
    return lines


def _md_crop_check(rep: dict[str, Any]) -> list[str]:
    chk = rep.get("crop_check") or {}
    by_src = chk.get("by_source") or {}
    lines = ["", "## Part-1 Crop Check Table", ""]
    if not by_src:
        return lines + ["(No `CROP_CHECK.json` attached.)"]
    gate = chk.get("gate", {})
    lines.append(f"Gate: **{gate.get('decision', 'UNKNOWN')}** | dropped train tubes (<0.80): {chk.get('total_dropped_tr_below_080', 0)}")
    lines += [
        "", "| Source | Tubes | Failed | Tight Med | Tight p5 | Tight <0.95 | Ctx Med | Ctx p5 | Dropped tr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for src, st in sorted(by_src.items()):
        lines.append(
            f"| {src} | {st.get('tubes', 0)} | {st.get('failed_tubes', 0)} | {st.get('tight_median')} | "
            f"{st.get('tight_p5')} | {st.get('tight_share_below_095')} | {st.get('ctx_median')} | "
            f"{st.get('ctx_p5')} | {st.get('dropped_tr_below_080', 0)} |"
        )
    return lines


def render_markdown(rep: dict[str, Any]) -> str:
    return "\n".join([*_md_header_and_rules(rep), *_md_tables(rep), *_md_crop_check(rep)]) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True, help="Stage-2 Kaggle runner output directory")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/pt_c1_arch")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "output/pt_n4_v5/models")
    ap.add_argument("--crop-check", type=Path, default=None)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=0)
    args = ap.parse_args()
    rep = build_stage2_report(
        args.runs, args.models_dir, crop_check_path=args.crop_check,
        window=args.window, n_boot=args.n_boot, boot_seed=args.boot_seed,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "STAGE2.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    (args.out_dir / "STAGE2.md").write_text(render_markdown(rep), encoding="utf-8", newline="\n")
    print(f"verdict={rep['verdict']} -> {args.out_dir / 'STAGE2.json'} and STAGE2.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
