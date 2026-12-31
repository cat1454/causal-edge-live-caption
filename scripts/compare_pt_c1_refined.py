"""Compare refined C1-Person runs (1A + 2A) against Stage-1 A_gru/B_transformer on Fixed-Val + WiMANS + MSR-VTT.

CPU-only (`CUDA_VISIBLE_DEVICES=-1`). Never touches N4-Locked-Test (`te_*`).
Reuses `load_fixed_val_meta`, `_scorers`, `full_report` from `compare_pt_c1_arch.py` & `eval_pt_c1_person_v5_paper_suite.py`.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

from scripts.compare_pt_c1_arch import load_fixed_val_meta
from scripts.densevid_eval_py3 import StandardCider, _scorers
from scripts.eval_pt_c1_person_v5_paper_suite import full_report, hallucinated_mentions
from scripts.train_pt_c1_person_gpt2 import grammar_defect_diagnostics

ROOT = Path(__file__).resolve().parents[1]
V5_DIR = ROOT / "output/pt_n4_v5/models"
STAGE1_OUT = ROOT / "output/pt_c1_arch/kaggle_out/out"
REFINED_OUT = ROOT / "output/pt_c1_refined/kaggle_out/out"
REPORT_DIR = ROOT / "output/pt_c1_refined"
MSRVTT_JL = ROOT / "output/pt_msrvtt_one_person/test_set.jsonl"
SUMMARY_KEYS = (
    "METEOR",
    "Bleu_4",
    "ROUGE_L",
    "CIDEr",
    "gap_METEOR",
    "halluc_caption_pct",
    "defect_pct",
    "unique_ratio",
    "val_nats",
    "wimans_macro",
    "wimans_walk",
    "msrvtt_false_fall_pct",
)


def _agg_mean_sd(items: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for k in keys:
        vals = [float(x[k]) for x in items if k in x and x[k] is not None]
        if not vals:
            continue
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out[k] = f"{mu:.2f} ± {sd:.2f}"
    return out


def _build_scorers() -> tuple[list[Any], bool]:
    if shutil.which("java"):
        return _scorers(), True
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.rouge.rouge import Rouge

    return [(Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]), (Rouge(), "ROUGE_L"), (StandardCider(), "CIDEr")], False


_TOK_RX = re.compile(r"[a-z0-9]+")


def _py_tok_map(texts: list[str]) -> dict[int, list[str]]:
    return {i: [" ".join(_TOK_RX.findall(t.lower())) or "."] for i, t in enumerate(texts)}


def _score_fixed_val(preds: list[str], fv_data: dict[str, Any], scorers: list[Any], ms: float, has_java: bool) -> dict[str, Any]:
    if has_java:
        rep = full_report(preds, fv_data, scorers, ms)
        return {
            "Bleu_4": rep.get("Bleu_4"),
            "METEOR": rep.get("METEOR"),
            "ROUGE_L": rep.get("ROUGE_L"),
            "CIDEr": rep.get("CIDEr"),
            "gap_METEOR": rep.get("gap_METEOR"),
            "gap_ROUGE_L": rep.get("gap_ROUGE_L"),
            "halluc_caption_pct": rep.get("halluc_caption_pct"),
            "defect_pct": rep.get("defect_pct"),
            "unique_ratio": rep.get("unique_ratio"),
            "ms_per_person": rep.get("ms_per_person"),
        }
    refs = fv_data["caps"]
    tok_res = _py_tok_map(preds)
    tok_gts = _py_tok_map(refs)
    out_s: dict[str, float] = {}
    for scorer, method in scorers:
        sc, _ = scorer.compute_score(tok_gts, tok_res)
        if isinstance(method, list):
            for m, v in zip(method, sc, strict=True):
                out_s[m] = float(v)
        else:
            out_s[method] = float(sc)
    # Shuffled ROUGE-L gap (same deterministic roll)
    tok_shuf = _py_tok_map(refs[1:] + refs[:1])
    rl_shuf = float(scorers[1][0].compute_score(tok_shuf, tok_res)[0])
    halluc = [hallucinated_mentions(p, r, c) > 0 for p, r, c in zip(preds, refs, fv_data["coco_names"], strict=True)]
    def_diag = grammar_defect_diagnostics(preds)
    return {
        "Bleu_4": round(100.0 * out_s.get("Bleu_4", 0.0), 2),
        "METEOR": None,
        "ROUGE_L": round(100.0 * out_s.get("ROUGE_L", 0.0), 2),
        "CIDEr": round(100.0 * out_s.get("CIDEr", 0.0), 2),
        "gap_METEOR": None,
        "gap_ROUGE_L": round(100.0 * (out_s.get("ROUGE_L", 0.0) - rl_shuf), 2),
        "halluc_caption_pct": round(100.0 * float(np.mean(halluc)), 2),
        "defect_pct": round(float(def_diag["any_defect_rate_pct"]), 2),
        "unique_ratio": round(len(set(preds)) / max(1, len(preds)), 3),
        "ms_per_person": round(ms, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refined-out", type=Path, default=REFINED_OUT)
    ap.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    ap.add_argument("--check-imports", action="store_true")
    args = ap.parse_args()

    if args.check_imports:
        print("compare_pt_c1_refined imports OK")
        return 0

    fv_data = load_fixed_val_meta(V5_DIR)
    scorers, has_java = _build_scorers()
    if not has_java:
        print("[WARN] `java` not found; scoring BLEU/ROUGE-L/CIDEr/Halluc/Defect/WiMANS/MSR-VTT cleanly (METEOR omitted).", flush=True)
    msrvtt_rows = (
        [json.loads(ln) for ln in MSRVTT_JL.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if MSRVTT_JL.is_file()
        else []
    )

    eval_files = sorted(args.refined_out.glob("eval_*.json"))
    if not eval_files:
        print(f"No eval_*.json found in {args.refined_out}", file=sys.stderr)
        return 1

    per_run: list[dict[str, Any]] = []
    by_arm_decode: dict[str, list[dict[str, Any]]] = {}

    for ef in eval_files:
        ev = json.loads(ef.read_text(encoding="utf-8"))
        train_jp = args.refined_out / f"{ev['stem']}.json"
        tj = json.loads(train_jp.read_text(encoding="utf-8")) if train_jp.is_file() else {}
        arm_tag = f"{ev['arch']}_{ev['arm_tag']}"
        for dkey, preds in ev.get("fixed_val_decodes", {}).items():
            ms = float(ev.get("fixed_val_ms", {}).get(dkey, 0.0) or 0.0)
            metrics = _score_fixed_val(preds, fv_data, scorers, ms, has_java)
            row: dict[str, Any] = {
                "arm": arm_tag,
                "decode": dkey,
                "seed": ev["seed"],
                "stem": ev["stem"],
                "best_epoch": tj.get("best_epoch"),
                "selection_score": tj.get("selection_score"),
                "val_nats": tj.get("val_nats_per_word"),
                "train_nats": tj.get("train_nats_per_word"),
                "causality_diff": tj.get("causality_diff"),
                "enc_delta": tj.get("enc_weight_delta"),
                "dec_delta": tj.get("dec_weight_delta"),
                **metrics,
            }
            if "wimans" in ev and dkey in ev["wimans"]:
                wm = ev["wimans"][dkey]
                pa = wm.get("action_accuracy", {})
                row["wimans_macro"] = round(float(wm.get("action_accuracy_macro", 0.0)), 2)
                row["wimans_walk"] = round(float(pa.get("walk", 0.0)), 2)
                row["wimans_sit"] = round(float(pa.get("sit_down", 0.0)), 2)
                row["wimans_stand"] = round(float(pa.get("stand_up", 0.0)), 2)
                row["wimans_wave"] = round(float(pa.get("wave", 0.0)), 2)
            if "msrvtt_captions" in ev and dkey in ev["msrvtt_captions"] and msrvtt_rows:
                m_caps = ev["msrvtt_captions"][dkey]
                fall_cnt = sum(1 for c in m_caps if "fall" in c.lower())
                row["msrvtt_false_fall_pct"] = round(100.0 * fall_cnt / max(1, len(m_caps)), 2)
            per_run.append(row)
            by_arm_decode.setdefault(f"{arm_tag}@{dkey}", []).append(row)

    arm_summaries = {k: _agg_mean_sd(v, SUMMARY_KEYS) for k, v in sorted(by_arm_decode.items())}

    args.report_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "n_fixed_val": len(fv_data["caps"]),
        "n_eval_files": len(eval_files),
        "arm_summaries": arm_summaries,
        "per_run": per_run,
    }
    (args.report_dir / "REFINE_REPORT.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")

    md = [
        "# C1-Person Refined Report (Options 1A + 2A — N4-Fixed-Val + WiMANS + MSR-VTT)",
        "",
        f"- **Eval runs found:** `{len(eval_files)}` | **Fixed-Val tubes:** `{len(fv_data['caps'])}` | **Locked-Test touched:** `NO`",
        "",
        "| Arm @ Decode | METEOR | BLEU-4 | ROUGE-L | CIDEr | Gap_M | Halluc% | Defect% | val nats | WiMANS macro / walk | MSR-VTT fall% |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in arm_summaries.items():
        wm = f"{s.get('wimans_macro', 'N/A')} / {s.get('wimans_walk', 'N/A')}"
        md.append(
            f"| `{name}` | {s.get('METEOR','-')} | {s.get('Bleu_4','-')} | {s.get('ROUGE_L','-')} "
            f"| {s.get('CIDEr','-')} | {s.get('gap_METEOR','-')} | {s.get('halluc_caption_pct','-')} "
            f"| {s.get('defect_pct','-')} | {s.get('val_nats','-')} | {wm} | {s.get('msrvtt_false_fall_pct','-')} |"
        )
    (args.report_dir / "REFINE_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
