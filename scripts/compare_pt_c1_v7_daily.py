"""Freeze the decision rule of `v7-daily`, then compare it with v5 on three paired seeds (local GPU, 0 CU).

  python -m scripts.compare_pt_c1_v7_daily --freeze     # writes CRITERIA.json, before any training or holdout caption
  python -m scripts.compare_pt_c1_v7_daily --baseline   # v5 on the action holdout only
  python -m scripts.compare_pt_c1_v7_daily              # full comparison and decision
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from online_lvc_pt.action_agreement import FAMILIES, agrees
from scripts.build_pt_c1_v7_daily_data import OUT, ROOT, V5_DIR
from scripts.prepare_pt_daily_action_full import read_jsonl

SEEDS = (42, 102, 202)
MIN_FAMILY_N = 10
N_BOOT = 2000
SLOW_SOURCES = ("charades_transition", "msr_daily3d")
MAX_OTHER_DROP, MAX_METEOR_DROP, MAX_HALLUC_RISE = 3.0, 0.3, 1.0
FROZEN_FILES = ("online_lvc_pt/action_agreement.py", "online_lvc_pt/tube_identity.py", "output/pt_c1_v7_daily/extra_train.jsonl",
                "output/pt_c1_v7_daily/holdout.jsonl")


def sha(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def family_groups(holdout: list[dict[str, Any]], added: set[str]) -> dict[str, list[str]]:
    n = Counter(r["family"] for r in holdout)
    big = [f for f in FAMILIES if n[f] >= MIN_FAMILY_N]
    slow = Counter(r["family"] for r in holdout if r["dataset"] in SLOW_SOURCES)
    return {"added": [f for f in big if f in added], "other": [f for f in big if f not in added],
            "added_slow": [f for f in big if f in added and slow[f] >= MIN_FAMILY_N]}


def macro(hit: np.ndarray, fam: np.ndarray, families: list[str]) -> float:
    """Mean over families of the share of captions that describe the human action label (%)."""
    rates = [hit[fam == f].mean() for f in families if (fam == f).any()]
    return 100.0 * float(np.mean(rates))


def boot_ci(diff: np.ndarray, fam: np.ndarray, groups: list[str], families: list[str], seed: int = 0) -> list[float]:
    """95% interval of the macro difference, resampling recording groups."""
    members: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    blocks = [np.array(v) for v in members.values()]
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(N_BOOT):
        idx = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        stats.append(macro(diff[idx], fam[idx], families))
    return [round(float(v), 2) for v in np.percentile(stats, [2.5, 97.5])]


def decide(m: dict[str, Any]) -> dict[str, bool]:
    return {
        "added_up_on_every_seed": all(d > 0 for d in m["added_delta_per_seed"]),
        "added_ci_above_zero": m["added_delta_ci95"][0] > 0,
        "slow_sources_up": m["added_delta_slow_sources"] > 0,
        "other_families_kept": m["other_delta"] >= -MAX_OTHER_DROP,
        "meteor_kept": m["meteor_delta"] >= -MAX_METEOR_DROP,
        "halluc_kept": m["halluc_delta"] <= MAX_HALLUC_RISE,
    }


def freeze() -> None:
    if any(OUT.glob("*.pt")) or any(OUT.glob("holdout_preds_*.json")):
        raise FileExistsError("captions or checkpoints already exist; the rule can no longer be frozen")
    holdout, extra = read_jsonl(OUT / "holdout.jsonl"), read_jsonl(OUT / "extra_train.jsonl")
    groups = family_groups(holdout, {r["family"] for r in extra})
    n = Counter(r["family"] for r in holdout)
    rule = {
        "hypothesis": "v7-daily: v5 DistilGPT-2 recipe + everyday-action silver tubes describes the labelled action more often than v5",
        "arms": "v5 checkpoints s42/s102/s202 vs v7-daily s42/s102/s202, paired by seed, v5 checkpoint selection on N4-Fixed-Val",
        "primary": "macro over the added families of the share of holdout captions that agree with the human action label",
        "adopt_if_all": {
            "added_up_on_every_seed": "primary higher than v5 on 3/3 seeds",
            "added_ci_above_zero": f"95% recording-group bootstrap interval ({N_BOOT} draws) of the seed-mean difference above 0",
            "slow_sources_up": f"difference > 0 over the added_slow families on {list(SLOW_SOURCES)} alone, whose steps are close to the 1 s of v5",
            "other_families_kept": f"macro over families not added falls by at most {MAX_OTHER_DROP} points",
            "meteor_kept": f"Fixed-Val METEOR seed mean falls by at most {MAX_METEOR_DROP}",
            "halluc_kept": f"Fixed-Val hallucinated-caption rate rises by at most {MAX_HALLUC_RISE} points",
        },
        "families": {k: {f: n[f] for f in v} for k, v in groups.items()},
        "too_small_report_only": {f: c for f, c in n.items() if c < MIN_FAMILY_N},
        "report_only": "WiMANS macro accuracy and neighbour leak; per-source and per-family rates",
        "caveats": ["agrees() also filtered the added captions, so wording alone can raise the primary score; read a sample and WiMANS next to it",
                    "the holdout has the same four sources as the added tubes (other videos and recording groups), so a gain is in-domain evidence"],
        "short_steps": "tubes are kept as they are; short-step sources are HMDB51 and CCTV-HAR",
        "never": "Locked-Test is not used; passing does not change the live default (v5 s102)",
        "sha256": {f: sha(f) for f in FROZEN_FILES},
    }
    (OUT / "CRITERIA.json").write_text(json.dumps(rule, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(rule, indent=1))


def ckpt_path(arm: str, seed: int) -> Path:
    return V5_DIR / f"c1_person_v5_distilgpt2_s{seed}.pt" if arm == "v5" else OUT / f"c1_person_v7daily_distilgpt2_s{seed}.pt"


def holdout_captions(arm: str, seed: int, device: str) -> list[str]:
    """Captions of one checkpoint on the holdout (cached; both arms use the v5 normalisation)."""
    from scripts.eval_pt_c1_person_v5_paper_suite import free, generate
    from scripts.eval_pt_wimans_bench import load_checkpoint

    cache = OUT / f"holdout_preds_{arm}_s{seed}.json"
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    lm, _ = load_checkpoint(ckpt_path(arm, seed), device)
    with np.load(OUT / "holdout.npz") as z:
        preds, _ = generate(lm, z["t"], z["c"], z["tr"], z["co"], z["p"], device)
    free(lm)
    cache.write_text(json.dumps(preds, indent=0), encoding="utf-8")
    return preds


def fixed_val(arm: str, seed: int, va: dict[str, Any], scorers: list, device: str) -> dict[str, Any]:
    from scripts.eval_pt_c1_person_v5_paper_suite import free, full_report, generate
    from scripts.eval_pt_wimans_bench import load_checkpoint

    lm, _ = load_checkpoint(ckpt_path(arm, seed), device)
    preds, ms = generate(lm, va["t"], va["c"], va["tr"], va["co"], va["p"], device)
    free(lm)
    return full_report(preds, va, scorers, ms)


def check_frozen() -> dict[str, Any]:
    rule = json.loads((OUT / "CRITERIA.json").read_text(encoding="utf-8"))
    changed = [f for f, h in rule["sha256"].items() if sha(f) != h]
    if changed:
        raise RuntimeError(f"changed after the rule was frozen: {changed}")
    return rule


def run(baseline_only: bool) -> None:
    import torch

    rule, device = check_frozen(), "cuda" if torch.cuda.is_available() else "cpu"
    holdout = read_jsonl(OUT / "holdout.jsonl")
    fam = np.array([r["family"] for r in holdout])
    src = np.array([r["dataset"] for r in holdout])
    added, other, added_slow = (list(rule["families"][k]) for k in ("added", "other", "added_slow"))
    arms = ("v5",) if baseline_only else ("v5", "v7")
    hit = {a: np.stack([[agrees(c, r["action"]) for c, r in zip(holdout_captions(a, s, device), holdout, strict=True)] for s in SEEDS]).astype(float)
           for a in arms}
    report: dict[str, Any] = {"holdout": len(holdout), "arms": {a: {
        "added_per_seed": [round(macro(h, fam, added), 2) for h in hit[a]], "other_per_seed": [round(macro(h, fam, other), 2) for h in hit[a]],
        "by_family": {f: round(100 * float(hit[a][:, fam == f].mean()), 1) for f in added + other},
        "by_source_added": {d: round(macro(hit[a][:, src == d].mean(0), fam[src == d], added), 1) for d in sorted(set(src))}} for a in arms}}
    if baseline_only:
        (OUT / "BASELINE_V5.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
        print(json.dumps(report, indent=1))
        return
    from scripts.eval_pt_c1_person_v5_paper_suite import _scorers, load_split

    diff = hit["v7"] - hit["v5"]
    slow = np.isin(src, SLOW_SOURCES)
    va, scorers = load_split("va"), _scorers()
    fv = {a: [fixed_val(a, s, va, scorers, device) for s in SEEDS] for a in arms}
    mean = {a: {k: float(np.mean([r[k] for r in fv[a]])) for k in ("METEOR", "ROUGE_L", "CIDEr", "halluc_caption_pct")} for a in arms}
    m = {
        "added_delta_per_seed": [round(macro(d, fam, added), 2) for d in diff],
        "added_delta": round(macro(diff.mean(0), fam, added), 2),
        "added_delta_ci95": boot_ci(diff.mean(0), fam, [f"{r['dataset']}/{r['session_key']}" for r in holdout], added),
        "added_delta_slow_sources": round(macro(diff.mean(0)[slow], fam[slow], added_slow), 2),
        "other_delta": round(macro(diff.mean(0), fam, other), 2),
        "meteor_delta": round(mean["v7"]["METEOR"] - mean["v5"]["METEOR"], 3),
        "halluc_delta": round(mean["v7"]["halluc_caption_pct"] - mean["v5"]["halluc_caption_pct"], 2),
    }
    checks = decide(m)
    report.update(fixed_val_mean=mean, fixed_val_per_seed=fv, metrics=m, checks=checks, decision="ADOPT_CANDIDATE" if all(checks.values()) else "REJECT")
    (OUT / "V7_VS_V5.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in report.items() if k != "fixed_val_per_seed"}, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--baseline", action="store_true")
    args = ap.parse_args()
    freeze() if args.freeze else run(args.baseline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
