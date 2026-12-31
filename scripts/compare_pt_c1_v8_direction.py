"""Freeze the decision rule of `v8-direction` (arm template_mix), then compare it with v7-daily and v5 (CPU only, 0 CU).

  python -m scripts.compare_pt_c1_v8_direction --freeze   # wrote CRITERIA.json, before the 3-seed training
  python -m scripts.compare_pt_c1_v8_direction --amend    # writes CRITERIA_AMENDMENT.json: both arms retrained on Kaggle T4
  python -m scripts.compare_pt_c1_v8_direction            # scores the captions made by scripts/kaggle_pt_c1_v8_runner.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
from typing import Any

import numpy as np

from online_lvc_pt.action_agreement import agrees
from scripts.compare_pt_c1_v7_daily import (
    SEEDS,
    check_frozen,
    decide,
    holdout_captions,
    macro,
)
from scripts.compare_pt_c1_v7_daily import boot_ci as macro_ci
from scripts.prepare_pt_daily_action_full import read_jsonl
from scripts.train_pt_c1_person_v8_direction import (
    DIRECTIONS,
    OPPOSITE,
    OUT,
    ROOT,
    V7_DIR,
    direction_scores,
)

ARM = "template_mix"
STEM = f"c1_person_v8{ARM}_distilgpt2"
CLAIM_EXEMPT = (*DIRECTIONS, "lie_down")
MAX_FAMILY_DROP, MAX_CLAIM_RISE = 3.0, 3.0
FV_KEYS = ("METEOR", "ROUGE_L", "CIDEr", "halluc_caption_pct")
KAGGLE = OUT / "kaggle_out/out"
MIN_SAME_ENV_PCT = 95.0
AMENDED = ("scripts/kaggle_pt_c1_v8_runner.py", "scripts/train_pt_c1_person_v7_daily.py")
FROZEN = ("online_lvc_pt/action_agreement.py", "output/pt_c1_v7_daily/extra_train.jsonl", "output/pt_c1_v7_daily/holdout.jsonl",
          "output/pt_c1_v7_daily/V7_VS_V5.json", "scripts/train_pt_c1_person_v8_direction.py", "scripts/train_pt_c1_person_v5.py",
          "scripts/compare_pt_c1_v8_direction.py")


def sha(rel: str) -> str:
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def net_parts(rows: list[dict[str, Any]], preds: list[str]) -> np.ndarray:
    """+1 right, -1 reversed, 0 neither; NaN outside the sit/stand tubes."""
    out = np.full(len(rows), np.nan)
    for i, (r, p) in enumerate(zip(rows, preds, strict=True)):
        if (d := r["family"]) in DIRECTIONS:
            out[i] = 1.0 if agrees(p, d) else -float(agrees(p, OPPOSITE[d]))
    return out


def claim_rate(rows: list[dict[str, Any]], preds: list[str]) -> float:
    """Share (%) of tubes labelled with another action whose caption claims a sit-down or stand-up (lie_down may contain one)."""
    said = [any(agrees(p, d) for d in DIRECTIONS) for r, p in zip(rows, preds, strict=True) if r["family"] not in CLAIM_EXEMPT]
    return 100.0 * float(np.mean(said))


def decide_v8(m: dict[str, Any]) -> dict[str, bool]:
    return {
        "net_up_on_every_seed": all(d > 0 for d in m["net_delta_per_seed"]),
        "net_ci_above_zero": m["net_delta_ci95"][0] > 0,
        "reversed_down_on_every_seed": all(d < 0 for d in m["reversed_delta_per_seed"]),
        "other_added_kept": m["other_added_delta"] >= -MAX_FAMILY_DROP,
        "not_added_kept": m["not_added_delta"] >= -MAX_FAMILY_DROP,
        "claims_kept": m["claim_delta"] <= MAX_CLAIM_RISE,
        "still_passes_v7_gates_against_v5": all(m["v7_gates_against_v5"].values()),
    }


def freeze() -> None:
    if any(OUT.glob(f"{STEM}_s*.pt")) or any(OUT.glob("holdout_preds_*.json")):
        raise FileExistsError("3-seed checkpoints or holdout captions already exist; the rule can no longer be frozen")
    check_frozen()
    rule = {
        "hypothesis": "v8-direction: v7-daily recipe + K=16 extra sit/stand tubes, a sit-vs-stand sentence loss and K=16 tubes of the other daily "
                      "families per step writes the direction of sit-down / stand-up tubes right more often and reversed less often than v7-daily",
        "arm": f"{ARM}, chosen on dev tubes cut from the train split (DEV_RULE.json, DEV_RULE_2.json); seeds {list(SEEDS)}, full train split",
        "primary": "net = right - reversed (%), averaged over sit_down and stand_up, on the v7 action holdout",
        "adopt_if_all": {
            "net_up_on_every_seed": "net higher than v7-daily on 3/3 seeds",
            "net_ci_above_zero": "95% recording-group bootstrap interval (2000 draws) of the seed-mean difference above 0",
            "reversed_down_on_every_seed": "reversed rate lower than v7-daily on 3/3 seeds",
            "other_added_kept": f"macro over the 7 other added families falls by at most {MAX_FAMILY_DROP} points against v7-daily",
            "not_added_kept": f"macro over the 4 families not added falls by at most {MAX_FAMILY_DROP} points against v7-daily",
            "claims_kept": f"share of other-action tubes (without lie_down) said to sit down or stand up rises by at most {MAX_CLAIM_RISE} points against v7-daily",
            "still_passes_v7_gates_against_v5": "all six gates of v7 CRITERIA.json, same thresholds, against v5",
        },
        "report_only": "WiMANS; per-family, per-source and per-seed rates; Fixed-Val against v7-daily",
        "caveats": [
            "the holdout was already scored once for v7-daily, and its sit/stand errors motivated this run; it was not used to choose the arm",
            "the holdout keeps 1 tube (cctv_har__grab__UCFCRIME_Stealing044_grab_1, pick_up) that the mis-tracking filter should have dropped",
            "agrees() filtered the train captions and scores the holdout, and the sentence loss uses sit/stand wording: read captions by hand",
        ],
        "never": "Locked-Test is not used; passing does not change the live default (v5 s102)",
        "sha256": {f: sha(f) for f in FROZEN},
    }
    (OUT / "CRITERIA.json").write_text(json.dumps(rule, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(rule, indent=1))


def amend() -> None:
    """Same question, arms, gates and thresholds; only where the two trained arms are made and how T4 handles precision."""
    if KAGGLE.exists() or any(OUT.glob("holdout_preds_*.json")):
        raise FileExistsError("captions of the new runs already exist; the rule can no longer be amended")
    note = {
        "date": "2026-12-16",
        "why": "the user forbids the local GPU from now on; v8 seed 202 was stopped half way. Models compared directly must share GPU type and precision",
        "state_before": "v8 seeds 42 and 102 were trained locally; only their Fixed-Val scores were seen, no v8 holdout or WiMANS caption was ever made",
        "changed": [
            "v7-daily AND v8 template_mix are retrained on seeds 42/102/202 on Kaggle T4 with FP16 + GradScaler (local runs used BF16)",
            "'v7-daily' in every gate now means these T4 runs; the local v7 and v8 checkpoints take no part in the decision",
            "v5 keeps its local BF16 checkpoints and stored captions; it enters only the six v7 gates",
            f"v5 s102 is captioned again on Kaggle: at least {MIN_SAME_ENV_PCT}% of its holdout captions must equal the stored ones, else no decision",
            "captions are scored on the local CPU",
        ],
        "unchanged": "primary score, gates, thresholds, seeds, holdout, train rows, model, loss, epochs and checkpoint selection of CRITERIA.json",
        "sha256": {f: sha(f) for f in (*FROZEN, *AMENDED)},
    }
    (OUT / "CRITERIA_AMENDMENT.json").write_text(json.dumps(note, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(note, indent=1))


def load_captions(arm: str, seed: int) -> dict[str, Any]:
    return json.loads((KAGGLE / f"captions_{arm}_s{seed}.json").read_text(encoding="utf-8"))


def same_environment() -> float:
    """Share (%) of v5 s102 holdout captions made on Kaggle that equal the ones made locally."""
    old, new = holdout_captions("v5", 102, "cpu"), load_captions("v5", 102)["holdout"]
    return 100.0 * float(np.mean([a == b for a, b in zip(old, new, strict=True)]))


def save_wimans(arm: str, seed: int, captions: dict[str, str]) -> None:
    """Store WiMANS captions under the name that compare_pt_wimans_bench reads."""
    from scripts.eval_pt_wimans_bench import OUT_DIR

    (OUT_DIR / f"c1_person_{arm}t4_distilgpt2_s{seed}_captions.json").write_text(json.dumps(captions, indent=0), encoding="utf-8")


def check_v8_frozen() -> None:
    rule = json.loads((OUT / "CRITERIA_AMENDMENT.json").read_text(encoding="utf-8"))
    if changed := [f for f, h in rule["sha256"].items() if sha(f) != h]:
        raise RuntimeError(f"changed after the rule was amended: {changed}")


def v7_gates(hit: dict[str, np.ndarray], fv: dict[str, dict[str, float]], rows: list[dict[str, Any]], fams: dict[str, list[str]]) -> tuple[dict, dict]:
    """The six v7 gates with v8 in the place of v7."""
    fam, src = np.array([r["family"] for r in rows]), np.array([r["dataset"] for r in rows])
    diff, slow = hit["v8"] - hit["v5"], np.isin(src, ("charades_transition", "msr_daily3d"))
    m = {
        "added_delta_per_seed": [round(macro(d, fam, fams["added"]), 2) for d in diff],
        "added_delta_ci95": macro_ci(diff.mean(0), fam, groups_of(rows), fams["added"]),
        "added_delta_slow_sources": round(macro(diff.mean(0)[slow], fam[slow], fams["added_slow"]), 2),
        "other_delta": round(macro(diff.mean(0), fam, fams["other"]), 2),
        "meteor_delta": round(fv["v8"]["METEOR"] - fv["v5"]["METEOR"], 3),
        "halluc_delta": round(fv["v8"]["halluc_caption_pct"] - fv["v5"]["halluc_caption_pct"], 2),
    }
    return m, decide(m)


def groups_of(rows: list[dict[str, Any]]) -> list[str]:
    return [f"{r['dataset']}/{r['session_key']}" for r in rows]


def run() -> None:
    from scripts.eval_pt_c1_person_v5_paper_suite import (
        _scorers,
        full_report,
        load_split,
    )

    check_v8_frozen()
    fams = {k: list(v) for k, v in check_frozen()["families"].items()}
    if (same := same_environment()) < MIN_SAME_ENV_PCT:
        raise RuntimeError(f"only {same:.1f}% of the v5 captions are reproduced on Kaggle; no decision")
    rows, va, scorers = read_jsonl(V7_DIR / "holdout.jsonl"), load_split("va"), _scorers()
    fam = np.array([r["family"] for r in rows])
    made = {a: [load_captions(a, s) for s in SEEDS] for a in ("v7", "v8")}
    for arm, runs in made.items():
        for seed, out in zip(SEEDS, runs, strict=True):
            save_wimans(arm, seed, out["wimans"])
    caps = {"v5": [holdout_captions("v5", s, "cpu") for s in SEEDS], **{a: [o["holdout"] for o in runs] for a, runs in made.items()}}
    reports = {a: [full_report(o["fixed_val"], va, scorers, o["ms_per_person"]) for o in runs] for a, runs in made.items()}
    hit = {a: np.array([[agrees(c, r["action"]) for c, r in zip(cs, rows, strict=True)] for cs in per]).astype(float) for a, per in caps.items()}
    prior = json.loads((V7_DIR / "V7_VS_V5.json").read_text(encoding="utf-8"))["fixed_val_mean"]
    fv = {"v5": prior["v5"], **{a: {k: round(float(np.mean([rep[k] for rep in reps])), 3) for k in FV_KEYS} for a, reps in reports.items()}}
    direction = {a: [direction_scores(rows, cs) for cs in per] for a, per in caps.items()}
    claims = {a: [round(claim_rate(rows, cs), 2) for cs in per] for a, per in caps.items()}
    net = np.mean([net_parts(rows, b) - net_parts(rows, a) for a, b in zip(caps["v7"], caps["v8"], strict=True)], axis=0)
    diff, inside = (hit["v8"] - hit["v7"]).mean(0), np.isin(fam, DIRECTIONS)
    against_v5, gates = v7_gates(hit, fv, rows, fams)
    m = {
        "net_delta_per_seed": [round(b["net"] - a["net"], 2) for a, b in zip(direction["v7"], direction["v8"], strict=True)],
        "net_delta_ci95": macro_ci(net[inside], fam[inside], [g for g, k in zip(groups_of(rows), inside, strict=True) if k], list(DIRECTIONS)),
        "reversed_delta_per_seed": [round(b["reversed"] - a["reversed"], 2) for a, b in zip(direction["v7"], direction["v8"], strict=True)],
        "other_added_delta": round(macro(diff, fam, [f for f in fams["added"] if f not in DIRECTIONS]), 2),
        "not_added_delta": round(macro(diff, fam, fams["other"]), 2),
        "claim_delta": round(float(np.mean(claims["v8"]) - np.mean(claims["v7"])), 2),
        "v7_gates_against_v5": gates,
    }
    checks = decide_v8(m)
    families = fams["added"] + fams["other"]
    report = {
        "decision": "ADOPT_CANDIDATE" if all(checks.values()) else "REJECT", "checks": checks, "metrics": m, "against_v5": against_v5,
        "direction": direction, "claims": claims, "fixed_val_mean": fv, "fixed_val_per_seed": {a: [{k: rep[k] for k in (*FV_KEYS, "defect_pct")} for rep in reps] for a, reps in reports.items()},
        "v5_captions_reproduced_pct": round(same, 1), "hardware": {a: sorted({f"{o['gpu']} {o['train_dtype']}" for o in runs}) for a, runs in made.items()},
        "by_family": {a: {f: round(100 * float(h[:, fam == f].mean()), 1) for f in families} for a, h in hit.items()},
    }
    (OUT / "V8_VS_V7.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--amend", action="store_true")
    args = ap.parse_args()
    freeze() if args.freeze else amend() if args.amend else run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
