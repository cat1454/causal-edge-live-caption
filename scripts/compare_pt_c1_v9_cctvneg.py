"""Freeze the decision rule of `v9-cctvneg`, then compare it with v8, v7 (both Kaggle T4) and v5 (CPU only, 0 CU).

  python -m scripts.compare_pt_c1_v9_cctvneg --freeze   # writes CRITERIA.json, before any training
  python -m scripts.compare_pt_c1_v9_cctvneg            # scores the captions made on Kaggle
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from online_lvc_pt.action_agreement import agrees
from scripts.compare_pt_c1_v7_daily import (
    SEEDS,
    boot_ci,
    check_frozen,
    holdout_captions,
    macro,
)
from scripts.compare_pt_c1_v8_direction import (
    FV_KEYS,
    V7_DIR,
    claim_rate,
    groups_of,
    sha,
    v7_gates,
)
from scripts.compare_pt_c1_v8_direction import KAGGLE as V8_KAGGLE
from scripts.prepare_pt_daily_action_full import read_jsonl
from scripts.train_pt_c1_person_v8_direction import DIRECTIONS, direction_scores
from scripts.train_pt_c1_person_v9_cctvneg import OUT

KAGGLE = OUT / "kaggle_out/out"
CCTV, CCTV_NO_FALL = "cctv_har", ("walk", "run", "pick_up")
FALL_EXEMPT = ("fall", "lie_down")
MAX_CCTV_FALSE_FALL, MIN_FALL_RECALL = 10.0, 56.8
MAX_NET_DROP, MAX_FAMILY_DROP, MAX_CLAIM_RISE, MAX_WALK_BELOW_V5 = 5.0, 3.0, 3.0, 10.0
FROZEN = ("online_lvc_pt/action_agreement.py", "output/pt_c1_v7_daily/holdout.jsonl", "output/pt_c1_v8_direction/V8_VS_V7.json",
          "output/pt_c1_v9_cctvneg/extra_train.jsonl", "scripts/train_pt_c1_person_v5.py", "scripts/train_pt_c1_person_v8_direction.py",
          "scripts/train_pt_c1_person_v9_cctvneg.py", "scripts/kaggle_pt_c1_runner.py", "scripts/compare_pt_c1_v9_cctvneg.py")


def false_fall(rows: list[dict[str, Any]], preds: list[str], *, cctv_only: bool) -> float:
    """Share (%) of tubes without a fall whose caption says the person falls. lie_down is left out: a fall may come before it."""
    said = [agrees(p, "fall") for r, p in zip(rows, preds, strict=True)
            if (r["dataset"] == CCTV and r["family"] in CCTV_NO_FALL if cctv_only else r["family"] not in FALL_EXEMPT)]
    return 100.0 * float(np.mean(said))


def decide_v9(m: dict[str, Any]) -> dict[str, bool]:
    return {
        "false_fall_down_on_every_seed": all(d < 0 for d in m["false_fall_delta_per_seed"]),
        "cctv_false_fall_low": m["cctv_false_fall"] <= MAX_CCTV_FALSE_FALL,
        "fall_recall_kept": m["fall_recall"] >= MIN_FALL_RECALL,
        "sit_stand_kept": m["net_delta"] >= -MAX_NET_DROP,
        "other_added_kept": m["other_added_delta"] >= -MAX_FAMILY_DROP,
        "walk_recovered": m["walk"] >= m["walk_v5"] - MAX_WALK_BELOW_V5,
        "claims_kept": m["claim_delta"] <= MAX_CLAIM_RISE,
        "still_passes_v7_gates_against_v5": all(m["v7_gates_against_v5"].values()),
    }


def freeze() -> None:
    if KAGGLE.exists() or any(OUT.glob("*.pt")):
        raise FileExistsError("captions or checkpoints already exist; the rule can no longer be frozen")
    check_frozen()
    n_cctv = sum(r["dataset"] == CCTV and r["family"] in CCTV_NO_FALL for r in read_jsonl(V7_DIR / "holdout.jsonl"))
    rule = {
        "hypothesis": "v9-cctvneg: the v8 recipe plus CCTV-HAR walk/run/pick_up train tubes stops calling people on that camera style a fall",
        "arms": f"v9 seeds {list(SEEDS)} on Kaggle T4 FP16, paired by seed with the v8 and v7 T4 runs; v5 keeps its stored captions",
        "primary": f"false falls: share of captions that say the person falls, on tubes of other actions (without {list(FALL_EXEMPT)})",
        "adopt_if_all": {
            "false_fall_down_on_every_seed": "primary lower than v8 on 3/3 seeds",
            "cctv_false_fall_low": f"seed mean on the {n_cctv} CCTV-HAR walk/run/pick_up tubes at most {MAX_CCTV_FALSE_FALL}% (v8 65.9, v7 17.4, v5 0)",
            "fall_recall_kept": f"real falls still described as falls in at least {MIN_FALL_RECALL}% (the v7 T4 level; v8 74.2)",
            "sit_stand_kept": f"sit/stand right minus reversed at most {MAX_NET_DROP} points below v8",
            "other_added_kept": f"macro over the other added families (without sit, stand, fall) at most {MAX_FAMILY_DROP} points below v8",
            "walk_recovered": f"walk at most {MAX_WALK_BELOW_V5} points below v5 (v5 63.7, v8 44.4)",
            "claims_kept": f"false sit/stand claims at most {MAX_CLAIM_RISE} points above v8",
            "still_passes_v7_gates_against_v5": "all six gates of v7 CRITERIA.json, same thresholds, against v5",
        },
        "report_only": "WiMANS, CIDEr, per-family and per-source rates, bootstrap interval of the false-fall difference",
        "caveats": ["the holdout was scored for v7 and v8 and the false falls were found on it, so this is a repair check, not fresh evidence",
                    "the CCTV-HAR holdout tubes come from the same collection as the new train tubes (other videos and recording groups)"],
        "never": "Locked-Test is not used; passing does not change the live default (v5 s102)",
        "sha256": {f: sha(f) for f in FROZEN},
    }
    (OUT / "CRITERIA.json").write_text(json.dumps(rule, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(rule, indent=1))


def load(folder: Path, arm: str) -> list[dict[str, Any]]:
    return [json.loads((folder / f"captions_{arm}_s{s}.json").read_text(encoding="utf-8")) for s in SEEDS]


def run() -> None:
    from scripts.eval_pt_c1_person_v5_paper_suite import (
        _scorers,
        full_report,
        load_split,
    )
    from scripts.eval_pt_wimans_bench import OUT_DIR

    rule = json.loads((OUT / "CRITERIA.json").read_text(encoding="utf-8"))
    if changed := [f for f, h in rule["sha256"].items() if sha(f) != h]:
        raise RuntimeError(f"changed after the rule was frozen: {changed}")
    fams = {k: list(v) for k, v in check_frozen()["families"].items()}
    rows, va, scorers = read_jsonl(V7_DIR / "holdout.jsonl"), load_split("va"), _scorers()
    fam = np.array([r["family"] for r in rows])
    v9 = load(KAGGLE, "v9")
    for seed, o in zip(SEEDS, v9, strict=True):
        (OUT_DIR / f"c1_person_v9t4_distilgpt2_s{seed}_captions.json").write_text(json.dumps(o["wimans"], indent=0), encoding="utf-8")
    caps = {"v5": [holdout_captions("v5", s, "cpu") for s in SEEDS], **{a: [o["holdout"] for o in load(V8_KAGGLE, a)] for a in ("v7", "v8")},
            "v9": [o["holdout"] for o in v9]}
    hit = {a: np.array([[agrees(c, r["action"]) for c, r in zip(cs, rows, strict=True)] for cs in per]).astype(float) for a, per in caps.items()}
    reports = [full_report(o["fixed_val"], va, scorers, o["ms_per_person"]) for o in v9]
    fv = {**json.loads((V8_KAGGLE.parents[1] / "V8_VS_V7.json").read_text(encoding="utf-8"))["fixed_val_mean"],
          "v9": {k: round(float(np.mean([rep[k] for rep in reports])), 3) for k in FV_KEYS}}
    against_v5, gates = v7_gates({"v5": hit["v5"], "v8": hit["v9"]}, {"v5": fv["v5"], "v8": fv["v9"]}, rows, fams)
    falls = {a: [round(false_fall(rows, cs, cctv_only=False), 2) for cs in per] for a, per in caps.items()}
    cctv = {a: round(float(np.mean([false_fall(rows, cs, cctv_only=True) for cs in per])), 2) for a, per in caps.items()}
    direction = {a: [direction_scores(rows, cs) for cs in per] for a, per in caps.items()}
    net = {a: float(np.mean([d["net"] for d in per])) for a, per in direction.items()}
    claims = {a: round(float(np.mean([claim_rate(rows, cs) for cs in per])), 2) for a, per in caps.items()}
    rate = {a: {f: round(100 * float(h[:, fam == f].mean()), 1) for f in fams["added"] + fams["other"]} for a, h in hit.items()}
    said = {a: np.mean([[agrees(c, "fall") for c in cs] for cs in caps[a]], axis=0) for a in ("v8", "v9")}
    keep, label = ~np.isin(fam, FALL_EXEMPT), np.array(["all"] * len(rows))
    m = {
        "false_fall_delta_per_seed": [round(b - a, 2) for a, b in zip(falls["v8"], falls["v9"], strict=True)],
        "false_fall_delta_ci95": boot_ci((said["v9"] - said["v8"])[keep], label[keep], [g for g, k in zip(groups_of(rows), keep, strict=True) if k], ["all"]),
        "cctv_false_fall": cctv["v9"], "fall_recall": rate["v9"]["fall"], "net_delta": round(net["v9"] - net["v8"], 2),
        "other_added_delta": round(macro((hit["v9"] - hit["v8"]).mean(0), fam, [f for f in fams["added"] if f not in (*DIRECTIONS, "fall")]), 2),
        "walk": rate["v9"]["walk"], "walk_v5": rate["v5"]["walk"], "claim_delta": round(claims["v9"] - claims["v8"], 2), "v7_gates_against_v5": gates,
    }
    checks = decide_v9(m)
    report = {"decision": "ADOPT_CANDIDATE" if all(checks.values()) else "REJECT", "checks": checks, "metrics": m, "against_v5": against_v5,
              "false_fall_per_seed": falls, "cctv_false_fall": cctv, "direction": direction, "claims": claims, "by_family": rate, "fixed_val_mean": fv,
              "fixed_val_v9_per_seed": [{k: rep[k] for k in (*FV_KEYS, "defect_pct")} for rep in reports]}
    (OUT / "V9_VS_V8.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in report.items() if k != "direction"}, indent=1))
    print(json.dumps({a: [(d["right"], d["reversed"]) for d in per] for a, per in direction.items()}))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--freeze", action="store_true")
    freeze() if ap.parse_args().freeze else run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
