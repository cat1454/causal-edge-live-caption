"""Freeze the decision rule of `h2-scene`, then compare it with v8 (same rows, loss, seeds and GPU type; no scene). CPU only, 0 CU.

  python -m scripts.compare_pt_c1_h2_scene --freeze   # writes CRITERIA.json, before any training
  python -m scripts.compare_pt_c1_h2_scene            # scores the captions made on Kaggle
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from online_lvc_pt.action_agreement import agrees
from scripts.build_pt_c1_h2_scene_data import (
    MAX_BAD_SHARE,
    MIN_COSINE,
    MIN_PROBE_COSINE,
)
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
    groups_of,
    load_captions,
    sha,
)
from scripts.compare_pt_c1_v9_cctvneg import false_fall
from scripts.prepare_pt_daily_action_full import read_jsonl
from scripts.train_pt_c1_person_h2_scene import OUT
from scripts.train_pt_c1_person_v8_direction import direction_scores

KAGGLE = OUT / "train_out/out"
VIEWS = ("holdout", "holdout_swap", "holdout_swap_same_source", "holdout_none")
MAX_METEOR_DROP, MAX_HALLUC_RISE, MAX_FALSE_FALL_RISE, MAX_NET_DROP, MAX_CAUSAL_DIFF = 0.3, 1.0, 2.0, 5.0, 1e-5
FROZEN = ("online_lvc_pt/action_agreement.py", "online_lvc_pt/c1_person_qwen25.py", "output/pt_c1_v7_daily/holdout.jsonl",
          "output/pt_c1_v7_daily/extra_train.jsonl", "output/pt_c1_v8_direction/V8_VS_V7.json", "output/pt_c1_h2_scene/swaps.npz",
          "output/pt_c1_h2_scene/index.jsonl", "output/pt_c1_h2_scene/known.npz", "scripts/build_pt_c1_h2_scene_data.py",
          "scripts/kaggle_pt_c1_h2_scene_runner.py",
          "scripts/train_pt_c1_person_v5.py", "scripts/train_pt_c1_person_v8_direction.py", "scripts/train_pt_c1_person_h2_scene.py",
          "scripts/kaggle_pt_c1_h2_train_runner.py", "scripts/compare_pt_c1_h2_scene.py")


def decide_h2(m: dict[str, Any]) -> dict[str, bool]:
    return {
        "actions_up_on_every_seed": all(d > 0 for d in m["action_delta_per_seed"]),
        "actions_ci_above_zero": m["action_delta_ci95"][0] > 0,
        "scene_is_used": m["own_minus_swapped_ci95"][0] > 0,
        "meteor_kept": m["meteor_delta"] >= -MAX_METEOR_DROP,
        "halluc_kept": m["halluc_delta"] <= MAX_HALLUC_RISE,
        "false_fall_kept": m["false_fall_delta"] <= MAX_FALSE_FALL_RISE,
        "sit_stand_kept": m["net_delta"] >= -MAX_NET_DROP,
        "causal": m["scene_causality"] < MAX_CAUSAL_DIFF and m["model_causality"] < MAX_CAUSAL_DIFF,
    }


def freeze() -> None:
    if KAGGLE.exists() or any((OUT / "runs").glob("*.pt")):
        raise FileExistsError("captions or checkpoints already exist; the rule can no longer be frozen")
    fams = check_frozen()["families"]
    rule = {
        "hypothesis": "h2-scene: the v8 recipe plus the CLIP-L/14 feature of the whole frame at every step (gate starts at 0, scene dropout 25%) "
                      "describes the labelled action more often than v8",
        "control": "v8 template_mix: the last recipe that passed its gates, on the same rows as the H1 winner v7; its stored Kaggle T4 runs, paired by seed",
        "arms": f"one arm, seeds {list(SEEDS)}, Kaggle T4 FP16; no setting was tuned",
        "primary": f"macro over the {len(fams['added']) + len(fams['other'])} scored families of the share of holdout captions that agree with the human action label",
        "adopt_if_all": {
            "actions_up_on_every_seed": "primary higher than v8 on 3/3 seeds",
            "actions_ci_above_zero": "95% recording-group bootstrap interval of the seed-mean difference above 0",
            "scene_is_used": "primary with the own scene minus primary with the scene of another recording: 95% interval above 0",
            "meteor_kept": f"Fixed-Val METEOR seed mean falls by at most {MAX_METEOR_DROP}",
            "halluc_kept": f"Fixed-Val hallucinated-caption rate rises by at most {MAX_HALLUC_RISE} points",
            "false_fall_kept": f"captions that say a fall on non-fall tubes rise by at most {MAX_FALSE_FALL_RISE} points (v8 about 10%)",
            "sit_stand_kept": f"sit/stand right minus reversed falls by at most {MAX_NET_DROP} points",
            "causal": f"later whole frames change earlier steps by less than {MAX_CAUSAL_DIFF}",
        },
        "features": f"no training unless at most {MAX_BAD_SHARE:.0%} of the tubes have a re-encoded person crop below cosine {MIN_COSINE} with the stored "
                    f"feature and re-extracted MEVA scenes reach {MIN_PROBE_COSINE}; a first extraction through JPEG failed this and was thrown away",
        "report_only": "WiMANS (own and swapped scene), scene swapped inside the same source, no scene, per-family and per-source rates, CIDEr",
        "caveats": ["the holdout was scored before for v7, v8 and v9", "a scene can also reveal which of the four sources a tube is from: read the same-source swap and WiMANS",
                    "v8 itself is not live because it reports false falls"],
        "never": "Locked-Test is not used; passing does not change the live default (v5 s102)",
        "sha256": {f: sha(f) for f in FROZEN},
    }
    (OUT / "CRITERIA.json").write_text(json.dumps(rule, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(rule, indent=1))


def hits(rows: list[dict[str, Any]], runs: list[list[str]]) -> np.ndarray:
    """[seed, tube] 1.0 where the caption agrees with the human label."""
    return np.array([[agrees(c, r["action"]) for c, r in zip(cs, rows, strict=True)] for cs in runs]).astype(float)


def summary(rows: list[dict[str, Any]], hit: np.ndarray, caps: list[list[str]], families: list[str]) -> dict[str, Any]:
    fam, src = np.array([r["family"] for r in rows]), np.array([r["dataset"] for r in rows])
    return {
        "actions_per_seed": [round(macro(h, fam, families), 2) for h in hit],
        "by_family": {f: round(100 * float(hit[:, fam == f].mean()), 1) for f in families},
        "by_source": {str(s): round(100 * float(hit[:, src == s].mean()), 1) for s in sorted(set(src))},
        "false_fall": round(float(np.mean([false_fall(rows, c, cctv_only=False) for c in caps])), 2),
        "cctv_false_fall": round(float(np.mean([false_fall(rows, c, cctv_only=True) for c in caps])), 2),
        "sit_stand_net": round(float(np.mean([direction_scores(rows, c)["net"] for c in caps])), 2),
    }


def save_wimans(runs: list[dict[str, Any]]) -> None:
    from scripts.eval_pt_wimans_bench import OUT_DIR

    for seed, o in zip(SEEDS, runs, strict=True):
        for key, name in (("wimans", "h2scene"), ("wimans_swap", "h2sceneswap")):
            (OUT_DIR / f"c1_person_{name}t4_distilgpt2_s{seed}_captions.json").write_text(json.dumps(o[key], indent=0), encoding="utf-8")


def run() -> None:
    from scripts.eval_pt_c1_person_v5_paper_suite import (
        _scorers,
        full_report,
        load_split,
    )

    rule = json.loads((OUT / "CRITERIA.json").read_text(encoding="utf-8"))
    if changed := [f for f, h in rule["sha256"].items() if sha(f) != h]:
        raise RuntimeError(f"changed after the rule was frozen: {changed}")
    fams, rows = check_frozen()["families"], read_jsonl(V7_DIR / "holdout.jsonl")
    families, fam = [*fams["added"], *fams["other"]], np.array([r["family"] for r in rows])
    h2 = [json.loads((KAGGLE / f"captions_h2_s{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    v8 = [load_captions("v8", s) for s in SEEDS]
    caps = {"v5": [holdout_captions("v5", s, "cpu") for s in SEEDS], "v8": [o["holdout"] for o in v8], **{v: [o[v] for o in h2] for v in VIEWS}}
    hit = {a: hits(rows, c) for a, c in caps.items()}
    info = {a: summary(rows, hit[a], caps[a], families) for a in caps}
    va, scorers = load_split("va"), _scorers()
    reports = [full_report(o["fixed_val"], va, scorers, o["ms_per_person"]) for o in h2]
    fv = {"v8": json.loads((OUT.parent / "pt_c1_v8_direction/V8_VS_V7.json").read_text(encoding="utf-8"))["fixed_val_mean"]["v8"],
          "h2": {k: round(float(np.mean([r[k] for r in reports])), 3) for k in FV_KEYS}}
    groups, gain, used = groups_of(rows), hit["holdout"] - hit["v8"], hit["holdout"] - hit["holdout_swap"]
    m = {
        "action_delta_per_seed": [round(macro(d, fam, families), 2) for d in gain],
        "action_delta_ci95": boot_ci(gain.mean(0), fam, groups, families),
        "own_minus_swapped": round(macro(used.mean(0), fam, families), 2),
        "own_minus_swapped_ci95": boot_ci(used.mean(0), fam, groups, families),
        "meteor_delta": round(fv["h2"]["METEOR"] - fv["v8"]["METEOR"], 3),
        "halluc_delta": round(fv["h2"]["halluc_caption_pct"] - fv["v8"]["halluc_caption_pct"], 2),
        "false_fall_delta": round(info["holdout"]["false_fall"] - info["v8"]["false_fall"], 2),
        "net_delta": round(info["holdout"]["sit_stand_net"] - info["v8"]["sit_stand_net"], 2),
        "scene_causality": max(o["scene_causality"] for o in h2), "model_causality": max(o["run"]["causality_diff"] for o in h2),
    }
    checks = decide_h2(m)
    report = {"decision": "ADOPT_CANDIDATE" if all(checks.values()) else "REJECT", "checks": checks, "metrics": m, "fixed_val_mean": fv,
              "fixed_val_h2_per_seed": [{k: r[k] for k in (*FV_KEYS, "defect_pct")} for r in reports], "scene_gate": [round(o["scene_gate"], 4) for o in h2],
              "best_epoch": [o["run"]["best_epoch"] for o in h2], "arms": info, "hardware": sorted({f"{o['gpu']} {o['train_dtype']}" for o in (*h2, *v8)}),
              "torch": sorted({o["torch"] for o in (*h2, *v8)})}
    save_wimans(h2)
    (OUT / "H2_VS_V8.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--freeze", action="store_true")
    freeze() if ap.parse_args().freeze else run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
