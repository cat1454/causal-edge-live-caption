"""Stage-1 architecture comparison: the one N4-Locked-Test read (CPU, 0 CU, inference only).

Rule (output/pt_c1_arch/CRITERIA.json, "locked_test"): one final seed per arm, the one with the highest Fixed-Val
selection score at the arm's chosen learning rate; Locked-Test is read once, at the end, in one call, and decides
nothing.

Steps, in order:
  1. Refuse to run if output/pt_c1_arch/TEST_RUN_DONE.txt exists.
  2. Pick the final checkpoint per arm from the run JSONs and write TEST_PLAN.json (paths + sha256).
  3. Sanity gate on Fixed-Val (no test data opened yet): re-generate on CPU and compare METEOR with the Kaggle
     T4 number of the same run. If any arm differs by more than SANITY_MAX_METEOR_DIFF, stop without reading test.
  4. Write TEST_RUN_DONE.txt, then score every final model on Locked-Test once (full + prefix Live Score).
     Each arm runs in its own subprocess (several models in one CPU process crashed natively on Windows).
     Contrasts B-A, C_top2-B, C_all6-C_top2 with a session_key bootstrap are report-only.

  python -m scripts.eval_pt_c1_arch_locked_test
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers  # noqa: F401  # import before any model runs: a late first import crashed (0x80000003) on Windows

from scripts.compare_pt_c1_arch import session_bootstrap_ci
from scripts.densevid_eval_py3 import _scorers
from scripts.eval_pt_c1_person_v5_paper_suite import (
    MODELS_DIR,
    T_STEPS,
    coco_scores,
    free,
    full_report,
    generate,
    load_split,
    prefix_live_eval,
)
from scripts.train_pt_c1_person_arch import load_arch_checkpoint

ROOT = Path(__file__).resolve().parents[1]
ARCH_DIR = ROOT / "output/pt_c1_arch"
RUNS_DIR = ARCH_DIR / "kaggle_out/out"
OUT_DIR = ARCH_DIR / "locked_test"
MARKER = ARCH_DIR / "TEST_RUN_DONE.txt"
ARMS = ("A_gru", "B_transformer", "C_gpt2_top2", "C_gpt2_all6")
SEEDS = (42, 102, 202)
SANITY_MAX_METEOR_DIFF = 0.3
LIVE_WINDOW = 3
CPU_THREADS = "4"  # unpinned MKL threads crashed GPT-2 matmul natively on this Windows CPU
MAX_ATTEMPTS = 3
ATTEMPTS: dict[str, int] = {}
CONTRASTS = (("B_minus_A", "B_transformer", "A_gru"), ("C_top2_minus_B", "C_gpt2_top2", "B_transformer"),
             ("C_all6_minus_C_top2", "C_gpt2_all6", "C_gpt2_top2"))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lr_tag(mult: float) -> str:
    return str(int(mult)) if float(mult).is_integer() else str(mult)


def pick_final_runs() -> dict[str, dict[str, Any]]:
    """Per arm: the seed with the highest Fixed-Val selection score at the chosen LR (ties: lower seed)."""
    lr = json.loads((RUNS_DIR / "LR_CHOICE.json").read_text(encoding="utf-8"))["chosen_lr"]
    plan: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        cands = []
        for seed in SEEDS:
            stem = f"{arm}_s{seed}_lr{lr_tag(lr[arm])}_f1"
            js, pt = RUNS_DIR / f"{stem}.json", RUNS_DIR / f"{stem}.pt"
            if not js.is_file() or not pt.is_file():
                raise FileNotFoundError(f"Missing run files for {stem}")
            score = float(json.loads(js.read_text(encoding="utf-8"))["selection_score"])
            cands.append((-score, seed, stem, pt))
        _, seed, stem, pt = min(cands)
        plan[arm] = {"seed": seed, "stem": stem, "checkpoint": str(pt.relative_to(ROOT)).replace("\\", "/"),
                     "sha256": sha256(pt), "selection_score": -min(cands)[0], "lr_mult": lr[arm]}
    return plan


def kaggle_fixed_val_meteor(arm: str, seed: int) -> float:
    stage1 = json.loads((ARCH_DIR / "STAGE1.json").read_text(encoding="utf-8"))
    for row in stage1["per_run"][arm]:
        if int(row["seed"]) == seed:
            return float(row["METEOR"])
    raise KeyError(f"{arm} s{seed} not in STAGE1.json")


def write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8", newline="\n")
    tmp.replace(path)


def worker_sanity(arm: str, spec: dict[str, Any]) -> None:
    """Fixed-Val only. Runs in its own process (several models in one CPU process crashed natively)."""
    scorers = _scorers()
    va = load_split("va")
    lm = load_arch_checkpoint(ROOT / spec["checkpoint"], "cpu")
    preds, ms = generate(lm, va["t"], va["c"], va["tr"], va["co"], va["p"], "cpu")
    free(lm)
    corpus, _ = coco_scores(preds, va["caps"], scorers)
    kag = json.loads((RUNS_DIR / f"captions_{arm}_s{spec['seed']}.json").read_text(encoding="utf-8"))["fixed_val"]
    same = float(np.mean([a.strip() == b.strip() for a, b in zip(preds, kag, strict=True)]))
    ref = kaggle_fixed_val_meteor(arm, spec["seed"])
    write_json(OUT_DIR / f"sanity_{arm}.json", {
        "cpu_METEOR": corpus["METEOR"], "kaggle_METEOR": ref, "diff": round(corpus["METEOR"] - ref, 2),
        "identical_caption_share": round(same, 4), "cpu_ms_per_person": round(ms, 2)})
    log(f"[sanity] {arm} s{spec['seed']}: CPU METEOR {corpus['METEOR']:.2f} vs Kaggle {ref:.2f}, identical {same:.1%}")


def worker_test(arm: str, spec: dict[str, Any]) -> None:
    """Locked-Test for one arm, once. Only allowed after the orchestrator wrote the marker."""
    out = OUT_DIR / f"test_{arm}.json"
    if not MARKER.exists() or out.exists():
        raise RuntimeError(f"Refusing Locked-Test for {arm}: marker missing or {out.name} already exists")
    scorers = _scorers()
    te = load_split("te")
    lm = load_arch_checkpoint(ROOT / spec["checkpoint"], "cpu")
    preds, ms = generate(lm, te["t"], te["c"], te["tr"], te["co"], te["p"], "cpu")
    full = {"seed": spec["seed"], **full_report(preds, te, scorers, ms)}
    live = prefix_live_eval(lm, te, scorers, "cpu", LIVE_WINDOW)["curves"]
    free(lm)
    _, per = coco_scores(preds, te["caps"], scorers)
    write_json(out, {"full": full, "prefix_live": live, "preds": preds, "per_tube_METEOR": per["METEOR"].tolist()})
    log(f"[LOCKED-TEST] {arm} s{spec['seed']}: {full}")


def run_worker(arm: str, phase: str) -> int:
    """Run one arm in a fresh process with fixed CPU threads; retry a native crash that wrote no output.

    A crashed worker writes nothing, so no score of it was ever seen; the retry count is kept in the report.
    """
    out = OUT_DIR / (f"sanity_{arm}.json" if phase == "sanity" else f"test_{arm}.json")
    if out.exists():
        log(f"Reusing {out.name}")
        return 0
    env = {**os.environ, "OMP_NUM_THREADS": CPU_THREADS, "MKL_NUM_THREADS": CPU_THREADS, "CUDA_VISIBLE_DEVICES": "-1"}
    cmd = [sys.executable, "-X", "faulthandler", "-m", "scripts.eval_pt_c1_arch_locked_test", "--worker", phase, arm]
    for attempt in range(1, MAX_ATTEMPTS + 1):
        rc = subprocess.run(cmd, cwd=ROOT, env=env, check=False).returncode
        ATTEMPTS[f"{phase}:{arm}"] = attempt
        if rc == 0 and out.exists():
            return 0
        log(f"Worker {phase} {arm} attempt {attempt} failed with rc={rc}")
        if out.exists():
            return rc
    return 1


def aggregate(plan: dict[str, dict[str, Any]], sanity: dict[str, Any]) -> None:
    te = load_split("te")
    rows = [json.loads(x) for x in (MODELS_DIR / "n4_locked_test_manifest.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    session_keys = [str(r["session_key"]) for r in rows]
    res = {arm: json.loads((OUT_DIR / f"test_{arm}.json").read_text(encoding="utf-8")) for arm in plan}
    report: dict[str, Any] = {
        "n_tubes": len(te["caps"]), "n_sessions": len(set(session_keys)), "device": "cpu", "plan": plan,
        "sanity_fixed_val": sanity, "arms": {a: r["full"] for a, r in res.items()},
        "prefix_live": {a: r["prefix_live"] for a, r in res.items()}, "contrasts_report_only": {},
        "worker_attempts": ATTEMPTS,
    }
    for name, hi, lo in CONTRASTS:
        diff = 100.0 * (np.asarray(res[hi]["per_tube_METEOR"]) - np.asarray(res[lo]["per_tube_METEOR"]))
        report["contrasts_report_only"][name] = {
            "mean_delta": round(float(diff.mean()), 3),
            "ci95_session_bootstrap": [round(x, 3) for x in session_bootstrap_ci(diff, session_keys)],
        }
    write_json(OUT_DIR / "LOCKED_TEST_REPORT.json", report)
    write_json(OUT_DIR / "LOCKED_TEST_PREDS.json", {"tube_ids": te["tube_ids"], "refs": te["caps"], "domains": te["domains"],
                                                    "preds": {a: r["preds"] for a, r in res.items()}})
    log(f"Done. T_STEPS={T_STEPS}. Report: {OUT_DIR / 'LOCKED_TEST_REPORT.json'}")


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        torch.set_grad_enabled(False)
        phase, arm = sys.argv[2], sys.argv[3]
        spec = json.loads((OUT_DIR / "TEST_PLAN.json").read_text(encoding="utf-8"))[arm]
        (worker_sanity if phase == "sanity" else worker_test)(arm, spec)
        return 0
    if MARKER.exists():
        log(f"STOP: {MARKER} exists, Locked-Test was already read for stage 1.")
        return 2
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plan = pick_final_runs()
    write_json(OUT_DIR / "TEST_PLAN.json", plan)
    log("Final checkpoints: " + ", ".join(f"{a}=s{p['seed']}" for a, p in plan.items()))

    for arm in plan:
        if run_worker(arm, "sanity") != 0:
            log("STOP before reading Locked-Test: a sanity worker failed")
            return 4
    sanity = {arm: json.loads((OUT_DIR / f"sanity_{arm}.json").read_text(encoding="utf-8")) for arm in plan}
    write_json(OUT_DIR / "SANITY_FIXED_VAL.json", sanity)
    bad = [a for a, s in sanity.items() if abs(s["diff"]) > SANITY_MAX_METEOR_DIFF]
    if bad:
        log(f"STOP before reading Locked-Test: CPU vs Kaggle METEOR differs too much for {bad}")
        return 3

    MARKER.write_text(
        f"Stage-1 Locked-Test read {time.strftime('%Y-%m-%d %H:%M:%S')} for "
        + ", ".join(f"{a} s{p['seed']}" for a, p in plan.items()) + "\n", encoding="utf-8", newline="\n")
    failed = [arm for arm in plan if run_worker(arm, "test") != 0]
    if failed:
        log(f"Locked-Test worker failed for {failed} after {MAX_ATTEMPTS} attempts; marker kept, needs a ledger note")
        return 5
    aggregate(plan, sanity)
    return 0


if __name__ == "__main__":
    sys.exit(main())
