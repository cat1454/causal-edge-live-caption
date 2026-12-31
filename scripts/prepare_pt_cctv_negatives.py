"""Silver captions for the CCTV-HAR train tubes that show no fall (walk, run, pick_up): counter-examples to `fall` (0 CU).

CCTV-HAR gave only fall and lie_down tubes to v7/v8, so v8 calls 66% of its walk/run/pick_up holdout tubes a fall.

  python -m scripts.prepare_pt_cctv_negatives            # manifest, FILTER.json, Kaggle dataset and kernel folders; nothing is pushed
  python -m scripts.prepare_pt_cctv_negatives --merge    # silver_train.jsonl + SUMMARY.json from teacher/

Push afterwards (only with the user's go-ahead), from inside each folder because the CLI fails on nested paths on Windows:
  kaggle datasets create -p . --dir-mode zip
  kaggle kernels push -p . --accelerator NvidiaTeslaT4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from online_lvc_pt.action_agreement import FAMILY_OF, agrees
from scripts.prepare_pt_action_hint_pilot import PRIVACY_RE, ROOT, hint_for, strip_path
from scripts.prepare_pt_daily_action_full import (
    LAYOUT_RE,
    RAW_NAME,
    prior_captions,
    read_jsonl,
)
from scripts.prepare_pt_daily_action_pilot import load_clean_rows

OUT = ROOT / "output/pt_cctv_negatives"
DS_DIR, KERNEL_DIR = ROOT / "output/kaggle_pt_cctv_label_ds", ROOT / "output/kaggle_pt_cctv_label_kernel"
OWNER, DS_SLUG, KERNEL_SLUG = "pipilegend", "pbl6-cctv-neg-label", "pbl6-pt-cctv-neg-label"
RUNNER = "scripts/kaggle_pt_label32b_runner.py"
TEACHER_CODE = "scripts/colab_pt_action_hint_label32b.py"
SOURCE, SEED = "cctv_har", 20261218
ACCEPT = {"walk": ("walk",), "run": ("run", "walk"), "pick_up": ("pick_up",)}
FORBIDDEN = ("fall", "lying_down")


def reject_reason(cap: dict[str, Any], action: str) -> str | None:
    """Why a counter-example caption may not enter training (None = keep). Fixed before the captions exist."""
    text = cap["caption"]
    if not cap["parse_ok"]:
        return "parse"
    if cap["clarity"] == "unclear":
        return "unclear"
    if PRIVACY_RE.search(text):
        return "privacy"
    if LAYOUT_RE.search(text):
        return "layout_word"
    if any(agrees(text, a) for a in FORBIDDEN):
        return "claims_fall_or_lying"
    return None if any(agrees(text, a) for a in ACCEPT[action]) else "disagrees_with_label"


def target_rows() -> list[dict[str, Any]]:
    return sorted((r for r in load_clean_rows() if r["dataset"] == SOURCE and r["action"] in ACCEPT), key=lambda r: r["tube_id"])


def fresh_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def dump(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8", newline="\n")


def run_prepare() -> None:
    if any(OUT.glob("teacher/*.jsonl")):
        raise FileExistsError(f"{OUT} already has captions")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = target_rows()
    random.Random(SEED).shuffle(rows)
    manifest = "".join(json.dumps({"tube_id": r["tube_id"], "strip_name": f"{r['tube_id']}.jpg", "coco_nearby": r.get("coco_nearby", []),
                                   "dataset": r["dataset"], "action": r["action"], "action_hint": hint_for(r["action"])}) + "\n" for r in rows)
    (OUT / "manifest.jsonl").write_text(manifest, encoding="utf-8", newline="\n")
    scorer = hashlib.sha256((ROOT / "online_lvc_pt/action_agreement.py").read_bytes()).hexdigest()
    dump(OUT / "FILTER.json", {"keep_if": "parse_ok, clear, no privacy or layout word, claims no fall or lying, agrees with the label (run may be told as walking)",
                               "accept": ACCEPT, "forbidden": FORBIDDEN, "scorer_sha256": scorer, "seed": SEED, "split": "train only"})
    ds = fresh_dir(DS_DIR)
    (ds / "strips").mkdir()
    (ds / "scripts").mkdir()
    for r in rows:
        shutil.copy2(strip_path(r), ds / "strips" / f"{r['tube_id']}.jpg")
    shutil.copy2(ROOT / TEACHER_CODE, ds / TEACHER_CODE)
    (ds / "label_manifest.jsonl").write_text(manifest, encoding="utf-8", newline="\n")
    dump(ds / "dataset-metadata.json", {"title": "PBL6 CCTV neg label", "id": f"{OWNER}/{DS_SLUG}", "licenses": [{"name": "other"}]})
    kernel = fresh_dir(KERNEL_DIR)
    shutil.copy2(ROOT / RUNNER, kernel / Path(RUNNER).name)
    dump(kernel / "kernel-metadata.json", {
        "id": f"{OWNER}/{KERNEL_SLUG}", "title": "PBL6 PT CCTV neg label", "code_file": Path(RUNNER).name, "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{OWNER}/{DS_SLUG}"], "kernel_sources": [], "competition_sources": []})
    print(json.dumps({"tubes": len(rows), "by_action": dict(Counter(r["action"] for r in rows)),
                      "already_labelled_on_colab": sum(r["tube_id"] in prior_captions() for r in rows)}))


def run_merge() -> None:
    frozen = json.loads((OUT / "FILTER.json").read_text(encoding="utf-8"))["scorer_sha256"]
    if hashlib.sha256((ROOT / "online_lvc_pt/action_agreement.py").read_bytes()).hexdigest() != frozen:
        raise RuntimeError("action_agreement.py changed after FILTER.json was written")
    caps, rows, prior = {c["tube_id"]: c for c in read_jsonl(OUT / "teacher" / RAW_NAME)}, target_rows(), prior_captions()
    if missing := [r["tube_id"] for r in rows if r["tube_id"] not in caps]:
        raise ValueError(f"{len(missing)} tubes have no caption")
    kept, outcome = [], {a: Counter() for a in ACCEPT}
    for r in rows:
        why = reject_reason(caps[r["tube_id"]], r["action"])
        outcome[r["action"]][why or "kept"] += 1
        if why is None:
            kept.append({**{k: r[k] for k in ("tube_id", "dataset", "action", "video_id", "session_key", "split")}, "family": FAMILY_OF[r["action"]],
                         **caps[r["tube_id"]], "label_source": "silver", "review": "pending"})
    (OUT / "silver_train.jsonl").write_text("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in kept), encoding="utf-8", newline="\n")
    both = [r for r in rows if r["tube_id"] in prior]
    same = [(reject_reason(prior[r["tube_id"]], r["action"]) is None) == (reject_reason(caps[r["tube_id"]], r["action"]) is None) for r in both]
    summary = {"captioned": len(rows), "kept": len(kept), "outcome": {a: dict(c) for a, c in outcome.items()},
               "colab_check": {"tubes": len(both), "same_keep_decision": sum(same),
                               "identical_caption": sum(prior[r["tube_id"]]["caption"] == caps[r["tube_id"]]["caption"] for r in both)}}
    dump(OUT / "SUMMARY.json", summary)
    print(json.dumps(summary, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--merge", action="store_true")
    run_merge() if ap.parse_args().merge else run_prepare()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
