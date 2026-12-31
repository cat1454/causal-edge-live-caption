"""Full teacher labelling of the everyday-action families that passed the pilot (train split only).

  python -m scripts.prepare_pt_daily_action_full            # manifest.jsonl, strips.zip, FILTER.json (0 CU)
  python -m scripts.prepare_pt_daily_action_full --merge    # silver_train.jsonl + SUMMARY.json after labelling

Families: those in PILOT_SCORE.json minus `pick_up` (dropped on the user's decision: its keyword rule accepts
"leaning forward"). Tubes already captioned with the same teacher and prompt in either pilot are not sent again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from online_lvc_pt.action_agreement import FAMILY_OF, agrees
from scripts.prepare_pt_action_hint_pilot import (
    PRIVACY_RE,
    ROOT,
    hint_for,
    strip_path,
)
from scripts.prepare_pt_daily_action_pilot import OUT as PILOT
from scripts.prepare_pt_daily_action_pilot import load_clean_rows

OUT = ROOT / "output/pt_daily_action_full"
SEED = 20261217
DROPPED_FAMILIES = ("pick_up",)
PROMPT = "v5+hint_v2"
RAW_NAME = "vlm_v5_32b_silver_raw.jsonl"
PRIOR_CAPTIONS = (ROOT / "output/pt_action_hint_pilot/teacher_v2" / RAW_NAME, PILOT / "teacher" / RAW_NAME)
LAYOUT_RE = re.compile(r"\b(frames?|panels?|images?|grid|sequence)\b", re.IGNORECASE)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def reject_reason(cap: dict[str, Any], action: str) -> str | None:
    """Why a caption may not enter training (None = keep). Fixed before the full captions exist."""
    text = cap["caption"]
    if not cap["parse_ok"]:
        return "parse"
    if cap["clarity"] == "unclear":
        return "unclear"
    if PRIVACY_RE.search(text):
        return "privacy"
    if LAYOUT_RE.search(text):
        return "layout_word"
    return None if agrees(text, action) else "disagrees_with_label"


def prior_captions() -> dict[str, dict[str, Any]]:
    """Reusable pilot captions: hinted with the true label (no controls, no wrong-label requests)."""
    return {c["tube_id"]: c for p in PRIOR_CAPTIONS for c in read_jsonl(p) if c["prompt"] == PROMPT and "#" not in c["tube_id"]}


def target_rows() -> list[dict[str, Any]]:
    passed = set(json.loads((PILOT / "PILOT_SCORE.json").read_text(encoding="utf-8"))["label_families"]) - set(DROPPED_FAMILIES)
    return sorted((r for r in load_clean_rows() if FAMILY_OF[r["action"]] in passed), key=lambda r: r["tube_id"])


def run_prepare() -> None:
    if any(OUT.glob("teacher*/*.jsonl")):
        raise FileExistsError(f"{OUT} already has captions")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, prior = target_rows(), prior_captions()
    todo = [r for r in rows if r["tube_id"] not in prior]
    random.Random(SEED).shuffle(todo)  # an interrupted run still covers every family
    with zipfile.ZipFile(OUT / "strips.zip", "w", compression=zipfile.ZIP_STORED) as zf:
        for r in todo:
            zf.write(strip_path(r), f"{r['tube_id']}.jpg")
    manifest = [{"tube_id": r["tube_id"], "strip_name": f"{r['tube_id']}.jpg", "coco_nearby": r.get("coco_nearby", []),
                 "dataset": r["dataset"], "action": r["action"], "action_hint": hint_for(r["action"])} for r in todo]
    (OUT / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in manifest), encoding="utf-8", newline="\n")
    scorer = hashlib.sha256((ROOT / "online_lvc_pt/action_agreement.py").read_bytes()).hexdigest()
    (OUT / "FILTER.json").write_text(json.dumps({
        "keep_if": "parse_ok, clarity != unclear, no privacy term, no layout word, caption agrees with the dataset label",
        "layout_regex": LAYOUT_RE.pattern, "scorer_sha256": scorer, "dropped_families": DROPPED_FAMILIES, "seed": SEED}, indent=1),
        encoding="utf-8", newline="\n")
    print(json.dumps({"target_tubes": len(rows), "reused": len(rows) - len(todo), "to_label": len(todo),
                      "by_family": dict(Counter(FAMILY_OF[r["action"]] for r in todo)),
                      "zip_mb": round((OUT / "strips.zip").stat().st_size / 1e6, 1)}))


def run_merge() -> None:
    frozen = json.loads((OUT / "FILTER.json").read_text(encoding="utf-8"))["scorer_sha256"]
    if hashlib.sha256((ROOT / "online_lvc_pt/action_agreement.py").read_bytes()).hexdigest() != frozen:
        raise RuntimeError("action_agreement.py changed after FILTER.json was written")
    caps = {**prior_captions(), **{c["tube_id"]: c for c in read_jsonl(OUT / "teacher" / RAW_NAME)}}
    rows = target_rows()
    missing = [r["tube_id"] for r in rows if r["tube_id"] not in caps]
    if missing:
        raise ValueError(f"{len(missing)} tubes have no caption")
    kept, reasons = [], Counter()
    for r in rows:
        why = reject_reason(caps[r["tube_id"]], r["action"])
        reasons[why or "kept"] += 1
        if why is None:
            kept.append({**{k: r[k] for k in ("tube_id", "dataset", "action", "video_id", "session_key", "split")},
                         "family": FAMILY_OF[r["action"]], **caps[r["tube_id"]], "label_source": "silver", "review": "pending"})
    (OUT / "silver_train.jsonl").write_text("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in kept), encoding="utf-8", newline="\n")
    total = Counter(FAMILY_OF[r["action"]] for r in rows)
    fam = Counter(k["family"] for k in kept)
    summary = {"captioned": len(rows), "kept": len(kept), "outcome": dict(reasons),
               "kept_by_family": {f: f"{fam[f]}/{n}" for f, n in total.most_common()},
               "kept_by_dataset": dict(Counter(k["dataset"] for k in kept)),
               "unique_caption_pct": round(100 * len({k["caption"] for k in kept}) / max(1, len(kept)), 1)}
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--merge", action="store_true")
    run_merge() if ap.parse_args().merge else run_prepare()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
