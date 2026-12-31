"""Build (and later score) the everyday-action teacher pilot: label hint + agreement filter (local, 0 CU). Train split only.

  python -m scripts.prepare_pt_daily_action_pilot                   # manifest.jsonl, strips.zip, CRITERIA.json, POOL.json
  python -m scripts.prepare_pt_daily_action_pilot --score <teacher jsonl>

Follows pt-action-hint-32b-pilot-v2 (NO_GO at a pooled 69.4%). Here a caption may enter training only if it agrees
with the dataset label (`online_lvc_pt.action_agreement`), so the pilot measures (a) the usable share per action family and
(b) whether the teacher copies a WRONG label. No tube of the earlier pilot is reused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from online_lvc_pt.action_agreement import FAMILIES, FAMILY_OF, agrees
from scripts.prepare_pt_action_hint_pilot import OUT as OLD_PILOT
from scripts.prepare_pt_action_hint_pilot import (
    PRIVACY_RE,
    ROOT,
    SOURCES,
    hint_for,
    strip_path,
)

OUT = ROOT / "output/pt_daily_action_pilot"
SEED = 20261216
HMDB_MIN_STEP_COS = 0.75  # below it HMDB51 (movies) shows shot cuts; 95% of uncut MSR clips are >= 0.77
MIN_POOL = 12
QUOTA_DEFAULT = 14
QUOTA = {"stand_up": 30, "sit_down": 20}
WRONG_N = 40
WRONG_ACTIONS = ("pour", "clap", "brush_hair", "eat", "climb_stairs", "fall", "wave", "run", "use_laptop")
MIN_FAMILY_AGREE_PCT = 50.0
MAX_WRONG_COPY_PCT = 10.0
MIN_PARSE_OK_PCT = 98.0
MIN_EXPECTED_USABLE = 800
CRITERIA = {
    "label_family_if": f"agreement >= {MIN_FAMILY_AGREE_PCT}% on the family's fresh pilot tubes; other families are not labelled",
    "go_full_labeling_if": f"wrong-label copying <= {MAX_WRONG_COPY_PCT}% AND parse_ok >= {MIN_PARSE_OK_PCT}% AND privacy-term "
    f"captions == 0 AND expected usable tubes (sum over passing families of clean pool x agreement) >= {MIN_EXPECTED_USABLE}",
    "wrong_label_copying": f"{WRONG_N} tubes are captioned a second time with a deliberately wrong label; a copy is a caption that "
    "agrees with the wrong label while the same tube's true-label caption does not",
    "train_use": "only captions that agree with the dataset label may enter training; holdout tubes are never labelled for training",
    "scorer": "online_lvc_pt.action_agreement.agrees (sha256 below), never changed after captions exist",
    "pool_filters": f"train split; HMDB51 without head-only shots and with min consecutive CLIP cosine >= {HMDB_MIN_STEP_COS}; "
    "sit/stand without pose_verified == false; static classes left out; no tube from pt_action_hint_pilot",
    "difference_from_v2": "v2 required a pooled 70% mention rate with every caption kept; here disagreeing captions are dropped, so "
    "the gate moves to per-family yield and label copying. The v2 NO_GO is unchanged.",
}


def min_step_cosine(feats: np.ndarray, run_steps: list[int]) -> float:
    """Lowest cosine between consecutive observed steps; a shot cut or identity switch gives a low value."""
    a, b = run_steps
    if b <= a:
        return 1.0
    f = feats[a : b + 1].astype(np.float32)
    f /= np.linalg.norm(f, axis=-1, keepdims=True) + 1e-8
    return float((f[1:] * f[:-1]).sum(-1).min())


def is_clean(row: dict[str, Any], step_cos: float) -> bool:
    if row["split"] != "train" or row["action"] not in FAMILY_OF:
        return False
    if row["dataset"] == "hmdb51" and (row["meta"].get("body") == "h" or step_cos < HMDB_MIN_STEP_COS):
        return False
    return not (row["action"] in ("sit_down", "stand_up") and row.get("pose_verified") is False)


def load_clean_rows() -> list[dict[str, Any]]:
    out = []
    for ds, path in SOURCES.items():
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        with np.load(path.with_suffix(".npz")) as z:
            ctx = z["ctx_cls"]
        if len(rows) != len(ctx):
            raise ValueError(f"{path}: {len(rows)} rows vs {len(ctx)} feature rows")
        for r, f in zip(rows, ctx, strict=True):
            row = {**r, "dataset": ds}
            if is_clean(row, min_step_cosine(f, r["run_steps"])):
                out.append(row)
    return out


def select(rows: list[dict[str, Any]], used: set[str], rng: random.Random) -> list[dict[str, Any]]:
    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["tube_id"]):
        if r["tube_id"] not in used:
            pools[FAMILY_OF[r["action"]]].append(r)
    picked = []
    for fam in FAMILIES:
        if len(pools[fam]) >= MIN_POOL:
            picked.extend(rng.sample(pools[fam], min(QUOTA.get(fam, QUOTA_DEFAULT), len(pools[fam]))))
    return picked


def wrong_label_rows(picked: list[dict[str, Any]], rng: random.Random) -> list[tuple[dict[str, Any], str]]:
    out = []
    for i, r in enumerate(rng.sample(picked, WRONG_N)):
        options = [a for a in WRONG_ACTIONS if FAMILY_OF[a] != FAMILY_OF[r["action"]]]
        out.append((r, options[i % len(options)]))
    return out


def run_prepare() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if any(OUT.glob("teacher*/*.jsonl")):
        raise FileExistsError(f"{OUT} already has captions; the sample and criteria are frozen")
    rng = random.Random(SEED)
    used = {json.loads(ln)["tube_id"].split("#")[0] for ln in (OLD_PILOT / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()}
    rows = load_clean_rows()
    picked = select(rows, used, rng)
    wrong = wrong_label_rows(picked, rng)
    manifest = []
    with zipfile.ZipFile(OUT / "strips.zip", "w", compression=zipfile.ZIP_STORED) as zf:
        for r in picked:
            zf.write(strip_path(r), f"{r['tube_id']}.jpg")
            manifest.append(_request(r, r["tube_id"], r["action"], None))
    manifest += [_request(r, f"{r['tube_id']}#wrong", bad, bad) for r, bad in wrong]
    pool = {f: sum(FAMILY_OF[r["action"]] == f for r in rows) for f in FAMILIES}
    n_pick = {f: sum(FAMILY_OF[r["action"]] == f for r in picked) for f in FAMILIES}
    scorer_sha = hashlib.sha256((ROOT / "online_lvc_pt/action_agreement.py").read_bytes()).hexdigest()
    (OUT / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in manifest), encoding="utf-8", newline="\n")
    _dump("CRITERIA.json", {**CRITERIA, "seed": SEED, "scorer_sha256": scorer_sha, "pilot_tubes": n_pick})
    _dump("POOL.json", pool)
    print(json.dumps({"clean_pool": sum(pool.values()), "pool": pool, "pilot": n_pick, "requests": len(manifest)}, indent=1))


def _request(r: dict[str, Any], rid: str, hinted_action: str, wrong: str | None) -> dict[str, Any]:
    return {"tube_id": rid, "strip_name": f"{r['tube_id']}.jpg", "coco_nearby": r.get("coco_nearby", []), "dataset": r["dataset"],
            "action": r["action"], "wrong_action": wrong, "action_hint": hint_for(hinted_action)}


def _dump(name: str, obj: dict[str, Any]) -> None:
    (OUT / name).write_text(json.dumps(obj, indent=1), encoding="utf-8", newline="\n")


def pct(num: float, den: int) -> float:
    return round(100.0 * num / max(1, den), 1)


def score(manifest: list[dict[str, Any]], captions: list[dict[str, Any]], pool: dict[str, int]) -> dict[str, Any]:
    cap = {c["tube_id"]: c for c in captions}
    missing = [m["tube_id"] for m in manifest if m["tube_id"] not in cap]
    if missing:
        raise ValueError(f"{len(missing)} captions missing; scoring needs the full manifest")
    true = [m for m in manifest if m["wrong_action"] is None]
    wrong = [m for m in manifest if m["wrong_action"] is not None]
    hits: dict[str, list[bool]] = defaultdict(list)
    for m in true:
        hits[FAMILY_OF[m["action"]]].append(agrees(cap[m["tube_id"]]["caption"], m["action"]))
    families = {f: {"n": len(h), "agree_pct": pct(sum(h), len(h)), "pool": pool[f]} for f, h in hits.items()}
    passing = [f for f, v in families.items() if v["agree_pct"] >= MIN_FAMILY_AGREE_PCT]
    usable = round(sum(pool[f] * sum(hits[f]) / len(hits[f]) for f in passing))
    copied = [m["tube_id"] for m in wrong if agrees(cap[m["tube_id"]]["caption"], m["wrong_action"])
              and not agrees(cap[m["tube_id"].split("#")[0]]["caption"], m["wrong_action"])]
    rows = [cap[m["tube_id"]] for m in manifest]
    report = {
        "captions": len(rows), "families": families, "label_families": passing,
        "full_labelling_tubes": sum(pool[f] for f in passing), "expected_usable": usable,
        "wrong_label_copy_pct": pct(len(copied), len(wrong)), "wrong_label_copied": copied,
        "parse_ok_pct": pct(sum(r["parse_ok"] for r in rows), len(rows)),
        "privacy_term_captions": sum(bool(PRIVACY_RE.search(r["caption"])) for r in rows),
    }
    go = (report["wrong_label_copy_pct"] <= MAX_WRONG_COPY_PCT and report["parse_ok_pct"] >= MIN_PARSE_OK_PCT
          and report["privacy_term_captions"] == 0 and usable >= MIN_EXPECTED_USABLE)
    return {**report, "decision": "GO" if go else "NO_GO"}


def run_score(teacher_jsonl: Path) -> None:
    frozen = json.loads((OUT / "CRITERIA.json").read_text(encoding="utf-8"))["scorer_sha256"]
    if hashlib.sha256((ROOT / "online_lvc_pt/action_agreement.py").read_bytes()).hexdigest() != frozen:
        raise RuntimeError("action_agreement.py changed after CRITERIA.json was written")
    man, caps = ([json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()] for p in (OUT / "manifest.jsonl", teacher_jsonl))
    report = score(man, caps, json.loads((OUT / "POOL.json").read_text(encoding="utf-8")))
    _dump("PILOT_SCORE.json", report)
    print(json.dumps(report, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--score", type=Path, default=None)
    args = ap.parse_args()
    if args.score:
        run_score(args.score)
    else:
        run_prepare()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
