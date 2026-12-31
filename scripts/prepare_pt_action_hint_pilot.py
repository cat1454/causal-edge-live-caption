"""Build the 200-tube Qwen3-VL-32B pilot with action-label hints (local, 0 CU). Train split only.

  python -m scripts.prepare_pt_action_hint_pilot      # writes output/pt_action_hint_pilot/{manifest.jsonl, strips.zip, CRITERIA.json}
  python -m scripts.prepare_pt_action_hint_pilot --score <teacher jsonl>

Sources: Charades transitions + HMDB51 + CCTV-HAR + MSRDailyActivity3D tubes. 40 tubes are also sent
without the hint (`<tube_id>#nohint`) as a control. The decision rule is written to CRITERIA.json before
any caption exists, and scoring reuses the WiMANS keyword scorer unchanged.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from online_lvc_pt.wimans_bench import describes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pt_action_hint_pilot"
SEED = 20261215
SOURCES = {
    "charades_transition": ROOT / "output/pt_charades_transitions/tubes/all/charades_transition_tubes.jsonl",
    "hmdb51": Path("D:/datasets/hmdb51/tubes/tubes.jsonl"),
    "cctv_har": Path("D:/datasets/cctv_har/tubes/tubes.jsonl"),
    "msr_daily3d": Path("D:/datasets/msr_daily3d/tubes/tubes.jsonl"),
}
# (dataset, action or "*other*") -> count
QUOTA = {
    ("charades_transition", "sit_down"): 30, ("charades_transition", "stand_up"): 30,
    ("hmdb51", "sit_down"): 15, ("hmdb51", "stand_up"): 15, ("hmdb51", "wave"): 20, ("hmdb51", "pick_up"): 15,
    ("hmdb51", "walk"): 10, ("hmdb51", "*other*"): 10,
    ("cctv_har", "pick_up"): 10, ("cctv_har", "sit"): 5, ("cctv_har", "stand"): 5, ("cctv_har", "walk"): 5,
    ("cctv_har", "fall"): 5,
    ("msr_daily3d", "sit_down"): 8, ("msr_daily3d", "stand_up"): 8, ("msr_daily3d", "walk"): 4,
    ("msr_daily3d", "*other*"): 5,
}
NOHINT_N = 40
SCORED = ("walk", "wave", "pick_up", "sit_down", "stand_up")
HINT_TEXT = {
    "sit_down": "sitting down", "stand_up": "standing up", "pick_up": "picking something up", "wave": "waving a hand",
    "walk": "walking", "turn": "turning around", "sit": "sitting", "stand": "standing", "fall": "falling down",
    "fall_floor": "falling to the floor", "lying_down": "lying down", "run": "running", "climb_stairs": "climbing stairs",
    "brush_hair": "brushing hair", "shake_hands": "shaking hands", "cheer_up": "cheering with raised arms",
    "sit_still": "sitting still", "lie_down_on_sofa": "lying down on a sofa", "call_cellphone": "talking on a phone",
    "toss_paper": "tossing a paper", "use_laptop": "using a laptop", "use_vacuum_cleaner": "using a vacuum cleaner",
    "write_on_a_paper": "writing on paper", "play_game": "playing a game", "play_guitar": "playing a guitar",
    "read_book": "reading a book",
}
PRIVACY_RE = re.compile(r"\b(man|men|woman|women|male|female|boy|girl|lady|guy|gentleman|old|young|elderly|child|kid)\b", re.IGNORECASE)
CRITERIA = {
    "go_full_labeling_if": "hint mention rate on scored actions (walk, wave, pick_up, sit_down, stand_up) >= 70% "
    "AND parse_ok >= 98% AND privacy-term captions == 0 AND parrot guard passes",
    "parrot_guard": "on transition tubes whose pose check says the motion is NOT visible (pose_verified == false), "
    "the hint mention rate must be at least 10 points below the rate on pose_verified == true tubes; otherwise the "
    "prompt is copying the label and must be revised before any full run",
    "reference_baseline": "Qwen3-VL-8B old prompt mentioned the action in ~43% of Charades action tubes",
    "scorer": "online_lvc_pt.wimans_bench.describes, unchanged (keywords never tuned on these captions)",
    "control": f"{NOHINT_N} tubes captioned again without the hint, reported only",
}


def hint_for(action: str) -> str:
    return HINT_TEXT.get(action, action.replace("_", " "))


def load_rows() -> list[dict[str, Any]]:
    rows = []
    for ds, path in SOURCES.items():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                if r["split"] == "train":
                    rows.append({**r, "dataset": ds})
    return rows


def select(rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    pools: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    named = {k for k in QUOTA if k[1] != "*other*"}
    for r in rows:
        key = (r["dataset"], r["action"])
        pools[key if key in named else (r["dataset"], "*other*")].append(r)
    picked = []
    for key, n in QUOTA.items():
        pool = sorted(pools[key], key=lambda r: r["tube_id"])
        if len(pool) < n:
            raise ValueError(f"pool {key} has {len(pool)} < {n}")
        picked.extend(rng.sample(pool, n))
    return picked


def strip_path(r: dict[str, Any]) -> Path:
    p = Path(r["jpg_path"])
    return p if p.is_absolute() else ROOT / p


def run_prepare() -> None:
    rng = random.Random(SEED)
    picked = select(load_rows(), rng)
    scored = [r for r in picked if r["action"] in SCORED]
    control = {r["tube_id"] for r in rng.sample(sorted(scored, key=lambda r: r["tube_id"]), NOHINT_N)}
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = []
    with zipfile.ZipFile(OUT / "strips.zip", "w", compression=zipfile.ZIP_STORED) as zf:
        for r in picked:
            name = f"{r['tube_id']}.jpg"
            zf.write(strip_path(r), name)
            base = {"tube_id": r["tube_id"], "strip_name": name, "coco_nearby": r.get("coco_nearby", []),
                    "dataset": r["dataset"], "action": r["action"], "pose_verified": r.get("pose_verified")}
            manifest.append({**base, "action_hint": hint_for(r["action"])})
            if r["tube_id"] in control:
                manifest.append({**base, "tube_id": f"{r['tube_id']}#nohint", "action_hint": None})
    (OUT / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in manifest), encoding="utf-8")
    (OUT / "CRITERIA.json").write_text(json.dumps({**CRITERIA, "seed": SEED, "quota": {f"{a}/{b}": n for (a, b), n in QUOTA.items()}}, indent=1), encoding="utf-8")
    print(json.dumps({"tubes": len(picked), "requests": len(manifest), "by_dataset": dict(Counter(r["dataset"] for r in picked)),
                      "zip_mb": round((OUT / "strips.zip").stat().st_size / 1e6, 2)}))


def mention_rate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    hits = [describes(r["caption"], r["action"]) for r in rows]
    return {"n": len(hits), "rate": round(100.0 * sum(hits) / max(1, len(hits)), 1)}


def run_score(teacher_jsonl: Path) -> None:
    man = {m["tube_id"]: m for m in (json.loads(ln) for ln in (OUT / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())}
    caps = [json.loads(ln) for ln in teacher_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = [{**man[c["tube_id"]], **c} for c in caps if c["tube_id"] in man]
    hinted = [r for r in rows if r["action_hint"] is not None]
    sc_h = [r for r in hinted if r["action"] in SCORED]
    sc_n = [r for r in rows if r["action_hint"] is None]
    paired = {r["tube_id"].split("#")[0] for r in sc_n}
    trans = [r for r in sc_h if r["action"] in ("sit_down", "stand_up")]
    report = {
        "captions": len(rows),
        "missing": len(man) - len(rows),
        "parse_ok_pct": round(100.0 * sum(r["parse_ok"] for r in rows) / max(1, len(rows)), 2),
        "privacy_term_captions": sum(1 for r in rows if PRIVACY_RE.search(r["caption"])),
        "unclear_pct": round(100.0 * sum(r["clarity"] == "unclear" for r in rows) / max(1, len(rows)), 1),
        "hint_mention_scored": mention_rate(sc_h),
        "hint_mention_by_action": {a: mention_rate([r for r in sc_h if r["action"] == a]) for a in SCORED},
        "hint_mention_by_dataset": {d: mention_rate([r for r in sc_h if r["dataset"] == d]) for d in SOURCES},
        "control_same_tubes_hint": mention_rate([r for r in sc_h if r["tube_id"] in paired]),
        "control_same_tubes_nohint": mention_rate(sc_n),
        "parrot_pose_true": mention_rate([r for r in trans if r["pose_verified"] is True]),
        "parrot_pose_false": mention_rate([r for r in trans if r["pose_verified"] is False]),
        "frame_word_captions_hinted": sum(1 for r in hinted if re.search(r"\bframes?\b", r["caption"], re.IGNORECASE)),
        "over_22_words_hinted": sum(1 for r in hinted if len(r["caption"].split()) > 22),
        "unique_caption_pct": round(100.0 * len({r["caption"] for r in hinted}) / max(1, len(hinted)), 1),
    }
    t, f = report["parrot_pose_true"], report["parrot_pose_false"]
    parrot_ok = f["n"] == 0 or f["rate"] <= t["rate"] - 10.0
    report["parrot_guard_pass"] = parrot_ok
    report["decision"] = "GO" if (report["hint_mention_scored"]["rate"] >= 70.0 and report["parse_ok_pct"] >= 98.0
                                  and report["privacy_term_captions"] == 0 and parrot_ok) else "NO_GO"
    (OUT / "PILOT_SCORE.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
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
