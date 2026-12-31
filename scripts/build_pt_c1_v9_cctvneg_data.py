"""Extra train tubes of `v9-cctvneg`: the 870 tubes of v7/v8 plus the CCTV-HAR walk/run/pick_up counter-examples (CPU, 0 CU).

  python -m scripts.build_pt_c1_v9_cctvneg_data
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

from online_lvc_pt.c1_person_model import CLARITY_TO_IDX, encode_coco_nearby_multihot
from online_lvc_pt.tube_identity import keeps_person
from scripts.build_pt_c1_v7_daily_data import FEATS, ROOT, V5_DIR, normalise, video_key
from scripts.build_pt_c1_v7_daily_data import OUT as V7_DIR
from scripts.filter_pt_n4_v2_silver import check_v2_consensus
from scripts.prepare_pt_action_hint_pilot import SOURCES
from scripts.prepare_pt_cctv_negatives import OUT as SILVER_DIR
from scripts.prepare_pt_cctv_negatives import SOURCE
from scripts.prepare_pt_daily_action_full import read_jsonl

OUT = ROOT / "output/pt_c1_v9_cctvneg"


def main() -> int:
    silver = {r["tube_id"]: r for r in read_jsonl(SILVER_DIR / "silver_train.jsonl")}
    path, dropped = SOURCES[SOURCE], Counter()
    with np.load(path.with_suffix(".npz")) as z:
        bank = {k: z[k] for k in FEATS}
    rows, feats = [], []
    for i, r in enumerate(read_jsonl(path)):
        if r["tube_id"] not in silver:
            continue
        cap, row = silver[r["tube_id"]], {**r, "dataset": SOURCE}
        n_obs = r["run_steps"][1] - r["run_steps"][0] + 1
        if r["split"] != "train" or not keeps_person(bank["tight_cls"][i], [0, n_obs - 1]):  # arrays are packed to the front
            dropped["left_person"] += 1
            continue
        ok, reasons, _ = check_v2_consensus(cap, row, pose_seq=bank["pose_raw"][i].astype(np.float32))
        if not ok:
            dropped.update(x.split(":")[0] for x in reasons)
            continue
        rows.append({**row, "family": cap["family"], "caption": cap["caption"], "clarity": cap["clarity"]})
        feats.append({k: bank[k][i] for k in FEATS})

    hold = read_jsonl(V7_DIR / "holdout.jsonl")
    for key in (lambda r: video_key(r["dataset"], r["video_id"]), lambda r: (r["dataset"], r["session_key"])):
        if {key(r) for r in rows} & {key(r) for r in hold}:
            raise RuntimeError("leak: a counter-example shares a video or recording group with the holdout")
    with np.load(V5_DIR / "n4_v5_packed_cache.npz") as d:
        norm = {k[3:]: d[k].astype(np.float32) for k in d.files if k.startswith("ns_")}
    new = normalise({k: np.stack([f[k] for f in feats]) for k in FEATS}, norm)
    new["co"] = np.stack([encode_coco_nearby_multihot(r.get("coco_nearby", [])) for r in rows])
    new["cl"] = np.array([CLARITY_TO_IDX.get(r["clarity"], 1) for r in rows], dtype=np.int64)
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(V7_DIR / "extra_train.npz") as z:
        np.savez(OUT / "extra_train.npz", **{k: np.concatenate([z[k], new[k].astype(z[k].dtype)]) for k in z.files})
    old = read_jsonl(V7_DIR / "extra_train.jsonl")
    (OUT / "extra_train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in [*old, *rows]), encoding="utf-8", newline="\n")
    summary = {"v8_tubes": len(old), "new": len(rows), "new_by_family": dict(Counter(r["family"] for r in rows)), "dropped": dict(dropped),
               "cctv_har_by_family": dict(Counter(r["family"] for r in [*old, *rows] if r["dataset"] == SOURCE))}
    (OUT / "DATA_SUMMARY.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
