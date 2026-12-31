"""Pack the everyday-action tubes for hypothesis `v7-daily` (local CPU, 0 CU, no training).

  python -m scripts.build_pt_c1_v7_daily_data

Writes output/pt_c1_v7_daily/: extra_train.npz/.jsonl (silver captions, train split) and holdout.npz/.jsonl (human action
labels only, never trained on), both normalised with the frozen v5 statistics, plus DATA_SUMMARY.json.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from online_lvc_pt.action_agreement import FAMILY_OF
from online_lvc_pt.c1_person_model import CLARITY_TO_IDX, encode_coco_nearby_multihot
from online_lvc_pt.infra.pose_vitpose import camera_invariant_pose_features
from online_lvc_pt.tube_identity import keeps_person
from scripts.filter_pt_n4_v2_silver import check_v2_consensus
from scripts.prepare_pt_action_hint_pilot import ROOT, SOURCES
from scripts.prepare_pt_daily_action_full import OUT as SILVER_DIR
from scripts.prepare_pt_daily_action_full import read_jsonl
from scripts.prepare_pt_daily_action_pilot import is_clean, min_step_cosine

OUT = ROOT / "output/pt_c1_v7_daily"
V5_DIR = ROOT / "output/pt_n4_v5/models"
V3_CHARADES = ROOT / "output/pt_n4_v3/charades_v3_manifest.jsonl"
FEATS = ("tight_cls", "ctx_cls", "pose_raw", "traj")


def holdout_is_clean(row: dict[str, Any], step_cos: float) -> bool:
    """Same cleaning as the train pool; only the split differs."""
    return row["split"] != "train" and is_clean({**row, "split": "train"}, step_cos)


def normalise(raw: dict[str, np.ndarray], norm: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    kin = camera_invariant_pose_features(torch.from_numpy(raw["pose_raw"].astype(np.float32))).numpy()
    out = {}
    for key, arr, name in (("t", raw["tight_cls"], "tight"), ("c", raw["ctx_cls"], "ctx"), ("p", kin, "pose")):
        mean, std = (norm[f"{name}_{s}"].reshape(1, 1, -1) for s in ("mean", "std"))
        out[key] = ((arr.astype(np.float32) - mean) / std).astype(np.float16)
    return {**out, "tr": raw["traj"].astype(np.float32)}


def video_key(dataset: str, video_id: str) -> str:
    return f"{dataset.split('_')[0]}/{Path(video_id).stem}"


def main() -> int:
    silver = {r["tube_id"]: r for r in read_jsonl(SILVER_DIR / "silver_train.jsonl")}
    rows: dict[str, list[dict[str, Any]]] = {"extra_train": [], "holdout": []}
    feats: dict[str, list[dict[str, np.ndarray]]] = {"extra_train": [], "holdout": []}
    dropped: dict[str, Counter] = {"extra_train": Counter(), "holdout": Counter()}
    for ds, path in SOURCES.items():
        src = read_jsonl(path)
        with np.load(path.with_suffix(".npz")) as z:
            bank = {k: z[k] for k in FEATS}
        for i, r in enumerate(src):
            row = {**r, "dataset": ds}
            if r["tube_id"] in silver:
                part = "extra_train"
            elif holdout_is_clean(row, min_step_cosine(bank["ctx_cls"][i], r["run_steps"])):
                part = "holdout"
            else:
                continue
            if not keeps_person(bank["tight_cls"][i], r["run_steps"]):
                dropped[part]["left_person"] += 1
                continue
            if part == "extra_train":
                ok, reasons, _ = check_v2_consensus(silver[r["tube_id"]], row, pose_seq=bank["pose_raw"][i].astype(np.float32))
                if not ok:
                    dropped[part].update(x.split(":")[0] for x in reasons)
                    continue
                row.update(caption=silver[r["tube_id"]]["caption"], clarity=silver[r["tube_id"]]["clarity"])
            rows[part].append({**row, "family": FAMILY_OF[r["action"]]})
            feats[part].append({k: bank[k][i] for k in FEATS})

    train_v = {video_key(r["dataset"], r["video_id"]) for r in rows["extra_train"]}
    hold_v = {video_key(r["dataset"], r["video_id"]) for r in rows["holdout"]}
    v5_v = {video_key("charades", r["video_id"]) for r in read_jsonl(V3_CHARADES)}
    groups = [{(r["dataset"], r["session_key"]) for r in rows[p]} for p in ("extra_train", "holdout")]
    if train_v & hold_v or groups[0] & groups[1] or (train_v | hold_v) & v5_v:
        raise RuntimeError("leak: a video or recording group is shared between extra train, holdout or the v5 Charades tubes")

    with np.load(V5_DIR / "n4_v5_packed_cache.npz") as d:
        norm = {k: d[f"ns_{k}"].astype(np.float32) for k in ("tight_mean", "tight_std", "ctx_mean", "ctx_std", "pose_mean", "pose_std")}
    OUT.mkdir(parents=True, exist_ok=True)
    for part, rs in rows.items():
        arrays = normalise({k: np.stack([f[k] for f in feats[part]]) for k in FEATS}, norm)
        arrays["co"] = np.stack([encode_coco_nearby_multihot(r.get("coco_nearby", [])) for r in rs])
        if part == "extra_train":
            arrays["cl"] = np.array([CLARITY_TO_IDX.get(r["clarity"], 1) for r in rs], dtype=np.int64)
        np.savez(OUT / f"{part}.npz", **arrays)
        (OUT / f"{part}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8", newline="\n")
    summary = {p: {"tubes": len(rs), "dropped": dict(dropped[p]), "by_family": dict(Counter(r["family"] for r in rs).most_common()),
                   "by_dataset": dict(Counter(r["dataset"] for r in rs))} for p, rs in rows.items()}
    (OUT / "DATA_SUMMARY.json").write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
