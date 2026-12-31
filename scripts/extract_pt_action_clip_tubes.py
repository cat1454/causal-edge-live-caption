"""Cut person tubes for HMDB51, CCTV-HAR and MSRDailyActivity3D (local RTX 4060, 0 CU). No captions, no training.

  python -m scripts.extract_pt_action_clip_tubes --dataset hmdb51 [--limit N]
  python -m scripts.extract_pt_action_clip_tubes --dataset cctv_har
  python -m scripts.extract_pt_action_clip_tubes --dataset msr_daily3d

Clip lists, labels and holdout rules: `online_lvc_pt.action_clip_sources`. Tube cut (main person, entering /
leaving, crowding, pose check) is shared with the Charades transitions extractor. Outputs in
D:/datasets/<dataset>/tubes/: tubes.npz, tubes.jsonl, rejects.jsonl, strips/, SUMMARY.json (copied to
output/pt_action_clip_tubes/<dataset>_SUMMARY.json). Holdout clips are flagged `split=holdout`: never train.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from online_lvc_pt.action_clip_sources import Clip, list_clips, sample_indices
from scripts.extract_pt_charades_transitions import Models, tube_from_frames

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("D:/datasets")
POSE_THRESHOLD = 0.05  # same value as the Charades transitions run
SUMMARY_DIR = ROOT / "output/pt_action_clip_tubes"
LICENCE = {
    "hmdb51": "CC BY 4.0 (Kuehne et al., ICCV 2011)",
    "cctv_har": "UCF-Crime research-only; YouTube/SPHAR rights unclear; NTU_* and LIVELEAK_* excluded",
    "msr_daily3d": "non-commercial research only (Wang et al., CVPR 2012)",
}


def read_clip(path: Path) -> tuple[list[np.ndarray], float]:
    """8 RGB frames sampled by `sample_indices` and the step length in seconds."""
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(bgr)
    cap.release()
    idx, step_sec = sample_indices(len(frames), fps)
    return [cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB) for i in idx], step_sec


def clip_row(c: Clip, tube: dict[str, Any], step_sec: float) -> dict[str, Any]:
    return {
        "tube_id": c.clip_id,
        "domain": c.dataset,
        "split": c.split,
        "action": c.action,
        "source_class": c.source_class,
        "session_key": c.group,
        "video_id": c.path.relative_to(DATA_ROOT / c.dataset).as_posix(),
        "track_id": 1,
        "step_sec": step_sec,
        "meta": c.meta,
        **tube,
    }


def run(dataset: str, device: str, limit: int) -> None:
    root = DATA_ROOT / dataset
    out_dir = root / "tubes"
    strips = out_dir / "strips"
    strips.mkdir(parents=True, exist_ok=True)
    clips = list_clips(dataset, root)
    if limit:
        clips = clips[:limit]
    models = Models(device)
    t0 = time.monotonic()
    rows, rejects, bank = [], [], {k: [] for k in ("tight_cls", "ctx_cls", "pose_raw", "traj")}
    for i, c in enumerate(clips):
        try:
            frames, step_sec = read_clip(c.path)
        except (cv2.error, IndexError, ValueError) as exc:  # corrupt video: record and continue
            rejects.append({"tube_id": c.clip_id, "split": c.split, "action": c.action, "reason": f"decode_error:{type(exc).__name__}"})
            continue
        tube, reason, arrays = tube_from_frames(frames, models, strips / f"{c.clip_id}.jpg", c.action, POSE_THRESHOLD)
        if tube is None:
            rejects.append({"tube_id": c.clip_id, "split": c.split, "action": c.action, "reason": reason})
            continue
        rows.append(clip_row(c, tube, step_sec))
        for k, v in zip(bank, arrays, strict=True):
            bank[k].append(v)
        if (i + 1) % 250 == 0:
            print(f"[{dataset}] {i + 1}/{len(clips)} kept={len(rows)} {time.monotonic() - t0:.0f}s", flush=True)
    np.savez_compressed(out_dir / "tubes.npz", **{k: np.stack(v) for k, v in bank.items()})
    (out_dir / "tubes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (out_dir / "rejects.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rejects), encoding="utf-8")
    steps = sorted(r["step_sec"] for r in rows)
    summary = {
        "dataset": dataset,
        "licence": LICENCE[dataset],
        "clips": len(clips),
        "kept": len(rows),
        "kept_by_split": dict(Counter(r["split"] for r in rows)),
        "kept_by_action": dict(sorted(Counter(r["action"] for r in rows).items())),
        "rejects": dict(Counter(r["reason"] for r in rejects)),
        "rejects_by_action": dict(sorted(Counter(f"{r['action']}/{r['reason']}" for r in rejects).items())),
        "pose_threshold": POSE_THRESHOLD,
        "pose_verified_transitions": dict(Counter(f"{r['split']}/{r['action']}/{r['pose_verified']}" for r in rows if r["action"] in ("sit_down", "stand_up"))),
        "step_sec_p10_p50_p90": [steps[int(len(steps) * q)] for q in (0.1, 0.5, 0.9)] if steps else [],
        "groups_train_holdout": [len({r["session_key"] for r in rows if r["split"] == s}) for s in ("train", "holdout")],
        "models": models.provenance,
        "minutes": round((time.monotonic() - t0) / 60, 2),
        "use": "train split only for training; holdout never trained on; captions not yet made; steps shorter than 1 Hz",
    }
    text = json.dumps(summary, indent=1)
    (out_dir / "SUMMARY.json").write_text(text, encoding="utf-8")
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    (SUMMARY_DIR / f"{dataset}_SUMMARY.json").write_text(text, encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("models", "rejects_by_action")}, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=("hmdb51", "cctv_har", "msr_daily3d"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run(args.dataset, args.device, args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
