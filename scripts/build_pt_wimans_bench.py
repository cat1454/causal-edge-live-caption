"""Build the WiMANS multi-person benchmark (local, 0 CU). Auxiliary evaluation only: never train on it.

  python -m scripts.build_pt_wimans_bench --select          # writes clips.json + labels.txt (no download)
  python -m scripts.build_pt_wimans_bench --build           # needs <root>/video/*.mp4

`--build` samples frames at 0, 1, 2 and 2.9 s, runs D-FINE, calibrates the floor marks a..e of each room from
the single-person pilot clips, assigns the human activity labels to people, and extracts the same tube inputs
as training (tight/ctx CLIP, ViTPose, trajectory, coco_nearby; short tubes repeat the last step up to T=8).
Outputs in <root>: `wimans_bench_tubes.jsonl`, `wimans_bench_tubes.npz`, `WIMANS_BENCH_SUMMARY.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from online_lvc_pt.ava_tube_strips import coco_nearby, select_steps_8
from online_lvc_pt.infra.clip_encoder import FrozenClipImageEncoder, preprocess_frames
from online_lvc_pt.infra.detector_dfine import FrozenDFinePersonDetector
from online_lvc_pt.infra.pose_vitpose import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    FrozenViTPoseEstimator,
    preprocess_pose_crop_gpu,
)
from online_lvc_pt.meva_crops import (
    DEFAULT_PAD_RATIO,
    crop_frame_rgb,
    trajectory_features,
)
from online_lvc_pt.wimans_bench import (
    SCORED_ACTIONS,
    box_key,
    merge_duplicates,
    select_clips,
    track_people,
)

ROOT_DIR = Path("D:/datasets/wimans_bench")
PILOT_DIR = Path("D:/datasets/wimans_pilot")
SAMPLE_SEC = (0.0, 1.0, 2.0, 2.9)
FRAME_WH = (1280, 720)
PERSON_MIN_SCORE = 0.40
CTX_PAD = 1.5
PER_CELL = 25
SEED = 42


def read_frames(path: Path) -> np.ndarray:
    """[4, 720, 1280, 3] RGB frames at `SAMPLE_SEC`."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(bgr)
    cap.release()
    if not frames or fps <= 0:
        raise ValueError(f"cannot decode {path}")
    picked = [frames[min(len(frames) - 1, round(t * fps))] for t in SAMPLE_SEC]
    return np.stack([cv2.cvtColor(cv2.resize(f, FRAME_WH, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for f in picked])


def detect(detector: FrozenDFinePersonDetector, frames: np.ndarray) -> tuple[list[list[list[float]]], list[dict[str, Any]]]:
    dets = detector.detect_persons_and_objects(frames)
    people = []
    for d in dets:
        keep = [i for i, s in enumerate(d["person_scores"]) if float(s) >= PERSON_MIN_SCORE]
        people.append(merge_duplicates([d["person_boxes"][i] for i in keep], [d["person_scores"][i] for i in keep]))
    return people, dets


def calibrate_anchors(detector: FrozenDFinePersonDetector) -> dict[str, dict[str, np.ndarray]]:
    """Image position of each floor mark per room, from the single-person pilot clips (largest box at t=0)."""
    anchors: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    for c in json.loads((PILOT_DIR / "pilot.json").read_text(encoding="utf-8")):
        if c["n"] != 1:
            continue
        people, _ = detect(detector, read_frames(PILOT_DIR / "video" / f"{c['label']}.mp4")[:1])
        largest = max(people[0], key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        anchors[c["env"]][c["people"][0]["loc"]] = box_key(largest)
    return anchors


class TubeEncoder:
    def __init__(self, device: str) -> None:
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.clip = FrozenClipImageEncoder.from_pretrained(device=device, dtype=self.dtype, verify=True)
        self.pose = FrozenViTPoseEstimator.from_pretrained(device=device, dtype=self.dtype, verify=True)
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode(self, frames: np.ndarray, boxes: list[list[float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        crops = [
            preprocess_frames(crop_frame_rgb(f, b, pad)[None], device=self.device)
            for pad in (DEFAULT_PAD_RATIO, CTX_PAD)
            for f, b in zip(frames, boxes, strict=True)
        ]
        cls = self.clip.encode(torch.cat(crops))["cls"].to(torch.float16).cpu().numpy()
        full = [torch.from_numpy(f).to(self.device).permute(2, 0, 1)[None].float() / 255.0 for f in frames]
        pix = torch.cat([preprocess_pose_crop_gpu(f, b, self.mean, self.std) for f, b in zip(full, boxes, strict=True)])
        pose = self.pose.encode_crops(pix.to(self.dtype)).to(torch.float16).cpu().numpy()
        return cls[: len(boxes)], cls[len(boxes) :], pose


def run_select(root: Path) -> None:
    rows = list(csv.DictReader((PILOT_DIR / "annotation.csv").open(encoding="utf-8-sig")))
    pilot = {c["label"] for c in json.loads((PILOT_DIR / "pilot.json").read_text(encoding="utf-8"))}
    clips = select_clips(rows, PER_CELL, pilot, SEED)
    root.mkdir(parents=True, exist_ok=True)
    (root / "clips.json").write_text(json.dumps(clips, indent=1), encoding="utf-8")
    (root / "labels.txt").write_text("".join(c["label"] + "\n" for c in clips), encoding="utf-8", newline="\n")
    acts = Counter(p["act"] for c in clips for p in c["people"])
    print(json.dumps({"clips": len(clips), "people": sum(acts.values()), "actions": dict(acts)}, indent=1))


def run_build(root: Path, device: str) -> None:
    clips = json.loads((root / "clips.json").read_text(encoding="utf-8"))
    missing = [c["label"] for c in clips if not (root / "video" / f"{c['label']}.mp4").is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} videos missing, e.g. {missing[:3]}")
    det_dtype = torch.float16 if device == "cuda" else torch.float32
    detector = FrozenDFinePersonDetector.from_pretrained(device=device, dtype=det_dtype, verify=True)
    anchors, encoder = calibrate_anchors(detector), TubeEncoder(device)
    rows: list[dict[str, Any]] = []
    bank: dict[str, list[np.ndarray]] = {k: [] for k in ("tight_cls", "ctx_cls", "pose_raw", "traj")}
    drops: Counter[str] = Counter()
    for c in clips:
        frames = read_frames(root / "video" / f"{c['label']}.mp4")
        boxes, dets = detect(detector, frames)
        tracks = track_people(c["people"], anchors[c["env"]], boxes)
        if tracks is None:
            drops["clip_people_count_or_position_mismatch"] += 1
            continue
        for p, tr in zip(c["people"], tracks, strict=True):
            if p["act"] not in SCORED_ACTIONS:
                drops["person_action_not_scored"] += 1
                continue
            if tr is None:
                drops[f"person_lost_{p['act']}"] += 1
                continue
            idx = select_steps_8(list(range(len(tr))))
            tight, ctx, pose = encoder.encode(frames, tr)
            steps = [tr[i] for i in idx]
            for k, v in zip(bank, (tight[idx], ctx[idx], pose[idx], trajectory_features(steps, *FRAME_WH)), strict=True):
                bank[k].append(v)
            rows.append(
                {
                    "tube_id": f"wimans_{c['label']}_u{p['user']}",
                    "video_id": c["label"],
                    "env": c["env"],
                    "user": p["user"],
                    "loc": p["loc"],
                    "action": p["act"],
                    "n_people": len(c["people"]),
                    "coco_nearby": coco_nearby([dets[i] for i in idx], steps),
                    "boxes_px": [[round(v, 1) for v in b] for b in tr],
                }
            )
    np.savez_compressed(root / "wimans_bench_tubes.npz", **{k: np.stack(v) for k, v in bank.items()})
    (root / "wimans_bench_tubes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summary = {
        "clips_selected": len(clips),
        "clips_used": len({r["video_id"] for r in rows}),
        "tubes": len(rows),
        "by_action": dict(Counter(r["action"] for r in rows)),
        "by_env": dict(Counter(r["env"] for r in rows)),
        "dropped": dict(drops),
        "sample_sec": SAMPLE_SEC,
        "license": "CC BY-NC-SA 4.0 (WiMANS, Huang et al. 2024)",
        "use": "auxiliary evaluation only; not for training or checkpoint selection",
    }
    (root / "WIMANS_BENCH_SUMMARY.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT_DIR)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--select", action="store_true")
    mode.add_argument("--build", action="store_true")
    args = ap.parse_args()
    if args.select:
        run_select(args.root)
    else:
        run_build(args.root, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
