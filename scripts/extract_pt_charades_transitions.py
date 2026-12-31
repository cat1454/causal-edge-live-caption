"""Cut person tubes for the Charades sit-down / stand-up list (local RTX 4060, 0 CU). No captions, no training.

  python -m scripts.extract_pt_charades_transitions --unpack              # copy the needed mp4s out of the zip
  python -m scripts.extract_pt_charades_transitions --extract --visual-check-only
  python -m scripts.extract_pt_charades_transitions --calibrate           # pose threshold from the 37 viewed
  python -m scripts.extract_pt_charades_transitions --extract --pose-threshold X

Each window (7 s) is sampled at 8 steps (1 Hz) like the v3 Charades extractor, and the tube inputs match v5
tubes: tight/ctx CLIP-L/14 CLS, ViTPose+ Small raw keypoints, box trajectory, coco_nearby, 2x2 strip.
Selection rules (main person, entering/leaving, crowding, pose check) live in
`online_lvc_pt.charades_transitions`. Holdout windows are extracted but flagged `split=holdout`: never train.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from online_lvc_pt.charades_transitions import (
    CROWD_MIN_STEPS,
    causal_run,
    crowded_steps,
    link_main_track,
    posture_delta,
    thigh_ratio,
    verify_transition,
)

ROOT = Path(__file__).resolve().parents[1]
CANDS = ROOT / "output/pt_charades_transitions/charades_transition_candidates.jsonl"
VISUAL_CHECK = ROOT / "output/pt_charades_transitions/visual_check_40.json"
ZIP_PATH = ROOT / "data/charades_sta/Charades_v1_480.zip"
VIDEO_DIR = Path("D:/datasets/charades_transitions/video")
OUT_DIR = ROOT / "output/pt_charades_transitions/tubes"
STEPS = 8
CTX_PAD = 1.5
THRESHOLD_GRID = tuple(round(0.05 * k, 2) for k in range(1, 11))


def load_cands() -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in CANDS.read_text(encoding="utf-8").splitlines() if ln.strip()]


def visual_check_ids(cands: list[dict[str, Any]]) -> dict[str, str]:
    """cand_id -> verdict for the viewed windows that are still listed."""
    by_key = {(c["video_id"], round(c["start_sec"], 2)): c["cand_id"] for c in cands}
    out = {}
    for v in json.loads(VISUAL_CHECK.read_text(encoding="utf-8")):
        key = (v["video_id"], round(v["start_sec"], 2))
        if v["still_listed"] and key in by_key:
            out[by_key[key]] = v["verdict"]
    return out


def run_unpack() -> None:
    need = {c["video_id"] for c in load_cands()}
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    done = 0
    with zipfile.ZipFile(ZIP_PATH) as z:
        for name in z.namelist():
            vid = Path(name).stem
            if not name.endswith(".mp4") or vid not in need:
                continue
            dst = VIDEO_DIR / f"{vid}.mp4"
            if not dst.is_file():
                dst.write_bytes(z.read(name))
            done += 1
    missing = need - {p.stem for p in VIDEO_DIR.glob("*.mp4")}
    print(json.dumps({"needed": len(need), "unpacked": done, "missing": sorted(missing)[:10]}))
    if missing:
        raise FileNotFoundError(f"{len(missing)} videos not in zip")


def read_steps(path: Path, start_sec: float, end_sec: float) -> list[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    s_f = max(0, min(total - 1, round(start_sec * fps)))
    e_f = max(s_f + 1, min(total - 1, round(end_sec * fps)))
    frames = []
    for fid in np.linspace(s_f, e_f, STEPS).round().astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fid))
        ok, bgr = cap.read()
        if ok and bgr is not None:
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


class Models:
    """Frozen D-FINE, CLIP-L/14 and ViTPose+ Small with the v3 Charades GPU crop preprocessing."""

    def __init__(self, device: str) -> None:
        import torch

        from online_lvc_pt.infra.clip_encoder import (
            CLIP_MEAN,
            CLIP_STD,
            FrozenClipImageEncoder,
        )
        from online_lvc_pt.infra.detector_dfine import FrozenDFinePersonDetector
        from online_lvc_pt.infra.pose_vitpose import (
            IMAGENET_MEAN,
            IMAGENET_STD,
            FrozenViTPoseEstimator,
        )

        self.torch, self.device = torch, device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.det = FrozenDFinePersonDetector.from_pretrained(device=device, dtype=self.dtype, verify=True)
        self.clip = FrozenClipImageEncoder.from_pretrained(device=device, dtype=self.dtype, verify=True)
        self.pose = FrozenViTPoseEstimator.from_pretrained(device=device, dtype=self.dtype, verify=True)
        self.provenance = [str(getattr(m, "provenance", type(m).__name__)) for m in (self.det, self.clip, self.pose)]

        def stat(v: tuple[float, ...]) -> Any:
            return torch.tensor(v, device=device, dtype=torch.float32).view(1, 3, 1, 1)

        self.clip_mean, self.clip_std = stat(CLIP_MEAN), stat(CLIP_STD)
        self.pose_mean, self.pose_std = stat(IMAGENET_MEAN), stat(IMAGENET_STD)

    def _clip_crop(self, frame: Any, box: tuple[int, int, int, int]) -> Any:
        import torch.nn.functional as F

        from online_lvc_pt.infra.clip_encoder import INPUT_SIZE

        x1, y1, x2, y2 = box
        crop = frame[:, :, y1:y2, x1:x2]
        h, w = crop.shape[-2:]
        scale = INPUT_SIZE / min(h, w)
        nh, nw = max(INPUT_SIZE, round(h * scale)), max(INPUT_SIZE, round(w * scale))
        img = F.interpolate(crop, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
        top, left = (nh - INPUT_SIZE) // 2, (nw - INPUT_SIZE) // 2
        return (img[:, :, top : top + INPUT_SIZE, left : left + INPUT_SIZE] - self.clip_mean) / self.clip_std

    def encode(self, frames: list[np.ndarray], boxes: list[list[float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from online_lvc_pt.infra.pose_vitpose import preprocess_pose_crop_gpu
        from online_lvc_pt.meva_crops import DEFAULT_PAD_RATIO, square_padded_box

        torch = self.torch
        h, w = frames[0].shape[:2]
        gpu = torch.from_numpy(np.stack(frames)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        tight, ctx, pose = [], [], []
        for t, b in enumerate(boxes):
            f = gpu[t : t + 1]
            tight.append(self._clip_crop(f, square_padded_box(b, w, h, DEFAULT_PAD_RATIO)))
            ctx.append(self._clip_crop(f, square_padded_box(b, w, h, CTX_PAD)))
            pose.append(preprocess_pose_crop_gpu(f, b, self.pose_mean, self.pose_std))
        with torch.no_grad():
            cls = self.clip.encode(torch.cat(tight + ctx).to(self.dtype))["cls"].float().cpu().numpy()
            kp = self.pose.encode_crops(torch.cat(pose).to(self.dtype)).float().cpu().numpy()
        n = len(boxes)
        return cls[:n].astype(np.float16), cls[n:].astype(np.float16), kp.astype(np.float16)


def person_dets(det_out: dict[str, Any]) -> list[tuple[list[float], float]]:
    return [([float(v) for v in b], float(s)) for b, s in zip(det_out["person_boxes"], det_out["person_scores"], strict=True)]


def tube_from_frames(
    frames: list[np.ndarray], models: Models, jpg: Path, action: str, threshold: float
) -> tuple[dict[str, Any] | None, str, Any]:
    """Shared tube cut for 8 sampled frames: (tube fields, reject_reason, arrays). Writes the strip to `jpg`."""
    from online_lvc_pt.ava_tube_strips import coco_nearby, render_strip, select_steps_8
    from online_lvc_pt.charades_transitions import ACTION_SIGN
    from online_lvc_pt.infra.tracker_causal import zone_from_box
    from online_lvc_pt.meva_crops import trajectory_features

    if len(frames) != STEPS:
        return None, "decode_short", None
    dets = models.det.detect_persons_and_objects(np.stack(frames), person_threshold=0.25, object_threshold=0.30, batch_size=8)
    steps = [person_dets(d) for d in dets]
    track = link_main_track(steps)
    run = causal_run(track)
    if run is None:
        return None, "no_main_person" if all(b is None for b in track) else "short_or_gappy_run", None
    n_crowd = crowded_steps(track, steps)
    if n_crowd >= CROWD_MIN_STEPS:
        return None, "crowded", None
    first, last, run_boxes = run
    run_idx = list(range(first, last + 1))
    pick = select_steps_8(list(range(len(run_idx))))
    boxes8 = [run_boxes[k] for k in pick]
    frames8 = [frames[run_idx[k]] for k in pick]
    tight, ctx, pose = models.encode(frames8, boxes8)
    ratios = [thigh_ratio(pose[k]) for k in sorted(set(pick), key=pick.index)]
    delta = posture_delta(ratios)
    h, w = frames[0].shape[:2]
    traj = trajectory_features(boxes8, w, h).astype(np.float32)
    jpg.write_bytes(render_strip(frames8, boxes8))
    row = {
        "frame_hw": [h, w],
        "clothing": "unknown",
        "zone": Counter(zone_from_box(b, w, h) for b in boxes8).most_common(1)[0][0],
        "coco_nearby": coco_nearby([dets[run_idx[k]] for k in pick], boxes8),
        "displacement": round(float(np.hypot(*(traj[-1, :2] - traj[0, :2]))), 4),
        "mean_speed": round(float(np.sqrt(traj[:, 4] ** 2 + traj[:, 5] ** 2).mean()), 4),
        "run_steps": [first, last],
        "steps_real": len(run_idx),
        "crowded_steps": n_crowd,
        "thigh_ratios": [None if math.isnan(r) else round(r, 3) for r in ratios],
        "pose_delta": None if math.isnan(delta) else round(delta, 4),
        "pose_verified": verify_transition(action, delta, threshold) if action in ACTION_SIGN else None,
        "jpg_path": jpg.as_posix(),
    }
    return row, "", (tight, ctx, pose, traj)


def process_one(c: dict[str, Any], models: Models, strips_dir: Path, threshold: float) -> tuple[dict[str, Any] | None, str, Any]:
    """Return (row, reject_reason, arrays) for one Charades candidate window."""
    frames = read_steps(VIDEO_DIR / f"{c['video_id']}.mp4", c["start_sec"], c["end_sec"])
    jpg = strips_dir / f"{c['cand_id']}.jpg"
    tube, reason, arrays = tube_from_frames(frames, models, jpg, c["action"], threshold)
    if tube is None:
        return None, reason, None
    tube["jpg_path"] = str(jpg.relative_to(ROOT)).replace("\\", "/")
    row = {
        "tube_id": c["cand_id"],
        "domain": "charades_transition",
        "split": c["split"],
        "action": c["action"],
        "session_key": c["video_id"],
        "video_id": f"{c['video_id']}.mp4",
        "track_id": 1,
        "start_sec": c["start_sec"],
        "end_sec": c["end_sec"],
        "label_span": c["label_span"],
        "actor": c["actor"],
        "scene": c["scene"],
        "other_actions": c["other_actions"],
        **tube,
    }
    return row, "", arrays


def run_extract(device: str, threshold: float, visual_only: bool, limit: int) -> None:
    cands = load_cands()
    if visual_only:
        keep = visual_check_ids(cands)
        cands = [c for c in cands if c["cand_id"] in keep]
    if limit:
        cands = cands[:limit]
    out_dir = OUT_DIR / ("visual_check" if visual_only else "all")
    strips_dir = out_dir / "strips"
    strips_dir.mkdir(parents=True, exist_ok=True)
    models = Models(device)
    t0 = time.monotonic()
    rows, rejects, bank = [], [], {k: [] for k in ("tight_cls", "ctx_cls", "pose_raw", "traj")}
    for i, c in enumerate(cands):
        row, reason, arrays = process_one(c, models, strips_dir, threshold)
        if row is None:
            rejects.append({"cand_id": c["cand_id"], "split": c["split"], "action": c["action"], "reason": reason})
        else:
            rows.append(row)
            for k, v in zip(bank, arrays, strict=True):
                bank[k].append(v)
        if (i + 1) % 100 == 0:
            print(f"[charades-tr] {i + 1}/{len(cands)} kept={len(rows)} {time.monotonic() - t0:.0f}s", flush=True)
    np.savez_compressed(out_dir / "charades_transition_tubes.npz", **{k: np.stack(v) for k, v in bank.items()})
    (out_dir / "charades_transition_tubes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (out_dir / "rejects.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rejects), encoding="utf-8")
    summary = {
        "candidates": len(cands),
        "kept": len(rows),
        "kept_by_split_action": dict(Counter(f"{r['split']}/{r['action']}" for r in rows)),
        "rejects": dict(Counter(r["reason"] for r in rejects)),
        "pose_threshold": threshold,
        "pose_verified": dict(Counter(str(r["pose_verified"]) for r in rows)),
        "pose_verified_by_split_action": dict(Counter(f"{r['split']}/{r['action']}/{r['pose_verified']}" for r in rows)),
        "entered_late": sum(1 for r in rows if r["run_steps"][0] > 0),
        "left_early": sum(1 for r in rows if r["run_steps"][1] < STEPS - 1),
        "models": models.provenance,
        "minutes": round((time.monotonic() - t0) / 60, 2),
        "use": "train split only for training; holdout never trained on; captions not yet made",
    }
    (out_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "models"}, indent=1))


def pick_threshold(deltas: list[tuple[str, str, float]]) -> tuple[float, list[dict[str, Any]]]:
    """Grid threshold maximising (#shown passing - #wrong passing); ties -> smaller threshold. Partial ignored."""
    table = []
    for thr in THRESHOLD_GRID:
        ok = [(v, verify_transition(a, d, thr)) for v, a, d in deltas]
        shown = sum(1 for v, p in ok if v == "shown" and p)
        wrong = sum(1 for v, p in ok if v == "wrong_or_unclear" and p)
        table.append({"threshold": thr, "shown_pass": shown, "wrong_pass": wrong, "score": shown - wrong})
    best = max(table, key=lambda r: (r["score"], -r["threshold"]))
    return best["threshold"], table


def run_calibrate() -> None:
    cands = load_cands()
    verdicts = visual_check_ids(cands)
    rows_path = OUT_DIR / "visual_check/charades_transition_tubes.jsonl"
    rows = [json.loads(ln) for ln in rows_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    deltas = [(verdicts[r["tube_id"]], r["action"], r["pose_delta"]) for r in rows if r["pose_delta"] is not None]
    thr, table = pick_threshold(deltas)
    report = {
        "viewed": len(verdicts),
        "tubes_kept": len(rows),
        "pose_measured": len(deltas),
        "by_verdict": dict(Counter(v for v, _, _ in deltas)),
        "per_window": [{"tube_id": r["tube_id"], "verdict": verdicts[r["tube_id"]], "action": r["action"], "delta": r["pose_delta"]} for r in rows],
        "grid": table,
        "chosen_threshold": thr,
        "rule": "max(shown_pass - wrong_pass), ties -> smaller; partial ignored; fixed before the full run",
    }
    (OUT_DIR / "POSE_THRESHOLD_CALIBRATION.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("viewed", "tubes_kept", "pose_measured", "by_verdict", "grid", "chosen_threshold")}, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--unpack", action="store_true")
    mode.add_argument("--extract", action="store_true")
    mode.add_argument("--calibrate", action="store_true")
    ap.add_argument("--visual-check-only", action="store_true")
    ap.add_argument("--pose-threshold", type=float, default=0.3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.unpack:
        run_unpack()
    elif args.calibrate:
        run_calibrate()
    else:
        run_extract(args.device, args.pose_threshold, args.visual_check_only, args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
