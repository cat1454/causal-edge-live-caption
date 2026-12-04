"""Step 4 (Cách 3, 0 CU local): Benchmark SAHI 2x2 Tiled D-FINE-M + Dual-Crop (`tight 13% + context 2.5x`) ablation.

1. SAHI 2x2 Tiled vs Standard 640x640 D-FINE-M on real 1080p MEVA & wide-angle Cafe CCTV frames:
   Measures small-person (<64px), medium (64-128px), and large (>=128px) detection counts + real RTX 4060 ms/frame.
2. Dual-Crop (`tight 13% + context 2.5x`) + COCO nearby ablation on the real 1,411 N4 multi-domain person tubes
   (`D:/datasets/pt_n4_person_tubes/tubes_features.npz`, 6 domains, train -> unseen holdout) verifying how much
   adding `context 2.5x` + nearby COCO objects boosts person-scene/action discrimination over `tight 13%` alone!

  python -m scripts.benchmark_pt_cach3_sahi_dualcrop
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn

from online_lvc_pt.c1_person_model import encode_coco_nearby_multihot
from online_lvc_pt.infra.detector_dfine import FrozenDFinePersonDetector

ROOT = Path(__file__).resolve().parents[1]


def _size_bucket(box: np.ndarray) -> str:
    side = max(float(box[2] - box[0]), float(box[3] - box[1]))
    if side < 64.0:
        return "small"
    if side < 128.0:
        return "medium"
    return "large"


def benchmark_sahi_local(device: str = "cuda") -> dict[str, Any]:
    """Compare Standard 640x640 vs SAHI 2x2 tiled D-FINE-M on 1080p MEVA + wide Cafe CCTV frames."""
    det = FrozenDFinePersonDetector.from_pretrained(device=device, dtype=torch.float16 if device == "cuda" else torch.float32)
    vids = (
        sorted((ROOT / "data/meva_open/videos").glob("*.mp4"))[:10]
        + sorted((ROOT / "data/media").glob("cafe_camera_*.mp4"))[:3]
    )
    frames: list[np.ndarray] = []
    for vp in vids:
        cap = cv2.VideoCapture(str(vp))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        for frac in (0.2, 0.5, 0.8):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()

    # Warmup
    if frames:
        _ = det.detect_persons(frames[0][None], score_threshold=0.25, batch_size=1)
        _ = det.detect_persons_sahi_2x2(frames[0], score_threshold=0.25)
    if device == "cuda":
        torch.cuda.synchronize()

    std_counts = {"small": 0, "medium": 0, "large": 0, "total": 0}
    sahi_counts = {"small": 0, "medium": 0, "large": 0, "total": 0}

    t0 = time.perf_counter()
    for fr in frames:
        boxes_std, _ = det.detect_persons(fr[None], score_threshold=0.25, batch_size=1)[0]
        for bx in boxes_std:
            std_counts[_size_bucket(bx)] += 1
            std_counts["total"] += 1
    if device == "cuda":
        torch.cuda.synchronize()
    std_ms = 1000.0 * (time.perf_counter() - t0) / max(1, len(frames))

    t1 = time.perf_counter()
    for fr in frames:
        out = det.detect_persons_sahi_2x2(fr, score_threshold=0.25)
        for bx in out["boxes"]:
            sahi_counts[_size_bucket(bx)] += 1
            sahi_counts["total"] += 1
    if device == "cuda":
        torch.cuda.synchronize()
    sahi_ms = 1000.0 * (time.perf_counter() - t1) / max(1, len(frames))

    return {
        "n_frames": len(frames),
        "n_videos": len(vids),
        "standard_640": {**std_counts, "ms_per_frame": round(std_ms, 1)},
        "sahi_2x2_tiled": {**sahi_counts, "ms_per_frame": round(sahi_ms, 1)},
        "small_person_gain_pct": round(100.0 * (sahi_counts["small"] - std_counts["small"]) / max(1, std_counts["small"]), 1),
        "total_person_gain_pct": round(100.0 * (sahi_counts["total"] - std_counts["total"]) / max(1, std_counts["total"]), 1),
    }


def benchmark_dual_crop_ablation(device: str = "cuda") -> dict[str, Any]:
    """Quantify `tight 13%` alone vs `tight 13% + context 2.5x + COCO` on real N4 multi-domain action/object clusters."""
    rows = [
        json.loads(ln)
        for ln in (ROOT / "output/pt_n4/silver_filtered.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    tr = [r for r in rows if r["split"] == "train" and r["consensus_pass"]]
    va = [r for r in rows if r["split"] == "val_holdout" and r["consensus_pass"]]

    # Derive coarse physical interaction target from teacher caption verbs/objects (unbiased across tight vs ctx!)
    def _coarse_action(r: dict[str, Any]) -> int:
        c = r["caption"].lower()
        if any(k in c for k in ("phone", "laptop", "computer", "typing", "tablet")):
            return 0  # device_use
        if any(k in c for k in ("pour", "stir", "cut", "chop", "cook", "pan", "pot", "kettle", "oven", "sink", "bowl", "cup", "bottle", "coffee", "tea", "mug")):
            return 1  # food_drink_kitchen
        if any(k in c for k in ("car", "vehicle", "truck", "door", "trunk", "scooter", "bicycle", "motorcycle")):
            return 2  # vehicle_or_door
        if any(k in c for k in ("walk", "stand", "lean", "bend")):
            return 3  # walk_stand_bend
        if any(k in c for k in ("sit", "seated")):
            return 4  # seated
        return 5  # other_interaction

    y_tr = np.array([_coarse_action(r) for r in tr], dtype=np.int64)
    y_va = np.array([_coarse_action(r) for r in va], dtype=np.int64)

    with np.load("D:/datasets/pt_n4_person_tubes/tubes_features.npz", allow_pickle=False) as d:
        t_all = d["tight_cls"].astype(np.float32).mean(axis=1)
        c_all = d["ctx_cls"].astype(np.float32).mean(axis=1)
    tr_i = np.array([r["index"] for r in tr], dtype=np.int64)
    va_i = np.array([r["index"] for r in va], dtype=np.int64)
    co_tr = np.stack([encode_coco_nearby_multihot(r.get("coco_nearby", [])) for r in tr], axis=0)
    co_va = np.stack([encode_coco_nearby_multihot(r.get("coco_nearby", [])) for r in va], axis=0)

    def _fit_probe(xtr: np.ndarray, xva: np.ndarray) -> dict[str, float]:
        mu = xtr.mean(axis=0, keepdims=True)
        sd = np.where(xtr.std(axis=0, keepdims=True) < 1e-6, 1.0, xtr.std(axis=0, keepdims=True))
        xt = torch.from_numpy((xtr - mu) / sd).to(device)
        xv = torch.from_numpy((xva - mu) / sd).to(device)
        yt = torch.from_numpy(y_tr).to(device)
        torch.manual_seed(20261202)
        lin = nn.Linear(xt.shape[1], 6).to(device)
        opt = torch.optim.AdamW(lin.parameters(), lr=3e-3, weight_decay=0.1)
        ce = nn.CrossEntropyLoss()
        for _ in range(120):
            opt.zero_grad(set_to_none=True)
            loss = ce(lin(xt), yt)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = lin(xv).argmax(dim=-1).cpu().numpy()
        acc = 100.0 * float((pred == y_va).mean())
        f1s = []
        for k in range(6):
            tp = float(((y_va == k) & (pred == k)).sum())
            fp = float(((y_va != k) & (pred == k)).sum())
            fn = float(((y_va == k) & (pred != k)).sum())
            if tp + fn > 0:
                f1s.append(2 * tp / max(1.0, 2 * tp + fp + fn))
        return {"top1_acc": round(acc, 2), "macro_f1": round(100.0 * float(np.mean(f1s)), 2)}

    r_tight = _fit_probe(t_all[tr_i], t_all[va_i])
    r_dual = _fit_probe(
        np.concatenate([t_all[tr_i], c_all[tr_i]], axis=1),
        np.concatenate([t_all[va_i], c_all[va_i]], axis=1),
    )
    r_dual_coco = _fit_probe(
        np.concatenate([t_all[tr_i], c_all[tr_i], co_tr], axis=1),
        np.concatenate([t_all[va_i], c_all[va_i], co_va], axis=1),
    )
    return {
        "n_train": len(tr),
        "n_val_holdout": len(va),
        "tight_only_13pct": r_tight,
        "dual_tight_plus_ctx25x": r_dual,
        "dual_plus_coco_nearby": r_dual_coco,
    }


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res = {
        "sahi_detector_benchmark": benchmark_sahi_local(device=device),
        "dual_crop_context_ablation": benchmark_dual_crop_ablation(device=device),
    }
    out = ROOT / "output/pt_r1_diag/CACH3_SAHI_DUALCROP_BENCHMARK.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
