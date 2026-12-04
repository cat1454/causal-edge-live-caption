"""Real-Time Multi-Person Detection, Online Hungarian Tracking, and Interaction Grouping (PBL6 - DUT IT).

Addresses crowded / multi-person CCTV surveillance scenes cleanly without losing real-time speed:
  1. `PersonDetector`: Lightweight SSDLite320-MobileNetV3-Large (~3.4M params, COCO `person`),
     run in a single batched pass on sampled keyframes of each 8-frame causal window.
  2. `OnlineHungarianTracker`: Strictly causal multi-object tracker using constant-velocity
     box prediction and optimal bipartite assignment (`scipy.optimize.linear_sum_assignment`).
  3. `cluster_interacting_tracks`: Filters static background bystanders via per-box motion
     energy and merges nearby/overlapping people into Union Interaction Clusters so two-person
     interactions (talking, handing items, fighting) are NEVER split across crops.
  4. Batched GPU Captioning helper: Prepares `(1 + K, T, H, W, 3)` `[Global, Cluster_1..K]`
     clips so ANY PBL6 model (015-019) captions the global scene AND Top-K active groups in
     ONE batched GPU forward pass.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def compute_box_iou(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    x0 = max(float(a[0]), float(b[0]))
    y0 = max(float(a[1]), float(b[1]))
    x1 = min(float(a[2]), float(b[2]))
    y1 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(1e-6, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    area_b = max(1e-6, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return float(inter / max(1e-6, area_a + area_b - inter))


def _box_center(box: list[float] | np.ndarray) -> tuple[float, float, float, float]:
    w = max(1e-4, float(box[2]) - float(box[0]))
    h = max(1e-4, float(box[3]) - float(box[1]))
    cx = 0.5 * (float(box[0]) + float(box[2]))
    cy = 0.5 * (float(box[1]) + float(box[3]))
    return cx, cy, w, h


def expand_box_with_margin(box: list[float], margin: float = 0.16, min_side: float = 0.24) -> list[float]:
    """Expand normalized `[x0, y0, x1, y1]` box with context margin & minimum side length."""
    cx, cy, w, h = _box_center(box)
    nw = max(min_side, w * (1.0 + 2.0 * margin))
    nh = max(min_side, h * (1.0 + 2.0 * margin))
    # Gently square off extreme aspect ratios so 224x224 resize preserves human body geometry
    side = min(1.0, max(nw, nh))
    nw = min(1.0, 0.5 * nw + 0.5 * side)
    nh = min(1.0, 0.5 * nh + 0.5 * side)
    x0 = max(0.0, min(1.0 - nw, cx - 0.5 * nw))
    y0 = max(0.0, min(1.0 - nh, cy - 0.5 * nh))
    return [round(x0, 4), round(y0, 4), round(min(1.0, x0 + nw), 4), round(min(1.0, y0 + nh), 4)]


@dataclass
class TrackState:
    track_id: int
    box: list[float]  # normalized [x0, y0, x1, y1]
    score: float
    vel: tuple[float, float] = (0.0, 0.0)
    hits: int = 1
    misses: int = 0
    history: list[list[float]] = field(default_factory=list)

    def predict_box(self) -> list[float]:
        vx, vy = self.vel
        w = self.box[2] - self.box[0]
        h = self.box[3] - self.box[1]
        x0 = max(0.0, min(1.0 - w, self.box[0] + vx))
        y0 = max(0.0, min(1.0 - h, self.box[1] + vy))
        return [x0, y0, min(1.0, x0 + w), min(1.0, y0 + h)]


class OnlineHungarianTracker:
    """Strictly causal IoU + velocity bipartite multi-person tracker (`< 0.3 ms/frame`)."""

    def __init__(self, iou_thresh: float = 0.15, max_center_dist: float = 0.25, max_age: int = 3):
        self.iou_thresh = iou_thresh
        self.max_center_dist = max_center_dist
        self.max_age = max_age
        self.next_id = 1
        self.tracks: dict[int, TrackState] = {}

    def reset(self) -> None:
        self.next_id = 1
        self.tracks.clear()

    def update(self, detections: list[tuple[list[float], float]]) -> list[TrackState]:
        """Update tracks causally with detections `[(box_norm, score), ...]` at current frame."""
        active_ids = list(self.tracks.keys())
        pred_boxes = [self.tracks[tid].predict_box() for tid in active_ids]

        matched_t: set[int] = set()
        matched_d: set[int] = set()

        if active_ids and detections:
            cost = np.full((len(active_ids), len(detections)), 1e3, dtype=np.float64)
            for ti, pbox in enumerate(pred_boxes):
                pcx, pcy, _, _ = _box_center(pbox)
                for di, (dbox, _sc) in enumerate(detections):
                    iou = compute_box_iou(pbox, dbox)
                    dcx, dcy, _, _ = _box_center(dbox)
                    dist = float(np.hypot(pcx - dcx, pcy - dcy))
                    if iou >= self.iou_thresh or dist <= self.max_center_dist:
                        cost[ti, di] = (1.0 - iou) + 0.65 * dist

            row_idx, col_idx = linear_sum_assignment(cost)
            for ri, ci in zip(row_idx.tolist(), col_idx.tolist()):
                if cost[ri, ci] >= 900.0:
                    continue
                tid = active_ids[ri]
                dbox, dscore = detections[ci]
                tr = self.tracks[tid]
                ocx, ocy, _, _ = _box_center(tr.box)
                ncx, ncy, _, _ = _box_center(dbox)
                # Exponential smoothing on velocity for noisy CCTV detections
                vx = 0.6 * (ncx - ocx) + 0.4 * tr.vel[0]
                vy = 0.6 * (ncy - ocy) + 0.4 * tr.vel[1]
                tr.box = [float(v) for v in dbox]
                tr.score = float(max(tr.score * 0.7 + dscore * 0.3, dscore))
                tr.vel = (float(vx), float(vy))
                tr.hits += 1
                tr.misses = 0
                tr.history.append(list(tr.box))
                matched_t.add(tid)
                matched_d.add(ci)

        # Age unmatched tracks
        for tid in active_ids:
            if tid not in matched_t:
                self.tracks[tid].misses += 1
                if self.tracks[tid].misses > self.max_age:
                    del self.tracks[tid]

        # Spawn new tracks for unmatched detections
        for di, (dbox, dscore) in enumerate(detections):
            if di in matched_d:
                continue
            tid = self.next_id
            self.next_id += 1
            b_clean = [float(v) for v in dbox]
            self.tracks[tid] = TrackState(
                track_id=tid, box=b_clean, score=float(dscore), history=[list(b_clean)]
            )

        return sorted(self.tracks.values(), key=lambda t: t.track_id)


def compute_track_motion_energy(frames_rgb_u8: np.ndarray, box_norm: list[float]) -> float:
    """Measure normalized inter-frame motion energy inside `box_norm` across an 8-frame clip."""
    if frames_rgb_u8.shape[0] < 2:
        return 0.0
    h, w = frames_rgb_u8.shape[1], frames_rgb_u8.shape[2]
    x0 = max(0, min(w - 2, int(round(box_norm[0] * w))))
    y0 = max(0, min(h - 2, int(round(box_norm[1] * h))))
    x1 = max(x0 + 2, min(w, int(round(box_norm[2] * w))))
    y1 = max(y0 + 2, min(h, int(round(box_norm[3] * h))))
    crop = frames_rgb_u8[:, y0:y1, x0:x1, :].astype(np.float32) / 127.5 - 1.0
    diff = np.abs(crop[1:] - crop[:-1]).mean(axis=(0, 3))
    non_black = (crop.mean(axis=(0, 3)) > -0.92).astype(np.float32)
    denom = float(non_black.sum())
    if denom < 4.0:
        return 0.0
    # Use 85th percentile inside box so limb movement isn't diluted by background corners
    active_vals = diff[non_black > 0.5]
    return float(np.percentile(active_vals, 85))


def cluster_interacting_tracks(
    tracks: list[dict[str, Any]],
    iou_merge_thresh: float = 0.05,
    prox_ratio: float = 0.72,
    motion_thresh: float = 0.032,
    max_clusters: int = 3,
) -> list[dict[str, Any]]:
    """Group overlapping or closely interacting tracked people into Union Interaction Clusters."""
    n = len(tracks)
    if n == 0:
        return []

    parent = list(range(n))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(i: int, j: int) -> None:
        ri, rj = _find(i), _find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        bi = tracks[i]["box"]
        cxi, cyi, wi, hi = _box_center(bi)
        for j in range(i + 1, n):
            bj = tracks[j]["box"]
            cxj, cyj, wj, hj = _box_center(bj)
            iou = compute_box_iou(bi, bj)
            y_inter = max(0.0, min(bi[3], bj[3]) - max(bi[1], bj[1]))
            y_ov_ratio = y_inter / max(1e-4, min(hi, hj))
            dx = abs(cxi - cxj)
            dy = abs(cyi - cyj)
            close_interaction = (
                y_ov_ratio >= 0.30
                and dx <= (wi + wj) * prox_ratio
                and dy <= 0.55 * max(hi, hj)
            )
            if iou >= iou_merge_thresh or close_interaction:
                _union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(i)

    clusters: list[dict[str, Any]] = []
    for members in groups.values():
        m_tracks = [tracks[i] for i in members]
        x0 = min(t["box"][0] for t in m_tracks)
        y0 = min(t["box"][1] for t in m_tracks)
        x1 = max(t["box"][2] for t in m_tracks)
        y1 = max(t["box"][3] for t in m_tracks)
        union_raw = [x0, y0, x1, y1]
        crop_box = expand_box_with_margin(union_raw, margin=0.16, min_side=0.28)
        mot = max(float(t["motion_energy"]) for t in m_tracks)
        n_mem = len(m_tracks)
        is_act = mot >= (motion_thresh * (0.75 if n_mem >= 2 else 1.0))
        area = max(1e-4, (x1 - x0) * (y1 - y0))
        priority = (1.0 if is_act else 0.25) * (mot + 0.02) * (1.0 + 0.35 * (n_mem - 1)) * (area ** 0.2)
        clusters.append(
            {
                "member_ids": sorted(int(t["track_id"]) for t in m_tracks),
                "raw_box": [round(float(v), 4) for v in union_raw],
                "crop_box": crop_box,
                "motion_energy": round(mot, 4),
                "is_active": bool(is_act),
                "is_interaction": n_mem >= 2,
                "priority": round(float(priority), 5),
                "score": round(max(float(t["score"]) for t in m_tracks), 3),
            }
        )

    clusters.sort(key=lambda c: c["priority"], reverse=True)
    # Keep Top-K clusters (prefer active; keep top 1 even if low-motion so UI shows detected person)
    selected = [c for c in clusters if c["is_active"]][:max_clusters]
    if not selected and clusters:
        selected = clusters[:1]
    for cid, c in enumerate(selected, start=1):
        c["cluster_id"] = cid
    return selected


def crop_cluster_clip(frames_rgb_u8: np.ndarray, box_norm: list[float], out_size: int = 224) -> np.ndarray:
    """Crop normalized `[x0, y0, x1, y1]` consistently across all T frames and resize to `out_size`."""
    t, h, w, _ = frames_rgb_u8.shape
    x0 = max(0, min(w - 4, int(round(box_norm[0] * w))))
    y0 = max(0, min(h - 4, int(round(box_norm[1] * h))))
    x1 = max(x0 + 4, min(w, int(round(box_norm[2] * w))))
    y1 = max(y0 + 4, min(h, int(round(box_norm[3] * h))))
    out = np.empty((t, out_size, out_size, 3), dtype=np.uint8)
    for fi in range(t):
        crop = frames_rgb_u8[fi, y0:y1, x0:x1]
        out[fi] = cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    return out


class CausalMotionBlobDetector:
    """100% Zero-Pretrain strictly causal foreground motion-blob detector (`< 3 ms`, 0 learned weights).

    Combines a causal Exponential Moving Average (EMA) background model with instant inter-frame
    differences (`|I_t - I_{t-1}|`), ignores static black letterbox bars, and extracts coherent
    moving foreground bounding boxes via morphological filtering and connected components.
    Conforms to the exact `detect_frames(frames_rgb_u8)` interface of `PersonDetector`.
    """

    def __init__(
        self,
        ema_alpha: float = 0.08,
        diff_thresh: float = 18.0,
        min_area_ratio: float = 0.008,
        max_area_ratio: float = 0.72,
        max_detections: int = 12,
        proc_width: int = 224,
    ):
        self.ema_alpha = float(ema_alpha)
        self.diff_thresh = float(diff_thresh)
        self.min_area_ratio = float(min_area_ratio)
        self.max_area_ratio = float(max_area_ratio)
        self.max_detections = int(max_detections)
        self.proc_width = int(proc_width)
        self._bg_gray: np.ndarray | None = None
        self._prev_gray: np.ndarray | None = None

    def reset(self) -> None:
        self._bg_gray = None
        self._prev_gray = None

    def _to_small_gray(self, frame_rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = frame_rgb_u8.shape[:2]
        if w > self.proc_width:
            scale = self.proc_width / float(w)
            nw = self.proc_width
            nh = max(32, int(round(h * scale)))
            small = cv2.resize(frame_rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            small = frame_rgb_u8
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        valid_mask = (small.max(axis=2) > 6).astype(np.uint8)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
        return gray_blur, valid_mask

    def update_frame(self, frame_rgb_u8: np.ndarray) -> list[tuple[list[float], float]]:
        """Causally update EMA background with 1 RGB frame and return `[(box_norm, score), ...]`."""
        gray, valid_mask = self._to_small_gray(frame_rgb_u8)
        h, w = gray.shape

        if self._bg_gray is None or self._bg_gray.shape != gray.shape:
            self._bg_gray = gray.copy()
            self._prev_gray = gray.copy()
            return []

        diff_bg = np.abs(gray - self._bg_gray)
        diff_prev = np.abs(gray - self._prev_gray) if self._prev_gray is not None else diff_bg
        combined = np.maximum(diff_bg, 0.9 * diff_prev) * valid_mask

        # Causal background update (adapt slower on active pixels so stationary moving subjects persist)
        active_px = combined > self.diff_thresh
        alpha_map = np.where(active_px, self.ema_alpha * 0.25, self.ema_alpha).astype(np.float32)
        self._bg_gray = (1.0 - alpha_map) * self._bg_gray + alpha_map * gray
        self._prev_gray = gray

        valid_vals = combined[valid_mask > 0]
        if valid_vals.size < 16:
            return []
        adaptive_thr = max(self.diff_thresh, float(valid_vals.mean() + 2.0 * valid_vals.std()))
        mask = (combined >= adaptive_thr).astype(np.uint8) * 255

        # Remove sensor speckle then bridge limbs/torso of the same moving subject
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 13))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        mask = cv2.dilate(mask, k_open, iterations=1)

        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        total_area = float(max(1, h * w))
        dets: list[tuple[list[float], float]] = []
        for lbl_idx in range(1, n_lbl):
            x, y, bw, bh, area = [int(v) for v in stats[lbl_idx]]
            box_area_ratio = float(bw * bh) / total_area
            if box_area_ratio < self.min_area_ratio or box_area_ratio > self.max_area_ratio:
                continue
            if area < max(18, int(0.0025 * total_area)):
                continue
            roi_energy = float(combined[y : y + bh, x : x + bw].mean())
            score = float(np.clip(0.35 + (roi_energy / 90.0), 0.35, 0.99))
            box_norm = [
                float(np.clip(x / float(w), 0.0, 1.0)),
                float(np.clip(y / float(h), 0.0, 1.0)),
                float(np.clip((x + bw) / float(w), 0.0, 1.0)),
                float(np.clip((y + bh) / float(h), 0.0, 1.0)),
            ]
            dets.append((box_norm, round(score, 3)))

        dets.sort(key=lambda item: item[1], reverse=True)
        return dets[: self.max_detections]

    def detect_frames(self, frames_rgb_u8: np.ndarray) -> list[list[tuple[list[float], float]]]:
        """Run strictly causal frame-by-frame motion-blob detection on `(N, H, W, 3)` uint8 RGB."""
        return [self.update_frame(frames_rgb_u8[i]) for i in range(frames_rgb_u8.shape[0])]


class PersonDetector:
    """Fast GPU MobileNetV3-320 COCO person detector (`~8.7 ms/frame` FP16 with FPN default)."""

    PERSON_CLASS_ID = 1

    def __init__(
        self,
        device: str | None = None,
        score_thresh: float = 0.42,
        pretrained: bool = True,
        backend: str = "frcnn_mbv3_320",
    ):
        from torchvision.models.detection import (
            FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
            SSDLite320_MobileNet_V3_Large_Weights,
            fasterrcnn_mobilenet_v3_large_320_fpn,
            ssdlite320_mobilenet_v3_large,
        )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.score_thresh = score_thresh
        self.backend = backend
        if backend == "ssdlite320":
            weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            self.model = ssdlite320_mobilenet_v3_large(
                weights=weights, score_thresh=score_thresh, detections_per_img=20, topk_candidates=40
            ).to(self.device).eval()
        else:
            weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT if pretrained else None
            self.model = fasterrcnn_mobilenet_v3_large_320_fpn(
                weights=weights, box_score_thresh=score_thresh, box_detections_per_img=20
            ).to(self.device).eval()

    @torch.inference_mode()
    def detect_frames(self, frames_rgb_u8: np.ndarray) -> list[list[tuple[list[float], float]]]:
        """Run batched FP16 person detection on `(N, H, W, 3)` uint8 RGB frames."""
        n, h, w, _ = frames_rgb_u8.shape
        tensors = [
            torch.from_numpy(np.ascontiguousarray(frames_rgb_u8[i]))
            .permute(2, 0, 1)
            .float()
            .div_(255.0)
            .to(self.device, non_blocking=True)
            for i in range(n)
        ]
        use_amp = self.device == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            preds = self.model(tensors)
        all_dets: list[list[tuple[list[float], float]]] = []
        for out in preds:
            boxes = out["boxes"].detach().float().cpu().numpy()
            labels = out["labels"].detach().cpu().numpy()
            scores = out["scores"].detach().float().cpu().numpy()
            frame_dets: list[tuple[list[float], float]] = []
            for box, lbl, sc in zip(boxes, labels, scores):
                if int(lbl) != self.PERSON_CLASS_ID or float(sc) < self.score_thresh:
                    continue
                x0 = float(np.clip(box[0] / max(1, w), 0.0, 1.0))
                y0 = float(np.clip(box[1] / max(1, h), 0.0, 1.0))
                x1 = float(np.clip(box[2] / max(1, w), 0.0, 1.0))
                y1 = float(np.clip(box[3] / max(1, h), 0.0, 1.0))
                if (x1 - x0) * (y1 - y0) < 0.004:
                    continue
                frame_dets.append(([x0, y0, x1, y1], float(sc)))
            all_dets.append(frame_dets)
        return all_dets


class MultiPersonPipeline:
    """End-to-end Detect -> Track -> Interaction Grouping -> Batched Crop preparation."""

    def __init__(
        self,
        device: str | None = None,
        score_thresh: float = 0.42,
        max_clusters: int = 3,
        detector: PersonDetector | CausalMotionBlobDetector | None = None,
        backend: str = "frcnn_mbv3_320",
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.score_thresh = score_thresh
        self.max_clusters = max_clusters
        self.backend = backend
        self._detector = detector
        self.tracker = OnlineHungarianTracker(iou_thresh=0.15, max_center_dist=0.25, max_age=2)

    @property
    def detector(self) -> PersonDetector | CausalMotionBlobDetector:
        if self._detector is None:
            if self.backend == "motion_blob":
                self._detector = CausalMotionBlobDetector()
            else:
                self._detector = PersonDetector(
                    device=self.device,
                    score_thresh=self.score_thresh,
                    pretrained=True,
                    backend=self.backend,
                )
        return self._detector

    def analyze_clip(
        self,
        frames_rgb_u8: np.ndarray,
        reset_tracker: bool = True,
        sample_indices: tuple[int, ...] = (1, 4, 7),
    ) -> dict[str, Any]:
        """Detect & track moving subjects across frames, compute motion energy, and build Top-K clusters."""
        t0 = time.perf_counter()
        if reset_tracker:
            self.tracker.reset()
            if isinstance(self.detector, CausalMotionBlobDetector):
                self.detector.reset()

        t_len = frames_rgb_u8.shape[0]
        idxs = sorted({min(t_len - 1, max(0, i)) for i in sample_indices})
        if isinstance(self.detector, CausalMotionBlobDetector):
            # Feed all T frames causally so EMA background warms up cleanly, sample tracker updates on idxs
            idx_set = set(idxs)
            dets_per_step: list[list[tuple[list[float], float]]] = []
            for fi in range(t_len):
                fd = self.detector.update_frame(frames_rgb_u8[fi])
                if fi in idx_set:
                    dets_per_step.append(fd)
        else:
            sampled = frames_rgb_u8[idxs]
            dets_per_step = self.detector.detect_frames(sampled)

        for step_dets in dets_per_step:
            self.tracker.update(step_dets)

        # Build unified track summary across the segment using union of track trajectory
        track_dicts: list[dict[str, Any]] = []
        for tr in sorted(self.tracker.tracks.values(), key=lambda x: x.track_id):
            hist = tr.history if tr.history else [tr.box]
            # Use latest box for HUD display, trajectory union for motion energy
            ux0 = min(b[0] for b in hist)
            uy0 = min(b[1] for b in hist)
            ux1 = max(b[2] for b in hist)
            uy1 = max(b[3] for b in hist)
            mot = compute_track_motion_energy(frames_rgb_u8, [ux0, uy0, ux1, uy1])
            track_dicts.append(
                {
                    "track_id": int(tr.track_id),
                    "box": [round(float(v), 4) for v in tr.box],
                    "traj_box": [round(float(v), 4) for v in (ux0, uy0, ux1, uy1)],
                    "score": round(float(tr.score), 3),
                    "hits": int(tr.hits),
                    "motion_energy": round(mot, 4),
                }
            )

        clusters = cluster_interacting_tracks(
            track_dicts,
            iou_merge_thresh=0.05,
            prox_ratio=0.72,
            motion_thresh=0.032,
            max_clusters=self.max_clusters,
        )
        # Attach cluster_id back onto member tracks & slice crops for batched GPU inference
        id_to_cluster = {}
        for c in clusters:
            for mid in c["member_ids"]:
                id_to_cluster[mid] = c["cluster_id"]
            c["crop_frames"] = crop_cluster_clip(frames_rgb_u8, c["crop_box"], out_size=224)
        for td in track_dicts:
            td["cluster_id"] = id_to_cluster.get(td["track_id"])

        detect_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "person_count": len(track_dicts),
            "active_cluster_count": len(clusters),
            "tracks": track_dicts,
            "clusters": clusters,
            "detect_ms": round(detect_ms, 2),
        }
