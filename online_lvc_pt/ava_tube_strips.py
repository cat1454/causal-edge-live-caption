"""Storyboard strip + `coco_nearby` helpers for AVA person tubes (same rules as the v5 Kaggle extractor).

The v5 extractor (`scripts/extract_pt_ava_v22_kaggle.py`) keeps these as closures; this module holds the
same logic at module level so the v6 strip-only Kaggle pass and its tests can share it. Constants match v5:
T=8 steps, strip tiles at steps (0, 2, 5, 7), context pad 1.5, objects with score >= 0.30 within 1.6 person
heights (or IoU > 0.02), top 6 labels.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from online_lvc_pt.meva_crops import box_iou, square_padded_box

TUBE_STEPS = 8
STRIP_STEPS = (0, 2, 5, 7)
STRIP_TILE = 224
STRIP_JPEG_QUALITY = 82
CTX_PAD = 1.5
MIN_VALID_STEPS = 4
OBJ_MIN_SCORE = 0.30
OBJ_MAX_DIST_HEIGHTS = 1.6
OBJ_MIN_IOU = 0.02
MIN_PERSON_SIDE_PX = 20.0
COCO_TOP_K = 6


def select_steps_8(valid_steps: Sequence[Any]) -> list[Any]:
    """Pad (repeat last) or evenly subsample to exactly 8 steps; empty if fewer than 4 valid steps."""
    if len(valid_steps) < MIN_VALID_STEPS:
        return []
    if len(valid_steps) >= TUBE_STEPS:
        idxs = np.linspace(0, len(valid_steps) - 1, TUBE_STEPS).round().astype(int).tolist()
        return [valid_steps[k] for k in idxs]
    return list(valid_steps) + [valid_steps[-1]] * (TUBE_STEPS - len(valid_steps))


def coco_nearby(dets: Sequence[dict[str, Any] | None], boxes_px: Sequence[Sequence[float]]) -> list[str]:
    """Most frequent COCO object labels near the person over the tube steps (one det dict per step)."""
    cnt: Counter[str] = Counter()
    for d, px in zip(dets, boxes_px, strict=True):
        if d is None:
            continue
        pcx, pcy = 0.5 * (px[0] + px[2]), 0.5 * (px[1] + px[3])
        ph = max(MIN_PERSON_SIDE_PX, px[3] - px[1], px[2] - px[0])
        for ob, ol, osc in zip(d["object_boxes"], d["object_labels"], d["object_scores"], strict=True):
            if float(osc) < OBJ_MIN_SCORE:
                continue
            ocx, ocy = 0.5 * (float(ob[0]) + float(ob[2])), 0.5 * (float(ob[1]) + float(ob[3]))
            is_near = float(np.hypot(ocx - pcx, ocy - pcy)) / ph <= OBJ_MAX_DIST_HEIGHTS
            if is_near or box_iou(px, ob) > OBJ_MIN_IOU:
                cnt[str(ol)] += 1
    return [k for k, _ in cnt.most_common(COCO_TOP_K)]


def render_strip(frames_rgb: Sequence[np.ndarray], boxes_px: Sequence[Sequence[float]], tile: int = STRIP_TILE) -> bytes:
    """2x2 JPEG storyboard (steps 1,3,6,8) of context crops with a green person box and step number."""
    import cv2

    tiles = []
    for k, pi in enumerate(STRIP_STEPS):
        rgb, box = frames_rgb[pi], boxes_px[pi]
        hh, ww = rgb.shape[:2]
        cx1, cy1, cx2, cy2 = square_padded_box(box, ww, hh, pad_ratio=CTX_PAD)
        crop = rgb[cy1:cy2, cx1:cx2]
        ch, cw = max(1, crop.shape[0]), max(1, crop.shape[1])
        im = cv2.resize(crop, (tile, tile), interpolation=cv2.INTER_AREA)
        sx, sy = tile / float(cw), tile / float(ch)
        tx1 = max(0, min(tile - 1, round((box[0] - cx1) * sx)))
        ty1 = max(0, min(tile - 1, round((box[1] - cy1) * sy)))
        tx2 = max(1, min(tile - 1, round((box[2] - cx1) * sx)))
        ty2 = max(1, min(tile - 1, round((box[3] - cy1) * sy)))
        bgr = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
        cv2.rectangle(bgr, (tx1, ty1), (tx2, ty2), (40, 235, 70), 2)
        cv2.rectangle(bgr, (4, 4), (28, 26), (15, 15, 15), -1)
        cv2.putText(bgr, str(k + 1), (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(bgr)
    top = np.concatenate([tiles[0], tiles[1]], axis=1)
    bottom = np.concatenate([tiles[2], tiles[3]], axis=1)
    ok, buf = cv2.imencode(".jpg", np.concatenate([top, bottom], axis=0), [int(cv2.IMWRITE_JPEG_QUALITY), STRIP_JPEG_QUALITY])
    return buf.tobytes() if ok else b""
