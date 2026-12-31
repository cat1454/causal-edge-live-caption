"""Stage 2 person-crop recutting helpers: row map, crop rendering, WebP tile packing, cosine & gate checks.

Pure array/image helpers — no video reading and no pretrained weight loading here.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from online_lvc_pt.infra.clip_encoder import CLIP_MEAN, CLIP_STD, INPUT_SIZE
from online_lvc_pt.meva_crops import DEFAULT_PAD_RATIO, square_padded_box
from online_lvc_pt.scene_sources import STEPS, read_jsonl

TILE_SIZE = INPUT_SIZE
TIGHT_PAD = DEFAULT_PAD_RATIO
CTX_PAD = 1.5
WEBP_LOSSLESS = 101
PARTS = ("tr", "va")
SOURCES = ("ava", "charades", "meva", "local")
STRICT_SOURCES = ("ava", "meva")
STRICT_MIN_MEDIAN = 0.99
ANY_MIN_MEDIAN = 0.90
DROP_TR_MIN_MEAN_TIGHT = 0.80
EXCLUDED_LOCAL_REL = "data/EXCLUDED_LOCAL.json"
FORBIDDEN_MEDIA_EXTS = (".webp", ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".mp4", ".avi", ".mkv", ".npy", ".npy-images")


def load_tr_va_rows(index_path: Path) -> list[dict[str, Any]]:
    """Load only `tr` and `va` rows from `index.jsonl`; never yields Locked-Test (`te`) rows."""
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for row in read_jsonl(index_path):
        part = str(row.get("part", ""))
        if part not in PARTS:
            continue
        key = (part, int(row["i"]))
        if key in seen:
            raise ValueError(f"Duplicate cache row key in index: {key}")
        seen.add(key)
        out.append(row)
    return out


def crop_filename(part: str, idx: int) -> str:
    """Canonical filename `{part}_{i}.webp` for a train or Fixed-Val tube."""
    if part not in PARTS:
        raise ValueError(f"Unsupported part {part!r}; expected one of {PARTS}")
    return f"{part}_{int(idx)}.webp"


def de_standardise(arr: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Invert z-normalisation back to raw float32 CLIP features."""
    m = mean.astype(np.float32).reshape((1,) * (arr.ndim - 1) + (-1,))
    s = std.astype(np.float32).reshape((1,) * (arr.ndim - 1) + (-1,))
    return arr.astype(np.float32) * s + m


def load_stored_raw_features(cache_path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Read raw tight/ctx CLIP features and trajectories for `tr` and `va` only (never touches `te_*`)."""
    with np.load(cache_path, allow_pickle=False) as z:
        tr_tight = de_standardise(z["tr_t"], z["ns_tight_mean"], z["ns_tight_std"])
        tr_ctx = de_standardise(z["tr_c"], z["ns_ctx_mean"], z["ns_ctx_std"])
        tr_traj = z["tr_tr"].astype(np.float32)
        va_tight = z["va_t_raw"].astype(np.float32)
        va_ctx = z["va_c_raw"].astype(np.float32)
        va_traj = z["va_tr"].astype(np.float32)
    return {
        "tr": {"tight": tr_tight, "ctx": tr_ctx, "traj": tr_traj},
        "va": {"tight": va_tight, "ctx": va_ctx, "traj": va_traj},
    }


def traj_step_to_box(step: Sequence[float] | np.ndarray, img_w: int, img_h: int) -> list[float]:
    """Recover `[x1, y1, x2, y2]` in pixel coordinates from one `[cx, cy, w, h, ...]` trajectory row."""
    cx, cy, bw, bh = float(step[0]), float(step[1]), float(step[2]), float(step[3])
    return [
        (cx - 0.5 * bw) * float(img_w),
        (cy - 0.5 * bh) * float(img_h),
        (cx + 0.5 * bw) * float(img_w),
        (cy + 0.5 * bh) * float(img_h),
    ]


def traj_to_boxes(traj: np.ndarray, img_w: int, img_h: int) -> list[list[float]]:
    """Recover per-step pixel boxes `[T, 4]` from normalized trajectory features."""
    return [traj_step_to_box(traj[t], img_w, img_h) for t in range(len(traj))]


def select_ava_tube_steps(
    ts_list: Sequence[int],
    boxes_norm: Sequence[Sequence[float]],
    steps: int = STEPS,
) -> tuple[list[int], list[list[float]]]:
    """Exact 8-step subsample/pad rule from `extract_pt_ava_v22_kaggle.py`."""
    n = len(ts_list)
    if n == 0 or n != len(boxes_norm):
        raise ValueError(f"Invalid AVA tube step lengths: {n} vs {len(boxes_norm)}")
    if n >= steps:
        idxs = np.linspace(0, n - 1, steps).round().astype(int).tolist()
    else:
        idxs = list(range(n)) + [n - 1] * (steps - n)
    return [int(ts_list[k]) for k in idxs], [[float(v) for v in boxes_norm[k]] for k in idxs]


def charades_frame_indices(start_sec: float, end_sec: float, fps: float, total_frames: int, steps: int = STEPS) -> list[int]:
    """Exact frame indices from `extract_and_label_pt_n4_v3_kaggle.py`."""
    if total_frames <= 0:
        raise ValueError(f"Invalid total_frames={total_frames}")
    s_f = max(0, min(total_frames - 1, round(start_sec * fps)))
    e_f = max(s_f + 1, min(total_frames - 1, round(end_sec * fps)))
    return [int(x) for x in np.linspace(s_f, e_f, steps)]


def local_frame_indices(start_sec: float, end_sec: float, fps: float, sample_fps: float = 2.0, steps: int = STEPS) -> list[int]:
    """Exact tick-aligned frame indices matching `extract_pt_n4_v2_leakfree_tubes.py`."""
    step = max(1, round(fps / sample_fps))
    first = max(0, round(start_sec * fps / step))
    last = max(first, round((end_sec - 1.0 / sample_fps) * fps / step))
    return [int(t) * step for t in np.linspace(first, last, steps).round()]


def render_clip_tile(
    frame_rgb: np.ndarray,
    box: Sequence[float],
    pad_ratio: float = TIGHT_PAD,
    size: int = TILE_SIZE,
) -> np.ndarray:
    """Cut square-padded box, bicubic+antialias short-side resize to `size`, centre-crop -> uint8 RGB `[size, size, 3]`."""
    import torch
    import torch.nn.functional as F

    img_h, img_w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = square_padded_box(box, img_w, img_h, pad_ratio=pad_ratio)
    crop = np.ascontiguousarray(frame_rgb[y1:y2, x1:x2])
    t = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    ch, cw = t.shape[-2:]
    scale = size / max(1, min(ch, cw))
    nh, nw = max(size, round(ch * scale)), max(size, round(cw * scale))
    res = F.interpolate(t, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
    top, left = (nh - size) // 2, (nw - size) // 2
    tile = res[0, :, top : top + size, left : left + size].permute(1, 2, 0).numpy()
    return (tile * 255.0).round().clip(0.0, 255.0).astype(np.uint8)


def render_tube_tiles(
    frames_rgb: Sequence[np.ndarray],
    boxes: Sequence[Sequence[float]],
    size: int = TILE_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Render `(tight_tiles, ctx_tiles)` each `[T, size, size, 3]` uint8 RGB."""
    if len(frames_rgb) != len(boxes) or len(frames_rgb) == 0:
        raise ValueError(f"Mismatched frames ({len(frames_rgb)}) and boxes ({len(boxes)})")
    tight = np.stack([render_clip_tile(f, b, pad_ratio=TIGHT_PAD, size=size) for f, b in zip(frames_rgb, boxes, strict=True)])
    ctx = np.stack([render_clip_tile(f, b, pad_ratio=CTX_PAD, size=size) for f, b in zip(frames_rgb, boxes, strict=True)])
    return tight, ctx


def pack_tiles(tight_tiles: np.ndarray, ctx_tiles: np.ndarray) -> np.ndarray:
    """Pack `[T, S, S, 3]` tight (row 0) and ctx (row 1) into `[2*S, T*S, 3]` uint8 RGB."""
    if tight_tiles.shape != ctx_tiles.shape or tight_tiles.ndim != 4 or tight_tiles.dtype != np.uint8:
        raise ValueError(f"Invalid tile shapes/dtypes: {tight_tiles.shape}/{tight_tiles.dtype} vs {ctx_tiles.shape}/{ctx_tiles.dtype}")
    row0 = np.concatenate(list(tight_tiles), axis=1)
    row1 = np.concatenate(list(ctx_tiles), axis=1)
    return np.ascontiguousarray(np.concatenate([row0, row1], axis=0))


def unpack_tiles(grid_rgb: np.ndarray, steps: int = STEPS, size: int = TILE_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Unpack `[2*size, steps*size, 3]` uint8 RGB into `(tight, ctx)` each `[steps, size, size, 3]`."""
    expected = (2 * size, steps * size, 3)
    if grid_rgb.shape != expected or grid_rgb.dtype != np.uint8:
        raise ValueError(f"Expected grid {expected} uint8, got {grid_rgb.shape} {grid_rgb.dtype}")
    rows = grid_rgb.reshape(2, size, steps, size, 3).transpose(0, 2, 1, 3, 4)
    return np.ascontiguousarray(rows[0]), np.ascontiguousarray(rows[1])


def encode_webp_lossless(grid_rgb: np.ndarray) -> bytes:
    """Encode RGB uint8 grid as lossless WebP (quality 101)."""
    ok, buf = cv2.imencode(".webp", cv2.cvtColor(grid_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_WEBP_QUALITY), WEBP_LOSSLESS])
    if not ok:
        raise RuntimeError("cv2.imencode lossless WebP failed")
    return buf.tobytes()


def decode_webp_rgb(src: bytes | Path) -> np.ndarray:
    """Decode lossless WebP bytes or file path into RGB uint8 array."""
    raw = src.read_bytes() if isinstance(src, Path) else src
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("cv2.imdecode failed on WebP buffer")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_tube_webp(path: Path, tight_tiles: np.ndarray, ctx_tiles: np.ndarray) -> None:
    """Atomically write packed lossless WebP grid to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = encode_webp_lossless(pack_tiles(tight_tiles, ctx_tiles))
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)


def load_tube_webp(path: Path, steps: int = STEPS, size: int = TILE_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Read and unpack `(tight_tiles, ctx_tiles)` from a tube WebP file."""
    return unpack_tiles(decode_webp_rgb(path), steps=steps, size=size)


def tiles_to_clip_tensor(tiles_u8: np.ndarray, device: str | Any = "cpu") -> Any:
    """Convert already-resized `[N, 224, 224, 3]` uint8 RGB tiles into CLIP-normalised `[N, 3, 224, 224]` float32."""
    import torch

    x = torch.from_numpy(np.ascontiguousarray(tiles_u8)).to(device).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(CLIP_MEAN, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=x.device, dtype=torch.float32).view(1, 3, 1, 1)
    return (x - mean) / std


def step_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity along the last axis (`float32`)."""
    fa, fb = a.astype(np.float32), b.astype(np.float32)
    denom = np.maximum(np.linalg.norm(fa, axis=-1) * np.linalg.norm(fb, axis=-1), 1e-12)
    return (fa * fb).sum(axis=-1) / denom


def _bucket_stats(tight_vals: list[np.ndarray], ctx_vals: list[np.ndarray], failed: int) -> dict[str, Any]:
    if not tight_vals:
        return {
            "tubes": 0,
            "failed_tubes": failed,
            "tight_median": None,
            "tight_p5": None,
            "tight_share_below_095": None,
            "ctx_median": None,
            "ctx_p5": None,
            "ctx_share_below_095": None,
        }
    t_all = np.concatenate(tight_vals, axis=0)
    c_all = np.concatenate(ctx_vals, axis=0)
    return {
        "tubes": len(tight_vals),
        "failed_tubes": failed,
        "tight_median": round(float(np.median(t_all)), 5),
        "tight_p5": round(float(np.percentile(t_all, 5)), 5),
        "tight_share_below_095": round(float((t_all < 0.95).mean()), 5),
        "ctx_median": round(float(np.median(c_all)), 5),
        "ctx_p5": round(float(np.percentile(c_all, 5)), 5),
        "ctx_share_below_095": round(float((c_all < 0.95).mean()), 5),
    }


def summarize_cosines(
    rows: Sequence[dict[str, Any]],
    tight_cos: dict[tuple[str, int], np.ndarray],
    ctx_cos: dict[tuple[str, int], np.ndarray],
) -> dict[str, Any]:
    """Aggregate per-step tight/ctx cosine stats by `(source, part)` and pooled by `source`."""
    sp_t: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    sp_c: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    sp_fail: dict[tuple[str, str], int] = defaultdict(int)
    s_t: dict[str, list[np.ndarray]] = defaultdict(list)
    s_c: dict[str, list[np.ndarray]] = defaultdict(list)
    s_fail: dict[str, int] = defaultdict(int)
    dropped_tr: dict[str, int] = defaultdict(int)
    for row in rows:
        src, part, idx = str(row["source"]), str(row["part"]), int(row["i"])
        key = (part, idx)
        if key not in tight_cos or key not in ctx_cos:
            sp_fail[(src, part)] += 1
            s_fail[src] += 1
            continue
        tc, cc = tight_cos[key].astype(np.float32), ctx_cos[key].astype(np.float32)
        sp_t[(src, part)].append(tc)
        sp_c[(src, part)].append(cc)
        s_t[src].append(tc)
        s_c[src].append(cc)
        if part == "tr" and float(tc.mean()) < DROP_TR_MIN_MEAN_TIGHT:
            dropped_tr[src] += 1
    sources = sorted({str(r["source"]) for r in rows})
    by_source = {
        s: {**_bucket_stats(s_t[s], s_c[s], s_fail[s]), "dropped_tr_below_080": int(dropped_tr[s])}
        for s in sources
    }
    by_source_part = {
        f"{s}/{p}": _bucket_stats(sp_t[(s, p)], sp_c[(s, p)], sp_fail[(s, p)])
        for s in sources
        for p in PARTS
        if sp_t[(s, p)] or sp_fail[(s, p)]
    }
    return {
        "by_source": by_source,
        "by_source_part": by_source_part,
        "total_tubes": len(rows),
        "total_ok": sum(v["tubes"] for v in by_source.values()),
        "total_failed": sum(v["failed_tubes"] for v in by_source.values()),
        "total_dropped_tr_below_080": sum(dropped_tr.values()),
    }


def evaluate_crop_gate(summary: dict[str, Any], required_sources: Sequence[str] = SOURCES) -> dict[str, Any]:
    """Apply CRITERIA_STAGE2.json crop gate: MEVA/AVA median tight >= 0.99, any source >= 0.90."""
    by_source = summary.get("by_source", {})
    reasons: list[str] = []
    for src in required_sources:
        if src not in by_source or not by_source[src].get("tubes"):
            reasons.append(f"missing_source:{src}")
    for src, stats in sorted(by_source.items()):
        med = stats.get("tight_median")
        if med is None:
            reasons.append(f"{src}:no_valid_tubes")
            continue
        if src in STRICT_SOURCES and float(med) < STRICT_MIN_MEDIAN:
            reasons.append(f"{src}:tight_median={med:.5f}<{STRICT_MIN_MEDIAN}")
        elif float(med) < ANY_MIN_MEDIAN:
            reasons.append(f"{src}:tight_median={med:.5f}<{ANY_MIN_MEDIAN}")
    return {"decision": "PASS" if not reasons else "STOP", "reasons": reasons}


def filter_out_local_rows(
    rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[int]], dict[str, Any]]:
    """Remove `source == 'local'` rows from `tr` and `va`, compact indices to `0..N-1`, and return exclusion metadata."""
    if any(str(r.get("part", "")) not in PARTS for r in rows):
        raise ValueError(f"Unsupported part in rows; expected only {PARTS}")
    clean_rows: list[dict[str, Any]] = []
    keep_idx: dict[str, list[int]] = {}
    excl_ids: dict[str, list[str]] = {}
    excl_orig: dict[str, list[int]] = {}
    for part in PARTS:
        part_rows = sorted((r for r in rows if str(r.get("part", "")) == part), key=lambda r: int(r["i"]))
        kept = [r for r in part_rows if str(r.get("source", "")) != "local"]
        excl = [r for r in part_rows if str(r.get("source", "")) == "local"]
        keep_idx[part] = [int(r["i"]) for r in kept]
        excl_ids[part], excl_orig[part] = [str(r["tube_id"]) for r in excl], [int(r["i"]) for r in excl]
        for new_i, r in enumerate(kept):
            clean_rows.append({
                "part": part, "i": new_i, "source": str(r["source"]),
                "tube_id": str(r["tube_id"]), "video": str(r["video"]),
            })
    n_etr, n_eva = len(excl_ids["tr"]), len(excl_ids["va"])
    n_ktr, n_kva = len(keep_idx["tr"]), len(keep_idx["va"])
    excl_info = {
        "exclude_local": True, "counts": {"tr": n_etr, "va": n_eva, "total": n_etr + n_eva},
        "kept_counts": {"tr": n_ktr, "va": n_kva, "total": n_ktr + n_kva},
        "tr_tube_ids": excl_ids["tr"], "va_tube_ids": excl_ids["va"],
        "tr_orig_indices": excl_orig["tr"], "va_orig_indices": excl_orig["va"],
    }
    return clean_rows, keep_idx, excl_info


def write_filtered_cache_no_locked_test(src: Path, dst: Path, keep_indices: dict[str, Sequence[int]]) -> None:
    """Copy packed v5 cache with zero Locked-Test rows and `tr_`/`va_` filtered to `keep_indices`."""
    dst.mkdir(parents=True, exist_ok=True)
    tr_idx, va_idx = np.asarray(keep_indices["tr"], dtype=np.int64), np.asarray(keep_indices["va"], dtype=np.int64)
    with np.load(src / "n4_v5_packed_cache.npz", allow_pickle=False) as d:
        out_arrs = {
            k: (d[k][:0] if k.startswith("te_") else d[k][tr_idx] if k.startswith("tr_") else d[k][va_idx] if k.startswith("va_") else d[k])
            for k in d.files
        }
        np.savez(dst / "n4_v5_packed_cache.npz", **out_arrs)
    meta = json.loads((src / "n4_v5_packed_meta.json").read_text(encoding="utf-8"))
    out_meta: dict[str, Any] = {}
    for k, v in meta.items():
        if k.startswith("te_"):
            out_meta[k] = []
        elif k.startswith("tr_") and isinstance(v, list):
            out_meta[k] = [v[int(i)] for i in keep_indices["tr"]]
        elif k.startswith("va_") and isinstance(v, list):
            out_meta[k] = [v[int(i)] for i in keep_indices["va"]]
        elif k == "mix_summary" and isinstance(v, dict):
            upd = {"train_total": len(keep_indices["tr"]), "fixed_val_total": len(keep_indices["va"])}
            out_meta[k] = {**v, **{mk: mv for mk, mv in upd.items() if mk in v}}
        else:
            out_meta[k] = v
    (dst / "n4_v5_packed_meta.json").write_text(json.dumps(out_meta), encoding="utf-8", newline="\n")


def assert_no_media_in_package(ds_dir: Path) -> None:
    """Fail if any file in `ds_dir` has a forbidden image/video extension."""
    bad = [p.relative_to(ds_dir).as_posix() for p in sorted(ds_dir.rglob("*")) if p.is_file() and p.suffix.lower() in FORBIDDEN_MEDIA_EXTS]
    if bad:
        raise RuntimeError(f"Package must not contain image/video files ({len(bad)}): {bad[:5]}")
