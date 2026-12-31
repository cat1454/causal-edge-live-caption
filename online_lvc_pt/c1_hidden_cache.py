"""Disk cache of frozen CLIP bottom hidden states for Stage 2 `D_cliptune`.

The bottom of `TunableClipVisionEncoder` (embeddings, `pre_layrnorm`, layers `0..split-1`) is frozen, in eval
mode, dropout-free, and the crop tiles get no augmentation. Its output for a tube therefore never changes during
training. This module runs that bottom once per tube, stores the hidden states `[2*steps, tokens, dim]` in an
`.npy` memmap (float16 by default), and serves them back so each epoch only runs the tunable top. The tunable
top, the loss and the Fixed-Val selection are unchanged; the only difference is the cache dtype rounding.

Only `tr` and `va` datasets are accepted (via `TubeCropDataset`, which refuses Locked-Test).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from online_lvc_pt.c1_crop_dataset import TubeCropDataset, amp_ctx, standardise_cls
from online_lvc_pt.c1_crop_recut import STEPS
from online_lvc_pt.infra.clip_tunable import (
    TunableClipVisionEncoder,
    normalize_clip_tiles_tensor,
)

CACHE_DTYPE = np.float16
LOG_EVERY_TUBES = 480


def hidden_cache_paths(cache_dir: Path, part: str) -> tuple[Path, Path]:
    """Return `(data_npy, meta_json)` for the `part` cache under `cache_dir`."""
    base = Path(cache_dir)
    return base / f"clip_bottom_{part}.npy", base / f"clip_bottom_{part}.meta.json"


def hidden_cache_ready(cache_dir: Path, parts: tuple[str, ...] = ("tr", "va")) -> bool:
    """True iff every `part` cache has its completion meta file."""
    return all(hidden_cache_paths(cache_dir, p)[1].is_file() for p in parts)


def _cache_key(clip: TunableClipVisionEncoder, ds: TubeCropDataset, dtype: np.dtype) -> dict[str, Any]:
    rows = np.ascontiguousarray(ds.row_indices, dtype=np.int64)
    return {
        "part": ds.part,
        "n_rows": len(rows),
        "rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
        "steps": int(ds.steps),
        "tile_size": int(ds.tile_size),
        "split_idx": int(clip.split_idx),
        "provenance": clip.provenance.as_record(),
        "dtype": np.dtype(dtype).name,
    }


class HiddenCacheDataset(Dataset[tuple[torch.Tensor, int]]):
    """Serves cached bottom hidden states `[2*steps, tokens, dim]` plus the cache row index, in `ds` order."""

    def __init__(self, data_path: Path, row_indices: np.ndarray) -> None:
        self.data_path = Path(data_path)
        self.row_indices = np.asarray(row_indices, dtype=np.int64)
        self._arr: np.ndarray | None = None

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_arr": None}

    def _array(self) -> np.ndarray:
        if self._arr is None:
            self._arr = np.load(self.data_path, mmap_mode="r")
        return self._arr

    def __len__(self) -> int:
        return len(self.row_indices)

    def __getitem__(self, pos: int) -> tuple[torch.Tensor, int]:
        return torch.from_numpy(np.array(self._array()[pos])), int(self.row_indices[pos])


def _write_cache(
    clip: TunableClipVisionEncoder, ds: TubeCropDataset, tmp_path: Path, device: str, *,
    batch_size: int, num_workers: int, amp_dt: torch.dtype, dtype: np.dtype, log: Callable[[str], None],
) -> tuple[int, ...]:
    dev_type, use_amp = amp_ctx(device, amp_dt)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(dev_type == "cuda"))
    arr: np.ndarray | None = None
    pos, t0, next_log = 0, time.monotonic(), LOG_EVERY_TUBES
    for tiles_u8, _ in loader:
        b = int(tiles_u8.shape[0])
        pix = normalize_clip_tiles_tensor(tiles_u8, device=device).flatten(0, 1)
        with torch.autocast(device_type=dev_type, dtype=amp_dt, enabled=use_amp):
            hid = clip.encode_bottom(pix)
        hid = hid.view(b, 2 * ds.steps, *hid.shape[1:])
        if arr is None:
            shape = (len(ds), *hid.shape[1:])
            arr = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=dtype, shape=shape)
        arr[pos : pos + b] = hid.to(torch.float32).cpu().numpy().astype(dtype)
        pos += b
        if pos >= next_log:
            log(f"[HIDDEN-CACHE] {ds.part} {pos}/{len(ds)} tubes ({(time.monotonic() - t0) / 60.0:.1f} min)")
            next_log += LOG_EVERY_TUBES
    if arr is None or pos != len(ds):
        raise RuntimeError(f"Hidden cache for {ds.part} wrote {pos}/{len(ds)} tubes")
    arr.flush()
    shape_out = tuple(int(x) for x in arr.shape)
    del arr
    return shape_out


def build_or_load_hidden_cache(
    clip: TunableClipVisionEncoder, ds: TubeCropDataset, cache_dir: Path, device: str, *,
    batch_size: int = 48, num_workers: int = 0, amp_dt: torch.dtype = torch.float32,
    dtype: np.dtype = CACHE_DTYPE, log: Callable[[str], None] = print,
) -> tuple[HiddenCacheDataset, float]:
    """Return `(dataset, build_minutes)`; reuses a complete cache whose key matches, else builds it atomically."""
    data_path, meta_path = hidden_cache_paths(cache_dir, ds.part)
    key = _cache_key(clip, ds, dtype)
    if meta_path.is_file() and data_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("key") == key:
            log(f"[HIDDEN-CACHE] reuse {data_path.name} shape={meta.get('shape')}")
            return HiddenCacheDataset(data_path, ds.row_indices), 0.0
        log(f"[HIDDEN-CACHE] key mismatch for {data_path.name}; rebuilding")
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    meta_path.unlink(missing_ok=True)
    clip.eval()
    t0 = time.monotonic()
    tmp_path = data_path.with_name(data_path.stem + ".tmp.npy")
    shape = _write_cache(
        clip, ds, tmp_path, device, batch_size=batch_size, num_workers=num_workers, amp_dt=amp_dt, dtype=dtype, log=log,
    )
    os.replace(tmp_path, data_path)
    build_min = (time.monotonic() - t0) / 60.0
    meta_tmp = meta_path.with_suffix(".json.tmp")
    meta_tmp.write_text(json.dumps({"key": key, "shape": list(shape), "build_min": round(build_min, 3)}), encoding="utf-8")
    os.replace(meta_tmp, meta_path)
    log(f"[HIDDEN-CACHE] built {data_path.name} shape={list(shape)} in {build_min:.1f} min")
    return HiddenCacheDataset(data_path, ds.row_indices), build_min


@torch.no_grad()
def encode_hidden_features(
    clip: TunableClipVisionEncoder, ds: HiddenCacheDataset, norm_t: tuple[torch.Tensor, ...], device: str, *,
    batch_size: int = 48, num_workers: int = 0, amp_dt: torch.dtype = torch.float32, steps: int = STEPS,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Cached counterpart of `encode_dataset_features`: run only the top -> `(tight_std, ctx_std, ms_per_person)`."""
    clip.eval()
    dev_type, use_amp = amp_ctx(device, amp_dt)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(dev_type == "cuda"))
    t_list, c_list = [], []
    t0 = time.perf_counter()
    for hid, _ in loader:
        b = int(hid.shape[0])
        with torch.autocast(device_type=dev_type, dtype=amp_dt, enabled=use_amp):
            cls_seq = clip.encode_from_hidden(hid.flatten(0, 1), tune=False).view(b, 2 * steps, -1)
        xt, xc = standardise_cls(cls_seq, norm_t, steps=steps)
        t_list.append(xt.cpu().numpy().astype(np.float32))
        c_list.append(xc.cpu().numpy().astype(np.float32))
    ms_per = (time.perf_counter() - t0) * 1000.0 / max(1, len(ds))
    return np.concatenate(t_list, axis=0), np.concatenate(c_list, axis=0), ms_per
