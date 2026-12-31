"""Stage 2 crop tile dataset and dropped-tube filter over recut lossless WebP tube grids.

Returns the 16 uint8 tiles `[16, 224, 224, 3]` (first 8 tight, next 8 ctx) plus the cache row index;
CLIP normalisation happens on the GPU. Train rows drop tubes whose mean tight cosine in `COSINE.npz`
is below `0.80`, identically for both arms. Fixed-Val rows are never dropped, and Locked-Test (`te`)
is refused.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from online_lvc_pt.c1_crop_recut import (
    DROP_TR_MIN_MEAN_TIGHT,
    PARTS,
    STEPS,
    TILE_SIZE,
    crop_filename,
    load_tube_webp,
)
from online_lvc_pt.infra.clip_tunable import (
    TunableClipVisionEncoder,
    normalize_clip_tiles_tensor,
)


def resolve_crops_bundle(crops_root: Path) -> tuple[Path, Path, Path]:
    """Locate `(crops_dir, cosine_npz, crop_check_json)` under a Stage-2 Part-1 output directory."""
    root = Path(crops_root)
    candidates = [root, root / "out"]
    for base in candidates:
        c_dir = base / "crops"
        cos = base / "COSINE.npz"
        chk = base / "CROP_CHECK.json"
        if c_dir.is_dir() and cos.is_file() and chk.is_file():
            return c_dir, cos, chk
    hits = sorted(root.rglob("CROP_CHECK.json"))
    for chk in hits:
        base = chk.parent
        c_dir, cos = base / "crops", base / "COSINE.npz"
        if c_dir.is_dir() and cos.is_file():
            return c_dir, cos, chk
    raise FileNotFoundError(f"Could not find crops/, COSINE.npz and CROP_CHECK.json under {root}")


def require_crop_check_pass(crop_check_path: Path) -> dict[str, Any]:
    """Load `CROP_CHECK.json` and raise if the Part-1 crop gate did not PASS."""
    payload = json.loads(Path(crop_check_path).read_text(encoding="utf-8"))
    gate = payload.get("gate", {})
    decision = str(gate.get("decision", ""))
    if decision != "PASS":
        reasons = gate.get("reasons", [])
        raise RuntimeError(f"Refusing to train: CROP_CHECK.json decision={decision!r}, reasons={reasons}")
    return payload


def select_kept_indices(
    part: str,
    n_rows: int,
    cosine_npz: Path,
    *,
    min_mean_tight: float = DROP_TR_MIN_MEAN_TIGHT,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(kept_indices, dropped_indices)` for `part` (`tr` or `va`).

    Train rows with missing/NaN crops or mean tight cosine `< min_mean_tight` are dropped identically
    for both arms. Fixed-Val (`va`) rows are never dropped.
    """
    if part not in PARTS:
        raise ValueError(f"Unsupported part {part!r}; expected one of {PARTS} (Locked-Test is forbidden)")
    all_idx = np.arange(int(n_rows), dtype=np.int64)
    if part == "va":
        with np.load(cosine_npz, allow_pickle=False) as z:
            if "va_tight" in z.files and len(z["va_tight"]) != n_rows:
                raise ValueError(f"COSINE.npz has {len(z['va_tight'])} va rows, expected {n_rows}")
        return all_idx, np.zeros((0,), dtype=np.int64)
    with np.load(cosine_npz, allow_pickle=False) as z:
        tr_tight = z["tr_tight"].astype(np.float32)
        tr_ok = z["tr_ok"].astype(bool) if "tr_ok" in z.files else np.ones((len(tr_tight),), dtype=bool)
    if len(tr_tight) != n_rows or len(tr_ok) != n_rows:
        raise ValueError(f"COSINE.npz has {len(tr_tight)} tr rows, expected {n_rows}")
    finite = np.isfinite(tr_tight).all(axis=1)
    mean_cos = np.where(finite, np.nanmean(tr_tight, axis=1), -1.0)
    keep_mask = tr_ok & finite & (mean_cos >= float(min_mean_tight))
    return all_idx[keep_mask], all_idx[~keep_mask]


class TubeCropDataset(Dataset[tuple[torch.Tensor, int]]):
    """Dataset over recut tube WebP grids returning `(tiles_u8 [16, S, S, 3], row_index)`."""

    def __init__(
        self,
        crops_dir: Path,
        part: str,
        row_indices: Sequence[int] | np.ndarray,
        *,
        steps: int = STEPS,
        tile_size: int = TILE_SIZE,
    ) -> None:
        if part not in PARTS:
            raise ValueError(f"Unsupported part {part!r}; expected one of {PARTS} (Locked-Test is forbidden)")
        self.crops_dir = Path(crops_dir)
        self.part = str(part)
        self.row_indices = np.asarray(row_indices, dtype=np.int64)
        self.steps = int(steps)
        self.tile_size = int(tile_size)

    def __len__(self) -> int:
        return len(self.row_indices)

    def __getitem__(self, pos: int) -> tuple[torch.Tensor, int]:
        row_idx = int(self.row_indices[pos])
        path = self.crops_dir / crop_filename(self.part, row_idx)
        tight, ctx = load_tube_webp(path, steps=self.steps, size=self.tile_size)
        tiles = np.ascontiguousarray(np.concatenate([tight, ctx], axis=0))
        return torch.from_numpy(tiles), row_idx


def norm_tensors(norm_stats: dict[str, np.ndarray], device: str) -> tuple[torch.Tensor, ...]:
    """Return `(tight_mean, tight_std, ctx_mean, ctx_std)` shaped `[1, 1, D]` float32 on `device`."""
    keys = ("tight_mean", "tight_std", "ctx_mean", "ctx_std")
    return tuple(torch.as_tensor(norm_stats[k], dtype=torch.float32, device=device).view(1, 1, -1) for k in keys)


def standardise_cls(cls_seq: torch.Tensor, norm_t: tuple[torch.Tensor, ...], steps: int = STEPS) -> tuple[torch.Tensor, torch.Tensor]:
    """Split `[B, 2*steps, D]` CLIP CLS outputs into standardised `(tight, ctx)` float32 tensors."""
    t_mean, t_std, c_mean, c_std = norm_t
    return (cls_seq[:, :steps].float() - t_mean) / t_std, (cls_seq[:, steps:].float() - c_mean) / c_std


def amp_ctx(device: str, dt: torch.dtype) -> tuple[str, bool]:
    """Return `(device_type, enabled)` for `torch.autocast` on CUDA FP16/BF16 or CPU BF16."""
    dev_type = "cuda" if device.startswith("cuda") else "cpu"
    enabled = (dev_type == "cuda" and dt in (torch.float16, torch.bfloat16)) or (dev_type == "cpu" and dt == torch.bfloat16)
    return dev_type, enabled


@torch.no_grad()
def encode_dataset_features(
    clip: TunableClipVisionEncoder,
    ds: TubeCropDataset,
    norm_t: tuple[torch.Tensor, ...],
    device: str,
    *,
    batch_size: int = 48,
    num_workers: int = 0,
    amp_dt: torch.dtype = torch.float32,
    steps: int = STEPS,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Encode every tube in `ds` with frozen CLIP -> `(tight_std, ctx_std, ms_per_person)`."""
    clip.eval()
    dev_type, use_amp = amp_ctx(device, amp_dt)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(dev_type == "cuda"))
    t_list, c_list = [], []
    if dev_type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for tiles_u8, _ in loader:
        pix = normalize_clip_tiles_tensor(tiles_u8, device=device).flatten(0, 1)
        with torch.autocast(device_type=dev_type, dtype=amp_dt, enabled=use_amp):
            cls_seq = clip.encode(pix, tune=False).view(int(tiles_u8.shape[0]), 2 * steps, -1)
        xt, xc = standardise_cls(cls_seq, norm_t, steps=steps)
        t_list.append(xt.cpu().numpy().astype(np.float32))
        c_list.append(xc.cpu().numpy().astype(np.float32))
    if dev_type == "cuda":
        torch.cuda.synchronize()
    ms_per = (time.perf_counter() - t0) * 1000.0 / max(1, len(ds))
    return np.concatenate(t_list, axis=0), np.concatenate(c_list, axis=0), ms_per


@torch.no_grad()
def verify_full_path_causality(
    clip: Any,
    model: Any,
    norm_t: tuple[torch.Tensor, ...],
    device: str,
    *,
    tile_size: int = TILE_SIZE,
    pose_dim: int = 93,
    steps: int = STEPS,
) -> float:
    """Replace future tiles/inputs (`t >= steps//2`) and return max abs drift on earlier prefix outputs."""
    clip.eval()
    model.eval()
    half, g = steps // 2, torch.Generator().manual_seed(99)
    tiles1 = torch.randint(0, 256, (2, 2 * steps, tile_size, tile_size, 3), dtype=torch.uint8, generator=g)
    tr1, co1 = torch.rand(2, steps, 8, generator=g).to(device), torch.zeros(2, 15, device=device)
    p1 = torch.randn(2, steps, pose_dim, generator=g).to(device)
    tiles2, tr2, p2 = tiles1.clone(), tr1.clone(), p1.clone()
    tiles2[:, half:steps] = torch.randint(0, 256, (2, steps - half, tile_size, tile_size, 3), dtype=torch.uint8, generator=g)
    tiles2[:, steps + half :] = torch.randint(0, 256, (2, steps - half, tile_size, tile_size, 3), dtype=torch.uint8, generator=g)
    tr2[:, half:] = torch.rand(2, steps - half, 8, generator=g).to(device)
    p2[:, half:] = torch.randn(2, steps - half, pose_dim, generator=g).to(device) * 5.0

    def _run(tiles: torch.Tensor, tr: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        pix = normalize_clip_tiles_tensor(tiles, device=device).flatten(0, 1)
        xt, xc = standardise_cls(clip.encode(pix, tune=False).view(2, 2 * steps, -1), norm_t, steps=steps)
        return model.encode_prefix(xt, xc, tr, co1, p)[0]

    return float((_run(tiles1, tr1, p1)[:, :half] - _run(tiles2, tr2, p2)[:, :half]).abs().max().item())


def find_stage1_ckpt(stage1_dir: Path, seed: int) -> Path:
    """Locate Stage-1 `A_gru` checkpoint for `seed` inside `stage1_dir`."""
    p = Path(stage1_dir)
    if p.is_file():
        return p
    name = f"A_gru_s{seed}_lr0.5_f1.pt"
    for cand in (p / name, p / "out" / name):
        if cand.is_file():
            return cand
    if hits := sorted(p.rglob(f"A_gru_s{seed}_lr*_f1.pt")):
        return hits[0]
    raise FileNotFoundError(f"Missing Stage-1 A_gru checkpoint for seed={seed} under {p}")


def write_stage2_captions(
    arm: str,
    seed: int,
    model: Any,
    tok: Any,
    va_base: dict[str, Any],
    va_t: np.ndarray,
    va_c: np.ndarray,
    clip_ms: float,
    dev: str,
    amp_dt: torch.dtype,
    out_dir: Path,
) -> tuple[float, float]:
    """Generate Fixed-Val captions for prefixes `k=1..8` and atomically write `captions_{arm}_s{seed}.json`."""
    import os

    import transformers

    from scripts.eval_pt_c1_person_v5_paper_suite import (
        T_STEPS,
        LoadedModel,
        generate,
        prefix_view,
        traj_prefix_view,
    )

    lm = LoadedModel(f"{arm}_s{seed}", model, tok, None)
    prefixes: dict[str, list[str]] = {}
    cap_ms = 0.0
    for k in range(1, T_STEPS + 1):
        preds, ms = generate(
            lm, prefix_view(va_t, k), prefix_view(va_c, k), traj_prefix_view(va_base["tr"], k),
            va_base["co"], prefix_view(va_base["p"], k), dev,
        )
        prefixes[str(k)] = preds
        if k == T_STEPS:
            cap_ms = ms
    total_ms = round(clip_ms + cap_ms, 2)
    payload = {
        "arm": arm, "arch": arm, "seed": seed,
        "gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu",
        "train_dtype": str(amp_dt), "torch": torch.__version__, "transformers": transformers.__version__,
        "ms_per_person": total_ms, "ms_per_person_clip": round(clip_ms, 2), "ms_per_person_captioner": round(cap_ms, 2),
        "fixed_val": prefixes[str(T_STEPS)], "prefixes": prefixes,
    }
    tmp, dst = out_dir / f"captions_{arm}_s{seed}.json.tmp", out_dir / f"captions_{arm}_s{seed}.json"
    tmp.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
    os.replace(tmp, dst)
    return total_ms, round(cap_ms, 2)


def prepare_stage2_datasets(cache_dir: Path, crops_dir: Path, fraction: float, tile_size: int) -> tuple[Any, ...]:
    """Verify crop gate, load non-test v5 cache, filter dropped train tubes, and build tr/va `TubeCropDataset`."""
    from scripts.train_pt_c1_person_arch import _split_dict, select_train_indices
    from scripts.train_pt_c1_person_v5 import load_packed_cache

    crop_tiles_dir, cosine_npz, crop_check_json = resolve_crops_bundle(crops_dir)
    require_crop_check_pass(crop_check_json)
    data = {k: v for k, v in load_packed_cache(cache_dir).items() if not k.startswith("te_")}
    tr_raw, va_base = _split_dict(data, "tr"), _split_dict(data, "va")
    kept_all, dropped_all = select_kept_indices("tr", len(tr_raw["caps"]), cosine_npz)
    kept_idx = kept_all if fraction >= 1.0 else kept_all[select_train_indices(len(kept_all), fraction)]
    va_kept, _ = select_kept_indices("va", len(va_base["caps"]), cosine_npz)
    return (
        data, tr_raw, va_base, TubeCropDataset(crop_tiles_dir, "tr", kept_idx, tile_size=tile_size),
        TubeCropDataset(crop_tiles_dir, "va", va_kept, tile_size=tile_size), kept_idx, dropped_all,
    )
