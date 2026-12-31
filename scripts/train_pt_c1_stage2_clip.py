"""Train Stage-2 CLIP top-2 fine-tuning (`D_cliptune`) or frozen-CLIP control (`D_control`) from Stage-1 `A_gru`.

  python -m scripts.train_pt_c1_stage2_clip --arm D_cliptune --seed 42 --epochs 6 \
      --crops <part1_dir> --stage1 <stage1_dir> --out-dir <out_dir>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from online_lvc_pt.c1_crop_dataset import (
    TubeCropDataset,
    amp_ctx,
    encode_dataset_features,
    find_stage1_ckpt,
    norm_tensors,
    prepare_stage2_datasets,
    standardise_cls,
    verify_full_path_causality,
    write_stage2_captions,
)
from online_lvc_pt.c1_crop_recut import STEPS, TILE_SIZE
from online_lvc_pt.c1_hidden_cache import (
    HiddenCacheDataset,
    build_or_load_hidden_cache,
    encode_hidden_features,
)
from online_lvc_pt.infra.clip_tunable import (
    MAX_CHUNK_SIZE,
    TunableClipVisionEncoder,
    normalize_clip_tiles_tensor,
)
from scripts.train_pt_c1_person_arch import (
    _atomic_save,
    _encode_batch,
    _split_dict,
    _weight_deltas,
    eval_nats_per_word,
    load_arch_checkpoint,
)
from scripts.train_pt_c1_person_v5 import _eval_split, amp_dtype, log

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("D_cliptune", "D_control")
CAP_LR, CAP_WD, CAP_MIN_LR = 1e-4, 0.02, 5e-6
CLIP_LR, CLIP_WD, CLIP_MIN_LR = 1e-5, 0.01, 1e-7
WARMUP_FRAC = 0.05


def _make_opt_and_sched(
    arm: str, model: nn.Module, clip: TunableClipVisionEncoder, total_steps: int
) -> tuple[torch.optim.AdamW, torch.optim.lr_scheduler.LambdaLR, list[nn.Parameter]]:
    cap_params = [p for p in model.parameters() if p.requires_grad]
    warmup = max(1, round(WARMUP_FRAC * total_steps))

    def _lrf(min_r: float):
        return lambda s: (
            (s + 1) / max(1, warmup)
            if s < warmup
            else min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup))))
        )

    groups: list[dict[str, Any]] = [{"params": cap_params, "lr": CAP_LR, "weight_decay": CAP_WD}]
    lambdas, all_params = [_lrf(CAP_MIN_LR / CAP_LR)], list(cap_params)
    if arm == "D_cliptune":
        clip_params = clip.trainable_parameters()
        groups.append({"params": clip_params, "lr": CLIP_LR, "weight_decay": CLIP_WD})
        lambdas.append(_lrf(CLIP_MIN_LR / CLIP_LR))
        all_params.extend(clip_params)
    opt = torch.optim.AdamW(groups)
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambdas), all_params


def _v5_loss(
    model: nn.Module, xt: torch.Tensor, xc: torch.Tensor, xtr: torch.Tensor, xco: torch.Tensor,
    xp: torch.Tensor, ycl: torch.Tensor, ids: torch.Tensor, msk: torch.Tensor, clar_ce: nn.Module,
) -> torch.Tensor:
    pref, clg = model.encode_prefix(xt, xc, xtr, xco, xp)  # type: ignore[operator]
    nll_pos = model.sequence_nll(pref, ids, msk, label_smoothing=0.05)  # type: ignore[operator]
    nll_neg = model.sequence_nll(torch.roll(pref, shifts=1, dims=0), ids, msk, label_smoothing=0.0)  # type: ignore[operator]
    return nll_pos.mean() + 0.35 * torch.relu(0.45 - (nll_neg - nll_pos)).mean() + 0.25 * clar_ce(clg.float(), ycl)


def _step_opt(
    loss: torch.Tensor, opt: torch.optim.Optimizer, sched: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler, params: list[nn.Parameter],
) -> float:
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    scaler.step(opt)
    scaler.update()
    sched.step()
    return float(loss.item())


def _clip_cls(clip: TunableClipVisionEncoder, x: torch.Tensor, dev: str, tune: bool) -> torch.Tensor:
    """CLS outputs from uint8 tiles (full path) or from cached bottom hidden states (top only)."""
    if x.dtype == torch.uint8:
        return clip.encode(normalize_clip_tiles_tensor(x, device=dev).flatten(0, 1), tune=tune)
    return clip.encode_from_hidden(x.to(dev, non_blocking=True).flatten(0, 1), tune=tune)


def _encode_va(
    clip: TunableClipVisionEncoder, va_feed: TubeCropDataset | HiddenCacheDataset, norm_t: tuple[torch.Tensor, ...],
    dev: str, bs: int, nw: int, amp_dt: torch.dtype,
) -> tuple[np.ndarray, np.ndarray, float]:
    fn = encode_hidden_features if isinstance(va_feed, HiddenCacheDataset) else encode_dataset_features
    return fn(clip, va_feed, norm_t, dev, batch_size=bs, num_workers=nw, amp_dt=amp_dt)  # type: ignore[arg-type]


def _train_epoch_cliptune(
    clip: TunableClipVisionEncoder, model: nn.Module, tok: Any, tr_raw: dict[str, Any],
    tr_ds: TubeCropDataset | HiddenCacheDataset,
    norm_t: tuple[torch.Tensor, ...], opt: torch.optim.Optimizer, sched: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler, params: list[nn.Parameter], rng: np.random.Generator, cfg: dict[str, Any],
) -> tuple[float, float]:
    clip.train()
    model.train()
    dev, amp_dt = cfg["device"], cfg["amp_dt"]
    clar_ce, (dev_type, use_amp) = nn.CrossEntropyLoss(), amp_ctx(dev, amp_dt)
    order = rng.permutation(len(tr_ds)).tolist()
    loader = DataLoader(
        Subset(tr_ds, order), batch_size=cfg["batch_size"], shuffle=False,
        num_workers=cfg["num_workers"], pin_memory=(dev_type == "cuda"),
    )
    tot, nb, t0 = 0.0, 0, time.monotonic()
    for x, row_ids in loader:
        idx = row_ids.numpy()
        xtr, xco, xp = (
            torch.from_numpy(tr_raw[k][idx].astype(np.float32)).to(dev, non_blocking=True) for k in ("tr", "co", "p")
        )
        ycl = torch.from_numpy(tr_raw["cl"][idx]).to(dev, non_blocking=True)
        ids, msk = (t.to(dev, non_blocking=True) for t in _encode_batch([tr_raw["caps"][int(i)] for i in idx], tok))
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev_type, dtype=amp_dt, enabled=use_amp):
            xt, xc = standardise_cls(_clip_cls(clip, x, dev, tune=True).view(len(idx), 2 * STEPS, -1), norm_t, steps=STEPS)
            loss = _v5_loss(model, xt, xc, xtr, xco, xp, ycl, ids, msk, clar_ce)
        tot += _step_opt(loss, opt, sched, scaler, params)
        nb += 1
    return tot / max(1, nb), (time.monotonic() - t0) / max(1, nb)


def _train_epoch_control(
    model: nn.Module, tok: Any, tr_cached: dict[str, Any], opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LRScheduler, scaler: torch.amp.GradScaler,
    params: list[nn.Parameter], rng: np.random.Generator, cfg: dict[str, Any],
) -> tuple[float, float]:
    model.train()
    dev, amp_dt, bs = cfg["device"], cfg["amp_dt"], cfg["batch_size"]
    clar_ce, (dev_type, use_amp) = nn.CrossEntropyLoss(), amp_ctx(dev, amp_dt)
    n_tr, tot, nb, t0 = len(tr_cached["caps"]), 0.0, 0, time.monotonic()
    order = rng.permutation(n_tr)
    for s in range(0, n_tr, bs):
        idx = order[s : s + bs]
        xt, xc, xtr, xco, xp = (
            torch.from_numpy(tr_cached[k][idx].astype(np.float32)).to(dev) for k in ("t", "c", "tr", "co", "p")
        )
        ycl = torch.from_numpy(tr_cached["cl"][idx]).to(dev)
        ids, msk = (t.to(dev) for t in _encode_batch([tr_cached["caps"][int(i)] for i in idx], tok))
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev_type, dtype=amp_dt, enabled=use_amp):
            loss = _v5_loss(model, xt, xc, xtr, xco, xp, ycl, ids, msk, clar_ce)
        tot += _step_opt(loss, opt, sched, scaler, params)
        nb += 1
    return tot / max(1, nb), (time.monotonic() - t0) / max(1, nb)


def _eval_fixed_val(
    model: nn.Module, tok: Any, va_base: dict[str, Any], va_t: np.ndarray, va_c: np.ndarray, dev: str, bs: int
) -> tuple[dict[str, Any], float, float]:
    va_res = _eval_split(
        model, tok, va_t, va_c, va_base["tr"], va_base["co"], va_base["p"], va_base["cl"], va_base["caps"], dev,
    )  # type: ignore[arg-type]
    va_res.pop("preds")
    val_nats = eval_nats_per_word(model, tok, {**va_base, "t": va_t, "c": va_c}, dev, bs)
    score = round(va_res["rouge_l"] + 0.5 * va_res["grounding_gap_rl"] - 0.5 * va_res["defect_pct"], 4)
    return va_res, val_nats, score


def _restore_or_init(
    arm: str, seed: int, clip: TunableClipVisionEncoder, model: nn.Module, opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LRScheduler, scaler: torch.amp.GradScaler, resume_path: Path, dev: str,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    if resume_path.is_file():
        ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict({k: v.to(dev) for k, v in ck["model_sd"].items()})
        if arm == "D_cliptune" and ck.get("clip_trainable_sd"):
            clip.load_trainable_state_dict(ck["clip_trainable_sd"])
        opt.load_state_dict(ck["opt_sd"])
        sched.load_state_dict(ck["sched_sd"])
        if ck.get("scaler_sd"):
            scaler.load_state_dict(ck["scaler_sd"])
        rng.bit_generator.state = ck["rng_state"]
        clip.set_init_trainable(ck["init_clip_w"])
        log(f"[{arm} s={seed}] Resumed from {resume_path.name} at epoch {int(ck['epoch']) + 1}")
        return {k: ck[k] for k in ("best", "best_cap_sd", "best_clip_sd", "history", "init_cap_w")} | {
            "start_ep": int(ck["epoch"]) + 1, "rng": rng, "elapsed_sec": float(ck.get("elapsed_sec", 0.0)),
            "peak_mem_mb": float(ck.get("peak_mem_mb", 0.0)),
        }
    return {
        "start_ep": 0, "rng": rng, "best": {"score": -1e9, "epoch": -1, "val": {}, "val_nats": 0.0},
        "best_cap_sd": None, "best_clip_sd": None, "history": [], "elapsed_sec": 0.0, "peak_mem_mb": 0.0,
        "init_cap_w": {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad},
    }


def _record_eval(
    arm: str, ep: int, loss: float | None, sec_step: float | None, eval_out: tuple[dict[str, Any], float, float],
    model: nn.Module, clip: TunableClipVisionEncoder, state: dict[str, Any], elapsed_min: float, peak_mb: float,
    seed: int, epochs: int,
) -> None:
    va_res, val_nats, score = eval_out
    row: dict[str, Any] = {
        "epoch": ep, "train_loss": None if loss is None else round(loss, 4), "selection_score": score,
        "val_nats_per_word": val_nats, "val_metrics": va_res, "minutes": round(elapsed_min, 3), "peak_mem_mb": round(peak_mb, 1),
    }
    if sec_step is not None:
        row["sec_per_step"] = round(sec_step, 4)
    state["history"].append(row)
    ls = "init" if loss is None else f"{loss:.3f}"
    log(f"[{arm} s={seed}] ep={ep:02d}/{epochs} loss={ls} sc={score:.2f} nats={val_nats:.2f} min={elapsed_min:.2f} mem={peak_mb:.0f}MB")
    if score > state["best"]["score"] or (state["best"]["epoch"] == 0 and ep > 0 and score >= state["best"]["score"]):
        state["best"] = {"score": score, "epoch": ep, "val": va_res, "val_nats": val_nats}
        state["best_cap_sd"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        state["best_clip_sd"] = clip.trainable_state_dict() if arm == "D_cliptune" else None


def _save_resume(
    path: Path, arm: str, seed: int, ep: int, model: nn.Module, clip: TunableClipVisionEncoder,
    opt: torch.optim.Optimizer, sched: torch.optim.lr_scheduler.LRScheduler, scaler: torch.amp.GradScaler,
    state: dict[str, Any], tot_sec: float,
) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save({
        "epoch": ep, "arm": arm, "seed": seed, "model_sd": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "clip_trainable_sd": clip.trainable_state_dict() if arm == "D_cliptune" else {}, "opt_sd": opt.state_dict(),
        "sched_sd": sched.state_dict(), "scaler_sd": scaler.state_dict(), "rng_state": state["rng"].bit_generator.state,
        "best": state["best"], "best_cap_sd": state["best_cap_sd"], "best_clip_sd": state["best_clip_sd"],
        "history": state["history"], "init_cap_w": state["init_cap_w"], "init_clip_w": clip.snapshot_init_trainable(),
        "elapsed_sec": tot_sec, "peak_mem_mb": state["peak_mem_mb"],
    }, tmp)
    os.replace(tmp, path)


def _run_epochs(
    arm: str, seed: int, epochs: int, clip: TunableClipVisionEncoder, model: nn.Module, tok: Any,
    tr_raw: dict[str, Any], tr_ds: TubeCropDataset | HiddenCacheDataset, va_base: dict[str, Any],
    va_ds: TubeCropDataset | HiddenCacheDataset,
    norm_t: tuple[torch.Tensor, ...], opt: torch.optim.Optimizer, sched: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler, params: list[nn.Parameter], state: dict[str, Any], cfg: dict[str, Any],
    tr_cached: dict[str, Any] | None, va_cached: tuple[np.ndarray, np.ndarray] | None,
) -> dict[str, Any] | None:
    dev, amp_dt, bs, nw = cfg["device"], cfg["amp_dt"], cfg["batch_size"], cfg["num_workers"]

    def _eval_now() -> tuple[dict[str, Any], float, float]:
        vt, vc = va_cached if va_cached is not None else _encode_va(clip, va_ds, norm_t, dev, bs, nw, amp_dt)[:2]
        return _eval_fixed_val(model, tok, va_base, vt, vc, dev, bs)

    if state["start_ep"] == 0:
        _record_eval(arm, 0, None, None, _eval_now(), model, clip, state, 0.0, 0.0, seed, epochs)
        state["start_ep"] = 1
    for ep in range(state["start_ep"], epochs + 1):
        if dev.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        if arm == "D_cliptune":
            loss, s_step = _train_epoch_cliptune(
                clip, model, tok, tr_raw, tr_ds, norm_t, opt, sched, scaler, params, state["rng"], cfg
            )
        else:
            assert tr_cached is not None
            loss, s_step = _train_epoch_control(model, tok, tr_cached, opt, sched, scaler, params, state["rng"], cfg)
        peak_mb = torch.cuda.max_memory_allocated() / 1e6 if dev.startswith("cuda") else 0.0
        state["peak_mem_mb"] = max(state["peak_mem_mb"], peak_mb)
        tot_sec = state["elapsed_sec"] + (time.monotonic() - cfg["t0"])
        _record_eval(arm, ep, loss, s_step, _eval_now(), model, clip, state, tot_sec / 60.0, peak_mb, seed, epochs)
        _save_resume(cfg["resume_path"], arm, seed, ep, model, clip, opt, sched, scaler, state, tot_sec)
        if cfg["stop_after_epoch"] is not None and ep >= cfg["stop_after_epoch"]:
            return {"stopped_at_epoch": ep, "resume_path": str(cfg["resume_path"]), "history": state["history"]}
    return None


def _load_frozen_features(
    path: Path, kept_idx: np.ndarray, n_tr_total: int, n_va_total: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Load precomputed standardised frozen-CLIP recut features from `gate` for `D_control` reuse."""
    with np.load(path, allow_pickle=False) as z:
        tr_t, tr_c = z["tr_t"], z["tr_c"]
        va_t, va_c = z["va_t"], z["va_c"]
        if len(tr_t) != n_tr_total or len(va_t) != n_va_total:
            raise ValueError(
                f"Frozen features shape mismatch in {path}: tr={len(tr_t)} (expected {n_tr_total}), "
                f"va={len(va_t)} (expected {n_va_total})"
            )
        clip_ms = float(np.asarray(z["clip_ms_per_person"]).reshape(()))
        return (
            tr_t[kept_idx].astype(np.float32),
            tr_c[kept_idx].astype(np.float32),
            va_t.astype(np.float32),
            va_c.astype(np.float32),
            clip_ms,
        )


def _finalize_stage2(
    arm: str, seed: int, clip: TunableClipVisionEncoder, model: nn.Module, tok: Any,
    va_base: dict[str, Any], va_ds: TubeCropDataset, norm_t: tuple[torch.Tensor, ...],
    state: dict[str, Any], meta: dict[str, Any],
) -> dict[str, Any]:
    dev, amp_dt, out_dir = meta["device"], meta["amp_dt"], meta["out_dir"]
    tr_clip_d = round(clip.trainable_weight_delta(), 6)
    tr_enc_d, tr_dec_d = _weight_deltas("A_gru", model, state["init_cap_w"])
    assert (tr_clip_d > 0.0) if arm == "D_cliptune" else (tr_clip_d == 0.0), f"Bad CLIP delta={tr_clip_d}"
    assert tr_enc_d > 0.0 and tr_dec_d > 0.0, f"Zero captioner update: enc={tr_enc_d} dec={tr_dec_d}"
    model.load_state_dict({k: v.to(dev) for k, v in state["best_cap_sd"].items()})
    if arm == "D_cliptune" and state["best_clip_sd"] is not None:
        clip.load_trainable_state_dict(state["best_clip_sd"])
    model.eval()
    clip.eval()
    caus = verify_full_path_causality(
        clip, model, norm_t, dev, tile_size=meta["tile_size"], pose_dim=int(va_base["p"].shape[-1])
    )
    assert caus < 1e-5, f"Full-path causality violation: {caus}"
    clip_d = round(clip.trainable_weight_delta(), 6)
    enc_d, dec_d = _weight_deltas("A_gru", model, state["init_cap_w"])
    if arm == "D_control" and meta.get("va_cached") is not None and meta.get("cached_clip_ms") is not None:
        va_t, va_c = meta["va_cached"]
        clip_ms = float(meta["cached_clip_ms"])
    else:
        va_t, va_c, clip_ms = encode_dataset_features(
            clip, va_ds, norm_t, dev, batch_size=meta["batch_size"], num_workers=meta["num_workers"], amp_dt=amp_dt
        )
    total_ms, cap_ms = write_stage2_captions(arm, seed, model, tok, va_base, va_t, va_c, clip_ms, dev, amp_dt, out_dir)
    pt_path, js_path = out_dir / f"{arm}_s{seed}.pt", out_dir / f"{arm}_s{seed}.json"
    step_times = [r["sec_per_step"] for r in state["history"] if "sec_per_step" in r]
    common = {
        "arm": arm, "seed": seed, "settings": meta["settings"], "provenance": clip.describe(),
        "best_epoch": state["best"]["epoch"], "selection_score": state["best"]["score"], "val_metrics": state["best"]["val"],
        "causality_diff": caus, "clip_weight_delta": clip_d, "captioner_weight_delta": round(math.sqrt(enc_d**2 + dec_d**2), 4),
        "enc_weight_delta": enc_d, "dec_weight_delta": dec_d,
    }
    summary = {
        **common, "val_nats_per_word": state["best"]["val_nats"], "trained_clip_weight_delta": tr_clip_d,
        "n_train_rows": meta["n_train_rows"], "dropped_train_tubes": meta["dropped_train_tubes"], "n_fixed_val": len(va_base["caps"]),
        "gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu", "train_dtype": str(amp_dt),
        "minutes": round(meta["total_sec"] / 60.0, 3), "sec_per_step": round(float(np.mean(step_times)), 4) if step_times else 0.0,
        "hidden_cache_build_min": round(float(meta.get("hidden_cache_build_min", 0.0)), 3),
        "peak_mem_mb": round(state["peak_mem_mb"], 1), "ms_per_person": total_ms, "ms_per_person_clip": round(clip_ms, 2),
        "ms_per_person_captioner": cap_ms, "ckpt_name": pt_path.name, "history": state["history"],
        "trained_params_clip": sum(p.numel() for p in clip.trainable_parameters()) if arm == "D_cliptune" else 0,
        "trained_params_captioner": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in clip.parameters()) + sum(p.numel() for p in model.parameters()),
    }
    payload = {**common, "norm_stats": meta["norm_stats"], "state_dict_captioner": state["best_cap_sd"],
               "state_dict_clip_trainable": state["best_clip_sd"], "tokenizer": tok.to_dict()}
    _atomic_save(pt_path, payload, js_path, summary)
    meta["resume_path"].unlink(missing_ok=True)
    return summary


def train_stage2(
    arm: str, *, seed: int = 42, epochs: int = 6, crops_dir: Path, stage1_dir: Path, out_dir: Path,
    cache_dir: Path = ROOT / "output/pt_n4_v5/models", fraction: float = 1.0, batch_size: int = 48,
    num_workers: int = 2, chunk_size: int = MAX_CHUNK_SIZE, device: str | None = None,
    amp_dt: torch.dtype | None = None, clip_encoder: TunableClipVisionEncoder | None = None,
    tile_size: int = TILE_SIZE, stop_after_epoch: int | None = None,
    frozen_features_path: Path | None = None, hidden_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Stage-2 training (`D_cliptune` or `D_control`) with per-epoch resume and Fixed-Val selection."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm={arm!r}; expected one of {ARMS}")
    out_dir.mkdir(parents=True, exist_ok=True)
    if (js := out_dir / f"{arm}_s{seed}.json").is_file() and (out_dir / f"captions_{arm}_s{seed}.json").is_file():
        log(f"[SKIP] {js.name} already exists")
        return json.loads(js.read_text(encoding="utf-8"))
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_dt = amp_dt if amp_dt is not None else (amp_dtype(dev) if dev.startswith("cuda") else torch.float32)
    t0 = time.monotonic()
    torch.manual_seed(seed)
    np.random.seed(seed)
    data, tr_raw, va_base, tr_ds, va_ds, kept_idx, dropped_all = prepare_stage2_datasets(cache_dir, crops_dir, fraction, tile_size)
    s1_ckpt = find_stage1_ckpt(stage1_dir, seed)
    loaded, s1_meta = load_arch_checkpoint(s1_ckpt, dev), torch.load(s1_ckpt, map_location="cpu", weights_only=False)
    clip = (
        clip_encoder.to(dev)
        if clip_encoder is not None
        else TunableClipVisionEncoder.from_pretrained(device=dev, verify=True, chunk_size=chunk_size)
    )
    norm_t = norm_tensors(data["norm_stats"], dev)
    opt, sched, params = _make_opt_and_sched(arm, loaded.model, clip, epochs * max(1, (len(kept_idx) + batch_size - 1) // batch_size))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.startswith("cuda") and use_dt == torch.float16))
    resume_path = out_dir / f"resume_{arm}_s{seed}.pt"
    state = _restore_or_init(arm, seed, clip, loaded.model, opt, sched, scaler, resume_path, dev)
    tr_cached, va_cached, cached_clip_ms = None, None, None
    if arm == "D_control":
        if frozen_features_path is not None and frozen_features_path.is_file():
            tr_t, tr_c, va_t0, va_c0, cached_clip_ms = _load_frozen_features(
                frozen_features_path, kept_idx, len(tr_raw["caps"]), len(va_base["caps"])
            )
            log(f"[{arm} s={seed}] Reused frozen CLIP features from {frozen_features_path.name}")
        else:
            tr_t, tr_c, _ = encode_dataset_features(clip, tr_ds, norm_t, dev, batch_size=batch_size, num_workers=num_workers, amp_dt=use_dt)
            va_t0, va_c0, cached_clip_ms = encode_dataset_features(clip, va_ds, norm_t, dev, batch_size=batch_size, num_workers=num_workers, amp_dt=use_dt)
        tr_cached, va_cached = {**_split_dict(data, "tr", kept_idx), "t": tr_t, "c": tr_c}, (va_t0, va_c0)
    tr_feed, va_feed, build_min = tr_ds, va_ds, 0.0
    if arm == "D_cliptune" and hidden_cache_dir is not None:
        kw = {"batch_size": batch_size, "num_workers": num_workers, "amp_dt": use_dt, "log": log}
        tr_feed, m_tr = build_or_load_hidden_cache(clip, tr_ds, hidden_cache_dir, dev, **kw)  # type: ignore[arg-type]
        va_feed, m_va = build_or_load_hidden_cache(clip, va_ds, hidden_cache_dir, dev, **kw)  # type: ignore[arg-type]
        build_min = m_tr + m_va
    cfg = {"device": dev, "amp_dt": use_dt, "batch_size": batch_size, "num_workers": num_workers,
           "resume_path": resume_path, "t0": t0, "stop_after_epoch": stop_after_epoch}
    if (early := _run_epochs(arm, seed, epochs, clip, loaded.model, loaded.tok, tr_raw, tr_feed, va_base, va_feed, norm_t,
                             opt, sched, scaler, params, state, cfg, tr_cached, va_cached)) is not None:
        return early
    settings = {"arm": arm, "seed": seed, "epochs": epochs, "batch_size": batch_size, "fraction": fraction, "cap_lr": CAP_LR,
                "cap_wd": CAP_WD, "cap_min_lr": CAP_MIN_LR, "clip_lr": CLIP_LR, "clip_wd": CLIP_WD, "clip_min_lr": CLIP_MIN_LR,
                "warmup_frac": WARMUP_FRAC, "stage1_ckpt": s1_ckpt.name,
                "clip_bottom_cache": "float16 disk memmap" if tr_feed is not tr_ds else "none", "model_kwargs": dict(s1_meta["settings"]["model_kwargs"])}
    meta = {**cfg, "out_dir": out_dir, "settings": settings, "norm_stats": data["norm_stats"], "tile_size": tile_size,
            "n_train_rows": len(kept_idx), "dropped_train_tubes": len(dropped_all),
            "va_cached": va_cached, "cached_clip_ms": cached_clip_ms, "hidden_cache_build_min": build_min,
            "total_sec": state["elapsed_sec"] + (time.monotonic() - t0)}
    return _finalize_stage2(arm, seed, clip, loaded.model, loaded.tok, va_base, va_ds, norm_t, state, meta)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for flag, kw in (
        ("--arm", {"choices": ARMS, "required": True}), ("--seed", {"type": int, "default": 42}),
        ("--epochs", {"type": int, "default": 6}), ("--crops", {"type": Path, "required": True}),
        ("--stage1", {"type": Path, "required": True}), ("--out-dir", {"type": Path, "required": True}),
        ("--cache-dir", {"type": Path, "default": ROOT / "output/pt_n4_v5/models"}), ("--fraction", {"type": float, "default": 1.0}),
        ("--batch-size", {"type": int, "default": 48}), ("--num-workers", {"type": int, "default": 2}),
        ("--chunk-size", {"type": int, "default": MAX_CHUNK_SIZE}), ("--device", {"default": ""}),
        ("--frozen-features", {"type": Path, "default": None}), ("--hidden-cache-dir", {"type": Path, "default": None}),
    ):
        ap.add_argument(flag, **kw)
    a = ap.parse_args()
    train_stage2(
        a.arm, seed=a.seed, epochs=a.epochs, crops_dir=a.crops, stage1_dir=a.stage1, out_dir=a.out_dir, cache_dir=a.cache_dir,
        fraction=a.fraction, batch_size=a.batch_size, num_workers=a.num_workers, chunk_size=a.chunk_size, device=a.device or None,
        frozen_features_path=a.frozen_features, hidden_cache_dir=a.hidden_cache_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
