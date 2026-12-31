"""Colab T4 GPU (FP16 + GradScaler) runner for Stage-2 CLIP top-2 fine-tuning and crop gate.

Takes `--jobs` (e.g. `gate,D_control:42,D_control:102,D_control:202,D_cliptune:42`) and `--budget-min`:
  - `gate`: runs frozen CLIP-L/14 over every recut tr/va tube, writes `COSINE.npz` and `CROP_CHECK.json`
    using the exact CRITERIA_STAGE2.json thresholds. On STOP, writes `STATUS.json` and exits 2 (trains
    nothing). On PASS, saves standardised frozen features for `D_control` to reuse so CLIP never runs twice.
  - Runs without `gate` require prior `CROP_CHECK.json` (PASS) and `COSINE.npz`, refusing to start if missing.
  - Every training job uses `scripts/train_pt_c1_stage2_clip.py` (epoch-0 eval, per-epoch Fixed-Val selection,
    causality check, CLIP delta asserts, `write_stage2_captions`, identical output filenames for
    `scripts/compare_pt_c1_stage2.py`).
  - Never starts a job whose projected end exceeds `--budget-min` (using measured epoch times) and records
    skipped jobs in `STATUS.json`.
  - Emits a log/heartbeat line at least every 60 s.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from online_lvc_pt.c1_crop_recut import (
    STEPS,
    TILE_SIZE,
    crop_filename,
    load_stored_raw_features,
    load_tr_va_rows,
    load_tube_webp,
    step_cosine,
)
from online_lvc_pt.c1_hidden_cache import hidden_cache_ready
from online_lvc_pt.c1_stage2_colab import (
    PARTS_MANIFEST_NAME,
    Heartbeat,
    sha256_file,
    verify_and_unpack_tar_parts,
    write_json_atomic,
)
from scripts.kaggle_pt_c1_stage2_crops_runner import (
    CACHE_REL,
    INDEX_REL,
    merge_and_gate,
)
from scripts.kaggle_pt_c1_stage2_runner import (
    ARMS,
    BATCH_SIZE,
    CACHE_DIR_REL,
    FULL_EPOCHS,
    TRANSFORMERS,
    Stage2Job,
    check_crop_gate,
    is_job_finished,
)

DEFAULT_WORK = Path("/content/stage2_pkg")
DEFAULT_CROPS_ROOT = Path("/content/crops_bundle")
DEFAULT_STAGE1_DIR = Path("/content/stage1")
DEFAULT_OUT_DIR = Path("/content/stage2_out")
DEFAULT_BUDGET_MIN = 165.0
OUT_MANIFEST_NAME = "OUT_MANIFEST.json"
FROZEN_FEATS_NAME = "frozen_clip_recut.npz"
DEFAULT_HIDDEN_CACHE_DIR = Path("/content/stage2_hidden")
# D_cliptune runs the frozen CLIP bottom once into a disk cache (about 34 min for 8,373 tubes on a T4), then
# each epoch only runs the tunable top. Finalize re-encodes Fixed-Val through the full path (about 7 min).
DEFAULT_EPOCH_MIN: dict[str, float] = {"D_control": 0.5, "D_cliptune": 12.0}
HIDDEN_CACHE_BUILD_MIN = 34.0
JOB_OVERHEAD_MIN: dict[str, float] = {"D_control": 2.0, "D_cliptune": 7.0}
GATE_BATCH_TUBES = 16


def parse_jobs_spec(raw: str, *, epochs: int = FULL_EPOCHS) -> tuple[bool, list[Stage2Job]]:
    """Parse `--jobs` string like `gate,D_control:42,D_cliptune:42` into `(run_gate, jobs)`."""
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("Empty --jobs specification; expected 'gate' and/or '<arm>:<seed>' entries")
    run_gate = False
    jobs: list[Stage2Job] = []
    seen: set[str] = set()
    for pos, tok in enumerate(tokens):
        if tok == "gate":
            if pos != 0:
                raise ValueError("'gate' must be the first entry in --jobs when included")
            if run_gate:
                raise ValueError("Duplicate 'gate' in --jobs")
            run_gate = True
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid job token {tok!r}; expected 'gate' or '<arm>:<seed>'")
        arm, seed_str = tok.split(":", 1)
        arm = arm.strip()
        if arm not in ARMS:
            raise ValueError(f"Unknown arm {arm!r} in {tok!r}; expected one of {ARMS}")
        try:
            seed = int(seed_str.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid integer seed in {tok!r}") from exc
        if seed < 0:
            raise ValueError(f"Seed must be non-negative in {tok!r}")
        spec = Stage2Job(arm=arm, seed=seed, epochs=epochs)
        if spec.name in seen:
            raise ValueError(f"Duplicate job {spec.name!r} in --jobs")
        seen.add(spec.name)
        jobs.append(spec)
    return run_gate, jobs


def extract_measured_epoch_min(summary: dict[str, Any], epochs: int) -> float:
    """Compute measured minutes per epoch (including Fixed-Val overhead) from a completed job JSON."""
    ep_cnt = max(1, int(epochs))
    total_min = float(summary.get("minutes", 0.0)) - float(summary.get("hidden_cache_build_min", 0.0))
    if total_min > 0.0:
        return total_min / ep_cnt
    hist = [r for r in summary.get("history", []) if int(r.get("epoch", 0)) > 0 and r.get("minutes") is not None]
    if hist:
        return max(0.01, float(hist[-1]["minutes"]) / max(1, len(hist)))
    return 0.0


def project_job_minutes(
    arm: str,
    epochs: int,
    measured_epoch_min: dict[str, float],
    *,
    default_epoch_min: dict[str, float] | None = None,
) -> float:
    """Project total minutes for a job of `(arm, epochs)` using measured epoch time when available."""
    defaults = default_epoch_min or DEFAULT_EPOCH_MIN
    per_ep = measured_epoch_min.get(arm, defaults.get(arm, 15.0))
    return round(float(per_ep) * max(1, int(epochs)), 3)


def job_extra_minutes(arm: str, cache_ready: bool) -> float:
    """Minutes a job needs beyond its epochs: finalize overhead, plus the one-off bottom cache for `D_cliptune`."""
    build = HIDDEN_CACHE_BUILD_MIN if arm == "D_cliptune" and not cache_ready else 0.0
    return JOB_OVERHEAD_MIN.get(arm, 0.0) + build


def should_start_job(elapsed_min: float, projected_job_min: float, budget_min: float) -> bool:
    """Return True iff starting a job with `projected_job_min` will finish within `budget_min`."""
    return (float(elapsed_min) + float(projected_job_min)) <= float(budget_min)


def require_existing_gate_files(crops_root: Path, gate_dir: Path | None = None) -> dict[str, Any]:
    """Ensure `CROP_CHECK.json` (PASS) and `COSINE.npz` exist when `gate` is not in `--jobs`."""
    if gate_dir is not None:
        for fn in ("CROP_CHECK.json", "COSINE.npz"):
            src = gate_dir / fn
            dst = crops_root / fn
            if src.is_file() and src.resolve() != dst.resolve():
                crops_root.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
    chk_path = crops_root / "CROP_CHECK.json"
    cos_path = crops_root / "COSINE.npz"
    missing = [p.name for p in (chk_path, cos_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Run without 'gate' requires earlier gate files under {crops_root} (or --gate-dir); missing: {missing}"
        )
    return check_crop_gate(crops_root)


def write_out_manifest(out_dir: Path) -> dict[str, Any]:
    """Write `OUT_MANIFEST.json` listing every file in `out_dir` with size and sha256."""
    files = []
    for p in sorted(out_dir.iterdir()):
        if not p.is_file() or p.name == OUT_MANIFEST_NAME or p.name.endswith(".tmp"):
            continue
        files.append({
            "name": p.name,
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })
    payload = {"files": files, "total_bytes": sum(f["size_bytes"] for f in files)}
    write_json_atomic(out_dir / OUT_MANIFEST_NAME, payload)
    return payload


def run_gate_pass(
    *,
    index_path: Path,
    cache_path: Path,
    crops_root: Path,
    out_dir: Path,
    frozen_features_path: Path,
    device: str,
    batch_tubes: int = GATE_BATCH_TUBES,
    tile_size: int = TILE_SIZE,
    clip_encoder: Any | None = None,
    hb: Heartbeat | None = None,
) -> tuple[dict[str, Any], Path | None]:
    """Run frozen CLIP over all tr/va recut crops, apply CRITERIA_STAGE2 gate, and cache features on PASS."""
    import numpy as np
    import torch

    from online_lvc_pt.c1_crop_dataset import amp_ctx, norm_tensors, standardise_cls
    from online_lvc_pt.infra.clip_tunable import (
        TunableClipVisionEncoder,
        normalize_clip_tiles_tensor,
    )

    def _log(msg: str) -> None:
        if hb is not None:
            hb.log(msg)
        else:
            print(f"[GATE] {msg}", flush=True)

    rows = load_tr_va_rows(index_path)
    stored = load_stored_raw_features(cache_path)
    with np.load(cache_path, allow_pickle=False) as z:
        norm_stats = {
            "tight_mean": z["ns_tight_mean"].astype(np.float32),
            "tight_std": z["ns_tight_std"].astype(np.float32),
            "ctx_mean": z["ns_ctx_mean"].astype(np.float32),
            "ctx_std": z["ns_ctx_std"].astype(np.float32),
        }
    n_tr = len(stored["tr"]["tight"])
    n_va = len(stored["va"]["tight"])
    clip_dim = int(stored["tr"]["tight"].shape[-1])
    amp_dt = torch.float16 if device.startswith("cuda") else torch.float32
    dev_type, use_amp = amp_ctx(device, amp_dt)

    clip = (
        clip_encoder.to(device)
        if clip_encoder is not None
        else TunableClipVisionEncoder.from_pretrained(device=device, verify=True)
    )
    clip.eval()
    norm_t = norm_tensors(norm_stats, device)

    crops_dir = crops_root / "crops"
    tr_t_std = np.zeros((n_tr, STEPS, clip_dim), dtype=np.float32)
    tr_c_std = np.zeros((n_tr, STEPS, clip_dim), dtype=np.float32)
    va_t_std = np.zeros((n_va, STEPS, clip_dim), dtype=np.float32)
    va_c_std = np.zeros((n_va, STEPS, clip_dim), dtype=np.float32)
    tight_cos: dict[tuple[str, int], np.ndarray] = {}
    ctx_cos: dict[tuple[str, int], np.ndarray] = {}

    batch: list[tuple[str, int, np.ndarray]] = []
    encoded = 0
    clip_time_s = 0.0
    last_log = time.monotonic()

    def _flush() -> None:
        nonlocal encoded, clip_time_s, last_log
        if not batch:
            return
        tiles_u8 = torch.from_numpy(np.stack([b[2] for b in batch], axis=0))
        if dev_type == "cuda":
            torch.cuda.synchronize()
        t_start = time.perf_counter()
        with torch.no_grad():
            pix = normalize_clip_tiles_tensor(tiles_u8, device=device).flatten(0, 1)
            with torch.autocast(device_type=dev_type, dtype=amp_dt, enabled=use_amp):
                cls_seq = clip.encode(pix, tune=False).view(len(batch), 2 * STEPS, -1)
            raw_np = cls_seq.float().cpu().numpy()
            xt, xc = standardise_cls(cls_seq, norm_t, steps=STEPS)
            xt_np = xt.cpu().numpy().astype(np.float32)
            xc_np = xc.cpu().numpy().astype(np.float32)
        if dev_type == "cuda":
            torch.cuda.synchronize()
        clip_time_s += time.perf_counter() - t_start

        for k, (part, idx, _) in enumerate(batch):
            raw_t, raw_c = raw_np[k, :STEPS], raw_np[k, STEPS:]
            tight_cos[(part, idx)] = step_cosine(raw_t, stored[part]["tight"][idx])
            ctx_cos[(part, idx)] = step_cosine(raw_c, stored[part]["ctx"][idx])
            if part == "tr":
                tr_t_std[idx], tr_c_std[idx] = xt_np[k], xc_np[k]
            else:
                va_t_std[idx], va_c_std[idx] = xt_np[k], xc_np[k]
        encoded += len(batch)
        batch.clear()
        now = time.monotonic()
        if hb is not None:
            hb.set_status(f"gate {encoded}/{len(rows)} tubes")
        if encoded == len(rows) or (now - last_log) >= 55.0:
            last_log = now
            _log(f"Gate encoded {encoded}/{len(rows)} tubes ({clip_time_s:.1f}s CLIP time)")

    _log(f"Running frozen-CLIP gate on {len(rows)} tr/va tubes (device={device}, dtype={amp_dt})")
    for row in rows:
        part, idx = str(row["part"]), int(row["i"])
        path = crops_dir / crop_filename(part, idx)
        if not (path.is_file() and path.stat().st_size > 0):
            continue
        try:
            tight, ctx = load_tube_webp(path, steps=STEPS, size=tile_size)
        except Exception as exc:  # noqa: BLE001
            _log(f"Bad WebP {path.name}: {exc}")
            continue
        tiles = np.ascontiguousarray(np.concatenate([tight, ctx], axis=0))
        batch.append((part, idx, tiles))
        if len(batch) >= batch_tubes:
            _flush()
    _flush()

    check = merge_and_gate(rows, tight_cos, ctx_cos, out_dir, exclude_local=False)
    for fn in ("COSINE.npz", "CROP_CHECK.json"):
        src = out_dir / fn
        dst = crops_root / fn
        if src.is_file() and src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

    decision = str(check["gate"]["decision"])
    _log(f"CROP GATE: {decision} | reasons={check['gate']['reasons']} | dropped_tr={check['total_dropped_tr_below_080']}")
    if decision != "PASS":
        return check, None

    clip_ms = (clip_time_s * 1000.0) / max(1, encoded)
    frozen_features_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        frozen_features_path,
        tr_t=tr_t_std,
        tr_c=tr_c_std,
        va_t=va_t_std,
        va_c=va_c_std,
        clip_ms_per_person=np.float32(clip_ms),
    )
    _log(f"Saved frozen recut features for D_control reuse -> {frozen_features_path} ({clip_ms:.2f} ms/person)")
    return check, frozen_features_path


def _subprocess_train_job(
    spec: Stage2Job,
    *,
    work: Path,
    crops_root: Path,
    stage1_dir: Path,
    out_dir: Path,
    batch_size: int,
    num_workers: int,
    device: str,
    frozen_features_path: Path | None,
    hb: Heartbeat | None,
    hidden_cache_dir: Path | None = None,
) -> tuple[int, dict[str, Any] | None]:
    """Run one Stage-2 training job via `scripts.train_pt_c1_stage2_clip`, streaming logs to stdout & file."""
    cmd = [
        sys.executable, "-m", "scripts.train_pt_c1_stage2_clip",
        "--arm", spec.arm, "--seed", str(spec.seed), "--epochs", str(spec.epochs),
        "--batch-size", str(batch_size), "--num-workers", str(num_workers),
        "--crops", str(crops_root), "--stage1", str(stage1_dir),
        "--cache-dir", str(work / CACHE_DIR_REL), "--out-dir", str(out_dir),
        "--device", device,
    ]
    if spec.arm == "D_control" and frozen_features_path is not None and frozen_features_path.is_file():
        cmd.extend(["--frozen-features", str(frozen_features_path)])
    if spec.arm == "D_cliptune" and hidden_cache_dir is not None:
        cmd.extend(["--hidden-cache-dir", str(hidden_cache_dir)])
    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "PYTHONPATH": str(work),
    }
    log_path = out_dir / f"log_{spec.name}.txt"
    with log_path.open("w", encoding="utf-8", newline="\n") as lf:
        proc = subprocess.Popen(
            cmd, cwd=str(work), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            if hb is not None:
                hb.log(f"[{spec.name}] {line.rstrip()}")
            else:
                print(line, end="", flush=True)
        rc = proc.wait()
    js_path = out_dir / f"{spec.name}.json"
    summary = json.loads(js_path.read_text(encoding="utf-8")) if rc == 0 and js_path.is_file() else None
    return rc, summary


def run_stage2_colab(
    *,
    jobs_spec: str,
    work: Path = DEFAULT_WORK,
    crops_root: Path = DEFAULT_CROPS_ROOT,
    stage1_dir: Path = DEFAULT_STAGE1_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    gate_dir: Path | None = None,
    budget_min: float = DEFAULT_BUDGET_MIN,
    hidden_cache_dir: Path = DEFAULT_HIDDEN_CACHE_DIR,
    epochs: int = FULL_EPOCHS,
    batch_size: int = BATCH_SIZE,
    num_workers: int = 2,
    device: str = "cuda",
    default_epoch_min: dict[str, float] | None = None,
    gate_executor: Callable[[], tuple[dict[str, Any], Path | None]] | None = None,
    job_executor: Callable[[Stage2Job, Path | None], tuple[int, dict[str, Any] | None]] | None = None,
    now_fn: Callable[[], float] = time.monotonic,
    frozen_features_path: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Orchestrate Stage-2 gate + training jobs under `--budget-min`, writing `STATUS.json` & `OUT_MANIFEST.json`."""
    run_gate, jobs = parse_jobs_spec(jobs_spec, epochs=epochs)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = now_fn()
    measured_epoch_min: dict[str, float] = {}
    eff_defaults = {**DEFAULT_EPOCH_MIN, **(default_epoch_min or {})}
    feats_path = frozen_features_path or (work / FROZEN_FEATS_NAME)

    status: dict[str, Any] = {
        "jobs_spec": jobs_spec,
        "budget_min": float(budget_min),
        "run_gate": run_gate,
        "gate_decision": None,
        "gate_reasons": [],
        "jobs": {},
        "skipped_jobs": [],
        "measured_epoch_min": measured_epoch_min,
        "elapsed_min": 0.0,
    }

    with Heartbeat("STAGE2-TRAIN") as hb:
        hb.log(f"Starting Colab Stage-2 runner | jobs={jobs_spec} | budget={budget_min:.1f}m | device={device}")
        try:
            active_feats: Path | None = feats_path if feats_path.is_file() else None
            if run_gate:
                hb.set_status("running crop gate")
                if gate_executor is not None:
                    check, active_feats = gate_executor()
                else:
                    check, active_feats = run_gate_pass(
                        index_path=work / INDEX_REL,
                        cache_path=work / CACHE_REL,
                        crops_root=crops_root,
                        out_dir=out_dir,
                        frozen_features_path=feats_path,
                        device=device,
                        hb=hb,
                    )
                decision = str(check["gate"]["decision"])
                status["gate_decision"] = decision
                status["gate_reasons"] = list(check["gate"].get("reasons", []))
                if decision != "PASS":
                    for spec in jobs:
                        status["jobs"][spec.name] = "skipped: crop gate STOP"
                        status["skipped_jobs"].append({"job": spec.name, "reason": "crop_gate_STOP"})
                    status["elapsed_min"] = round((now_fn() - t0) / 60.0, 2)
                    write_json_atomic(out_dir / "STATUS.json", status)
                    write_out_manifest(out_dir)
                    hb.log(f"Crop gate STOPPED ({status['gate_reasons']}); training nothing, exiting 2.")
                    return 2, status
            else:
                chk = require_existing_gate_files(crops_root, gate_dir=gate_dir)
                status["gate_decision"] = str(chk["gate"]["decision"])
                status["gate_reasons"] = list(chk["gate"].get("reasons", []))
                for fn in ("CROP_CHECK.json", "COSINE.npz"):
                    src, dst = crops_root / fn, out_dir / fn
                    if src.is_file() and not dst.is_file():
                        shutil.copy2(src, dst)

            write_json_atomic(out_dir / "STATUS.json", status)
            write_out_manifest(out_dir)

            any_failed = False
            for spec in jobs:
                if is_job_finished(out_dir, spec):
                    status["jobs"][spec.name] = "ok (cached)"
                    hb.log(f"SKIP {spec.name} (already finished)")
                    continue
                elapsed_min = (now_fn() - t0) / 60.0
                proj_min = project_job_minutes(spec.arm, spec.epochs, measured_epoch_min, default_epoch_min=eff_defaults)
                proj_min = round(proj_min + job_extra_minutes(spec.arm, hidden_cache_ready(hidden_cache_dir)), 3)
                if not should_start_job(elapsed_min, proj_min, budget_min):
                    proj_end = round(elapsed_min + proj_min, 2)
                    msg = f"skipped: projected end {proj_end:.1f}m > budget {budget_min:.1f}m"
                    status["jobs"][spec.name] = msg
                    status["skipped_jobs"].append({
                        "job": spec.name,
                        "arm": spec.arm,
                        "seed": spec.seed,
                        "reason": "budget_exceeded",
                        "elapsed_min": round(elapsed_min, 2),
                        "projected_job_min": round(proj_min, 2),
                        "projected_end_min": proj_end,
                        "budget_min": float(budget_min),
                    })
                    hb.log(f"BUDGET STOP for {spec.name}: {msg}")
                    continue

                hb.set_status(f"training {spec.name}")
                hb.log(f"START {spec.name} | elapsed={elapsed_min:.1f}m | est={proj_min:.1f}m | budget={budget_min:.1f}m")
                jt0 = now_fn()
                if job_executor is not None:
                    rc, summary = job_executor(spec, active_feats if spec.arm == "D_control" else None)
                else:
                    rc, summary = _subprocess_train_job(
                        spec,
                        work=work,
                        crops_root=crops_root,
                        stage1_dir=stage1_dir,
                        out_dir=out_dir,
                        batch_size=batch_size,
                        num_workers=num_workers,
                        device=device,
                        frozen_features_path=active_feats if spec.arm == "D_control" else None,
                        hb=hb,
                        hidden_cache_dir=hidden_cache_dir,
                    )
                j_min = (now_fn() - jt0) / 60.0
                if rc == 0:
                    status["jobs"][spec.name] = f"ok in {j_min:.1f} min"
                    ep_m = extract_measured_epoch_min(summary or {}, spec.epochs)
                    if ep_m <= 0.0 and j_min > 0.0:
                        ep_m = j_min / max(1, spec.epochs)
                    if ep_m > 0.0:
                        measured_epoch_min[spec.arm] = round(ep_m, 3)
                else:
                    any_failed = True
                    status["jobs"][spec.name] = f"failed ({rc}) in {j_min:.1f} min"
                status["elapsed_min"] = round((now_fn() - t0) / 60.0, 2)
                write_json_atomic(out_dir / "STATUS.json", status)
                write_out_manifest(out_dir)

            status["elapsed_min"] = round((now_fn() - t0) / 60.0, 2)
            write_json_atomic(out_dir / "STATUS.json", status)
            write_out_manifest(out_dir)
            hb.log(f"Finished | jobs={status['jobs']} | skipped={len(status['skipped_jobs'])} | elapsed={status['elapsed_min']:.1f}m")
            return (1 if any_failed else 0), status
        except Exception as exc:
            status["error"] = f"{type(exc).__name__}: {exc}"
            status["elapsed_min"] = round((now_fn() - t0) / 60.0, 2)
            write_json_atomic(out_dir / "STATUS.json", status)
            write_out_manifest(out_dir)
            hb.log(f"ERROR: {status['error']}")
            raise


def _prefetch_clip_weights() -> None:
    from huggingface_hub import hf_hub_download

    from online_lvc_pt.infra.clip_encoder import CLIP_L14

    weights = hf_hub_download(CLIP_L14.name, "model.safetensors", revision=CLIP_L14.revision)
    CLIP_L14.verify(Path(weights))
    hf_hub_download(CLIP_L14.name, "config.json", revision=CLIP_L14.revision)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", required=True, help="Comma-separated jobs, e.g. gate,D_control:42,D_cliptune:42")
    ap.add_argument("--budget-min", type=float, default=DEFAULT_BUDGET_MIN)
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--crops-root", type=Path, default=DEFAULT_CROPS_ROOT)
    ap.add_argument("--crops-parts-dir", type=Path, default=None, help="Optional dir of <=1 GB crops tar parts to verify & unpack")
    ap.add_argument("--stage1", type=Path, default=DEFAULT_STAGE1_DIR)
    ap.add_argument("--gate-dir", type=Path, default=None, help="Directory with prior CROP_CHECK.json and COSINE.npz")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--hidden-cache-dir", type=Path, default=DEFAULT_HIDDEN_CACHE_DIR)
    ap.add_argument("--epochs", type=int, default=FULL_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="")
    ap.add_argument("--install-transformers", action="store_true", help="Install pinned transformers==5.2.0 on Colab")
    ap.add_argument("--est-cliptune-epoch-min", type=float, default=DEFAULT_EPOCH_MIN["D_cliptune"])
    ap.add_argument("--est-control-epoch-min", type=float, default=DEFAULT_EPOCH_MIN["D_control"])
    args = ap.parse_args(argv)

    if args.install_transformers:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", TRANSFORMERS], check=True)
    if args.crops_parts_dir is not None:
        verify_and_unpack_tar_parts(args.crops_parts_dir, args.crops_root, manifest_name=PARTS_MANIFEST_NAME)
    if str(args.work) not in sys.path:
        sys.path.insert(0, str(args.work))

    import torch

    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no GPU is available in this Colab session")
    _prefetch_clip_weights()
    rc, _ = run_stage2_colab(
        jobs_spec=args.jobs,
        work=args.work,
        crops_root=args.crops_root,
        stage1_dir=args.stage1,
        out_dir=args.out,
        gate_dir=args.gate_dir,
        budget_min=args.budget_min,
        hidden_cache_dir=args.hidden_cache_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=dev,
        default_epoch_min={
            "D_cliptune": args.est_cliptune_epoch_min,
            "D_control": args.est_control_epoch_min,
        },
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
