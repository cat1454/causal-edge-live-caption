"""Kaggle 2x T4 (internet on, FP16, 0 CU): combined Stage-2 Part 1 (crops to /tmp + gate) + Part 2 (cliptune/control).

Cuts person crops strictly under `/tmp` so `/kaggle/working` never contains image/video files, runs the
CRITERIA_STAGE2.json crop gate (STOP -> write CROP_CHECK.json & STATUS.json, exit 2, no training),
then runs Wave 0 smoke and Wave 1 training reading crops from `/tmp`. A try/finally guard asserts zero
forbidden media files remain under `/kaggle/working` on normal exit and on error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

MANIFEST = "PACKAGE_MANIFEST.json"
EXCLUDED_LOCAL_REL = "data/EXCLUDED_LOCAL.json"
INDEX_REL = "data/index_tr_va.jsonl"
SOURCES_REL = "data/stage2_sources.json"
CACHE_DIR_REL = Path("output/pt_n4_v5/models")
TRANSFORMERS = "transformers==5.2.0"

TMP_BASE = Path("/tmp/stage2_combined")
WORK = TMP_BASE / "work"
CROPS_ROOT = TMP_BASE / "crops_root"
WORKING_ROOT = Path("/kaggle/working")
OUT = WORKING_ROOT / "out"

KAGGLE_WALL_MIN = 720.0
CROP_WATCHDOG_MIN = 240.0
LAST_START_MIN = 600.0
FULL_EPOCHS = 6
FORBIDDEN_WORKING_EXTS = (".webp", ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".mp4", ".avi", ".mkv")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_media_files(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return [p for p in sorted(root.rglob("*")) if p.is_file() and p.suffix.lower() in FORBIDDEN_WORKING_EXTS]


def purge_and_assert_no_media(working_root: Path) -> list[str]:
    """Delete any forbidden image/video file under `working_root`, log every name, and assert none remain."""
    deleted: list[str] = []
    for path in _find_media_files(working_root):
        rel = path.relative_to(working_root).as_posix()
        log(f"[MEDIA-GUARD] Deleting forbidden media under {working_root}: {rel}")
        path.unlink(missing_ok=True)
        deleted.append(rel)
    remaining = _find_media_files(working_root)
    assert not remaining, (
        f"Forbidden media files still present under {working_root}: "
        f"{[p.relative_to(working_root).as_posix() for p in remaining]}"
    )
    if deleted:
        log(f"[MEDIA-GUARD] Purged {len(deleted)} forbidden media file(s) under {working_root}")
    else:
        log(f"[MEDIA-GUARD] Verified clean: 0 forbidden media files under {working_root}")
    return deleted


def _assert_outside_working(path: Path, working_root: Path, label: str) -> None:
    rp, rw = path.resolve(), working_root.resolve()
    if rp == rw or rp.is_relative_to(rw):
        raise RuntimeError(f"{label} ({rp}) must not reside inside working dir ({rw})")


def unpack_and_verify_packages(inputs: Path, work: Path) -> tuple[Path, dict[str, Any]]:
    """Unpack 1 combined or 2 separate nolocal packages into `work` and verify sha256 of every file."""
    manifests = sorted(inputs.rglob(MANIFEST))
    if not manifests or len(manifests) > 2:
        raise FileNotFoundError(f"Expected 1 or 2 {MANIFEST} under {inputs}, found {len(manifests)}")
    work.mkdir(parents=True, exist_ok=True)
    merged_sha: dict[str, str] = {}
    excl_flags: list[bool] = []
    criteria_sha: str | None = None
    for mf_path in manifests:
        src_dir = mf_path.parent
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        files: dict[str, str] = mf["sha256"]
        bad = [f for f, h in files.items() if not (src_dir / f).is_file() or _sha256(src_dir / f) != h]
        if bad:
            raise RuntimeError(f"{src_dir.name}: {len(bad)} package files failed sha256: {bad[:5]}")
        excl_flags.append(bool(mf.get("exclude_local", False)) or (src_dir / EXCLUDED_LOCAL_REL).is_file())
        criteria_sha = criteria_sha or mf.get("criteria_sha256")
        for rel, h in files.items():
            if rel in merged_sha and merged_sha[rel] != h:
                raise RuntimeError(f"Conflicting sha256 for {rel} across input packages")
            dst = work / rel
            if rel not in merged_sha:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_dir / rel, dst)
                merged_sha[rel] = h
    if len(set(excl_flags)) > 1:
        raise RuntimeError(f"Inconsistent exclude_local flags across input packages: {excl_flags}")
    exclude_local = excl_flags[0]
    merged: dict[str, Any] = {"exclude_local": exclude_local, "combined": True, "sha256": merged_sha}
    if criteria_sha:
        merged["criteria_sha256"] = criteria_sha
    (work / MANIFEST).write_text(json.dumps(merged, indent=1) + "\n", encoding="utf-8", newline="\n")
    required = (INDEX_REL, SOURCES_REL, (CACHE_DIR_REL / "n4_v5_packed_cache.npz").as_posix(),
                (CACHE_DIR_REL / "n4_v5_packed_meta.json").as_posix())
    if missing := [r for r in required if not (work / r).is_file()]:
        raise FileNotFoundError(f"Unpacked package missing required files: {missing}")
    return work, merged


def _log_time_budget(phase: str, t0: float, crop_watchdog_min: float, last_start_min: float) -> dict[str, float]:
    elapsed = (time.monotonic() - t0) / 60.0
    rem_last = max(0.0, last_start_min - elapsed)
    rem_wall = max(0.0, KAGGLE_WALL_MIN - elapsed)
    log(
        f"[TIME-BUDGET {phase}] elapsed={elapsed:.1f}m | wall_limit={KAGGLE_WALL_MIN:.0f}m | "
        f"part1_watchdog={crop_watchdog_min:.0f}m | last_start={last_start_min:.0f}m | "
        f"rem_to_last_start={rem_last:.1f}m | rem_wall={rem_wall:.1f}m"
    )
    return {
        "wall_limit_min": KAGGLE_WALL_MIN, "part1_watchdog_min": crop_watchdog_min,
        "last_start_min": last_start_min, "elapsed_min": round(elapsed, 2),
        "remaining_to_last_start_min": round(rem_last, 2), "remaining_wall_min": round(rem_wall, 2),
    }


def _run_part1_crops(
    work: Path, inputs: Path, crops_root: Path, out: Path, n_gpus: int, gpu_name: str,
    exclude_local: bool, t0: float, crop_watchdog_min: float,
    encode_fn: Callable[[Path, Path, int], tuple[dict[Any, Any], dict[Any, Any]]] | None = None,
) -> tuple[dict[str, Any], bool, float]:
    from online_lvc_pt.c1_crop_recut import load_tr_va_rows
    from scripts import kaggle_pt_c1_stage2_crops_runner as crops_runner

    crops_runner.WORK = crops_root.parent / "crops_decode_work"
    out.mkdir(parents=True, exist_ok=True)
    crops_root.mkdir(parents=True, exist_ok=True)
    if exclude_local and (work / EXCLUDED_LOCAL_REL).is_file():
        shutil.copy2(work / EXCLUDED_LOCAL_REL, out / "EXCLUDED_LOCAL.json")
    failed, stopped = crops_runner.cut_all_remote_sources(work, inputs, crops_root / "crops", t0, crop_watchdog_min)
    (out / "FAILED_CUTS.jsonl").write_text("".join(json.dumps(x) + "\n" for x in failed), encoding="utf-8", newline="\n")
    tight_cos, ctx_cos = (
        encode_fn(work, crops_root, n_gpus) if encode_fn is not None else crops_runner._launch_encode_shards(work, crops_root, n_gpus)
    )
    part1_min = round((time.monotonic() - t0) / 60.0, 2)
    extra = {"phase": "part1_crops", "gpu": gpu_name, "n_gpus": n_gpus, "watchdog_stopped": stopped, "elapsed_min": part1_min}
    check = crops_runner.merge_and_gate(
        load_tr_va_rows(work / INDEX_REL), tight_cos, ctx_cos, crops_root, exclude_local=exclude_local, extra_status=extra,
    )
    for name in ("CROP_CHECK.json", "COSINE.npz", "STATUS.json"):
        shutil.copy2(crops_root / name, out / name)
    log(f"CROP GATE: {check['gate']['decision']} | reasons={check['gate']['reasons']} | part1={part1_min:.1f}m")
    return check, stopped, part1_min


def _run_part2_train(
    work: Path, inputs: Path, crops_root: Path, out: Path, n_gpus: int, exclude_local: bool,
    t0: float, epochs: int, last_start_min: float, part1_info: dict[str, Any], *,
    skip_prefetch: bool = False,
    smoke_executor: Callable[[list[Any]], dict[str, str]] | None = None,
    wave1_executor: Callable[[list[Any]], dict[str, str]] | None = None,
) -> tuple[dict[str, Any], int]:
    from online_lvc_pt.c1_crop_dataset import select_kept_indices
    from scripts import kaggle_pt_c1_stage2_runner as s2

    stage1_dir = s2.find_stage1_dir(inputs)
    s2.check_crop_gate(crops_root, expected_exclude_local=exclude_local)
    s2._seed_resume_from_inputs(inputs, out)
    if not skip_prefetch:
        s2._prefetch_clip_weights()
    meta = json.loads((work / CACHE_DIR_REL / "n4_v5_packed_meta.json").read_text(encoding="utf-8"))
    kept_tr, dropped_tr = select_kept_indices("tr", len(meta["tr_caps"]), crops_root / "COSINE.npz")
    log(f"Part 2 ready | stage1={stage1_dir} | crops={crops_root} | kept_tr={len(kept_tr)} dropped_tr={len(dropped_tr)}")
    smoke_out = out / "smoke"
    sm_exec = smoke_executor or (
        lambda jobs: s2.run_wave_on_gpus(jobs, work, crops_root, stage1_dir, smoke_out, n_gpus, t0, last_start_min=last_start_min)
    )
    w1_exec = wave1_executor or (
        lambda jobs: s2.run_wave_on_gpus(jobs, work, crops_root, stage1_dir, out, n_gpus, t0, last_start_min=last_start_min)
    )
    report = s2.run_stage2_waves(
        out, crops_root, len(kept_tr), sm_exec, w1_exec, epochs=epochs, expected_exclude_local=exclude_local,
    )
    skipped = [name for name, msg in report["wave1_jobs"].items() if str(msg).startswith("skipped")]
    report["part1"] = part1_info
    report["time_budget"] = {
        "wall_limit_min": KAGGLE_WALL_MIN, "last_start_min": last_start_min,
        "total_elapsed_min": round((time.monotonic() - t0) / 60.0, 2), "skipped_wave1_jobs": skipped,
    }
    (out / "STATUS.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    log(json.dumps(report))
    return report, (0 if all(str(s).startswith("ok") for s in report["wave1_jobs"].values()) else 1)


def _mark_crop_gate_stop(out: Path) -> None:
    st = json.loads((out / "STATUS.json").read_text(encoding="utf-8"))
    st.update({"phase": "part1_crop_gate_stop", "training_started": False})
    (out / "STATUS.json").write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8", newline="\n")
    log("Crop gate STOP: skipping all training and exiting with code 2")


def _detect_gpus(allow_cpu: bool) -> tuple[int, str]:
    import torch

    n_gpus = torch.cuda.device_count()
    if n_gpus == 0 and not allow_cpu:
        raise RuntimeError("No GPU available in this Kaggle session")
    return n_gpus, (torch.cuda.get_device_name(0) if n_gpus else "cpu")


def run_combined(
    *, inputs: Path = Path("/kaggle/input"), work: Path = WORK, crops_root: Path = CROPS_ROOT,
    out: Path = OUT, working_root: Path = WORKING_ROOT, epochs: int = FULL_EPOCHS,
    crop_watchdog_min: float = CROP_WATCHDOG_MIN, last_start_min: float = LAST_START_MIN,
    allow_cpu: bool = False, skip_pip: bool = False, skip_prefetch: bool = False, start_time: float | None = None,
    encode_fn: Callable[[Path, Path, int], tuple[dict[Any, Any], dict[Any, Any]]] | None = None,
    smoke_executor: Callable[[list[Any]], dict[str, str]] | None = None,
    wave1_executor: Callable[[list[Any]], dict[str, str]] | None = None,
) -> int:
    """Execute Part 1 (crops in /tmp + gate) then Part 2 (Wave 0 + Wave 1) with a try/finally media guard."""
    t0, added_sys_path, work_str = (time.monotonic() if start_time is None else start_time), False, str(work)
    try:
        _assert_outside_working(work, working_root, "work")
        _assert_outside_working(crops_root, working_root, "crops_root")
        _log_time_budget("start", t0, crop_watchdog_min, last_start_min)
        if not skip_pip:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", TRANSFORMERS], check=True)
        work, mf = unpack_and_verify_packages(inputs, work)
        work_str = str(work)
        if work_str not in sys.path:
            sys.path.insert(0, work_str)
            added_sys_path = True
        n_gpus, gpu_name = _detect_gpus(allow_cpu)
        exclude_local = bool(mf.get("exclude_local", False))
        log(f"Unpacked & verified {work} | GPUs={n_gpus} ({gpu_name}) | exclude_local={exclude_local}")
        check, stopped, part1_min = _run_part1_crops(
            work, inputs, crops_root, out, n_gpus, gpu_name, exclude_local, t0, crop_watchdog_min, encode_fn=encode_fn,
        )
        if check["gate"]["decision"] != "PASS":
            _mark_crop_gate_stop(out)
            return 2
        _log_time_budget("after_part1", t0, crop_watchdog_min, last_start_min)
        part1_info = {
            "decision": "PASS", "total_ok": check["total_ok"], "total_failed": check["total_failed"],
            "total_dropped_tr_below_080": check["total_dropped_tr_below_080"],
            "watchdog_stopped": stopped, "elapsed_min": part1_min,
        }
        _, rc = _run_part2_train(
            work, inputs, crops_root, out, n_gpus, exclude_local, t0, epochs, last_start_min, part1_info,
            skip_prefetch=skip_prefetch, smoke_executor=smoke_executor, wave1_executor=wave1_executor,
        )
        _log_time_budget("done", t0, crop_watchdog_min, last_start_min)
        return rc
    finally:
        if added_sys_path and work_str in sys.path:
            sys.path.remove(work_str)
        purge_and_assert_no_media(working_root)
        if out.resolve() != working_root.resolve() and not out.resolve().is_relative_to(working_root.resolve()):
            purge_and_assert_no_media(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--epochs", type=int, default=FULL_EPOCHS)
    ap.add_argument("--inputs", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--crops-root", type=Path, default=CROPS_ROOT)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--working-root", type=Path, default=WORKING_ROOT)
    ap.add_argument("--crop-watchdog-min", type=float, default=CROP_WATCHDOG_MIN)
    ap.add_argument("--last-start-min", type=float, default=LAST_START_MIN)
    args = ap.parse_args()
    return run_combined(
        inputs=args.inputs, work=args.work, crops_root=args.crops_root, out=args.out,
        working_root=args.working_root, epochs=args.epochs,
        crop_watchdog_min=args.crop_watchdog_min, last_start_min=args.last_start_min,
    )


if __name__ == "__main__":
    raise SystemExit(main())
