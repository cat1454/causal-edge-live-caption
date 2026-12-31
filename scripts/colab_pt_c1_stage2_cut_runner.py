"""Colab CPU runtime runner for Stage-2 AVA + MEVA person-crop recutting.

Cuts AVA (S3, `decode_ava_1hz_frames`) and MEVA (S3, `download_s3_video`) lossless 2x8 WebP tiles
into `/content/crops/{ava,meva}`, deletes each source video immediately after cutting, uses a CPU
ProcessPoolExecutor, logs at least every 60 s, stops cleanly on `--budget-min`, and packs outputs
into <= 1 GB tar parts with `PARTS_MANIFEST.json` (sha256 + file counts).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

from online_lvc_pt.c1_crop_recut import crop_filename
from online_lvc_pt.c1_stage2_colab import (
    MAX_PART_BYTES,
    PARTS_MANIFEST_NAME,
    Heartbeat,
    is_valid_webp,
    pack_tar_parts,
    write_json_atomic,
)
from scripts.kaggle_pt_c1_stage2_crops_runner import _cut_ava_movie, _cut_meva_video

DEFAULT_SOURCES = Path("/content/stage2_cut_sources.json")
DEFAULT_CROPS_ROOT = Path("/content/crops")
DEFAULT_OUT_DIR = Path("/content/cut_out")
DEFAULT_WORK = Path("/tmp/stage2_cut_work")
DEFAULT_BUDGET_MIN = 270.0
CUT_SOURCES = ("ava", "meva")


def _cut_ava_worker(job: tuple[dict[str, Any], str, str]) -> tuple[str, int, list[dict[str, Any]]]:
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    movie, crops_dir_str, tmp_root_str = job
    vid = str(movie["video_id"])
    item_tmp = Path(tmp_root_str) / f"ava_{vid}"
    try:
        written, failed = _cut_ava_movie(movie, Path(crops_dir_str), item_tmp)
        return vid, written, failed
    finally:
        shutil.rmtree(item_tmp, ignore_errors=True)


def _cut_meva_worker(job: tuple[dict[str, Any], str, str]) -> tuple[str, int, list[dict[str, Any]]]:
    import cv2
    import numpy as np
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    video, crops_dir_str, tmp_root_str = job
    vid = str(video["video_id"])
    trajs: dict[str, dict[int, Any]] = {"tr": {}, "va": {}}
    for tb in video.get("tubes", []):
        if "traj" in tb and tb["traj"] is not None:
            trajs[str(tb["part"])][int(tb["i"])] = np.asarray(tb["traj"], dtype=np.float32)
        else:
            trajs[str(tb["part"])][int(tb["i"])] = np.zeros((8, 8), dtype=np.float32)
    item_tmp = Path(tmp_root_str) / f"meva_{vid}"
    try:
        written, failed = _cut_meva_video(video, trajs, Path(crops_dir_str), item_tmp)
        return vid, written, failed
    finally:
        shutil.rmtree(item_tmp, ignore_errors=True)


def load_skip_sets(skip_list_path: Path | None) -> dict[str, set[str]]:
    """Load already-cut filename sets per source from a `--resume` skip JSON file."""
    out: dict[str, set[str]] = {s: set() for s in CUT_SOURCES}
    if skip_list_path is None or not skip_list_path.is_file():
        return out
    payload = json.loads(skip_list_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        for src in CUT_SOURCES:
            out[src] = {str(x) for x in payload.get(src, [])}
    elif isinstance(payload, list):
        for rel in payload:
            parts = str(rel).replace("\\", "/").split("/")
            if len(parts) == 2 and parts[0] in out:
                out[parts[0]].add(parts[1])
    return out


def _filter_pending_items(
    items: list[dict[str, Any]],
    crops_dir: Path,
    skip_names: set[str],
) -> tuple[list[dict[str, Any]], int, int]:
    """Strip already-cut tubes from each video/movie item; return `(pending_items, total_tubes, skipped_tubes)`."""
    pending: list[dict[str, Any]] = []
    total_tubes = 0
    skipped = 0
    for item in items:
        todo_tubes: list[dict[str, Any]] = []
        for tb in item.get("tubes", []):
            total_tubes += 1
            fn = crop_filename(str(tb["part"]), int(tb["i"]))
            if fn in skip_names or is_valid_webp(crops_dir / fn):
                skipped += 1
                continue
            todo_tubes.append(tb)
        if todo_tubes:
            pending.append({**item, "tubes": todo_tubes})
    return pending, total_tubes, skipped


def _run_source_pool(
    source: str,
    pending_items: list[dict[str, Any]],
    crops_dir: Path,
    tmp_root: Path,
    *,
    workers: int,
    t0: float,
    budget_min: float,
    hb: Heartbeat,
) -> tuple[int, list[dict[str, Any]], bool, int]:
    """Execute AVA or MEVA cutting in a CPU ProcessPoolExecutor with budget check and <=60s logging."""
    crops_dir.mkdir(parents=True, exist_ok=True)
    worker_fn = _cut_ava_worker if source == "ava" else _cut_meva_worker
    written, failed, done_items, stopped = 0, [], 0, False
    total_items = len(pending_items)
    if total_items == 0:
        return 0, [], False, 0

    last_log = time.monotonic()
    hb.set_status(f"cutting {source} (0/{total_items} videos)")
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        it = iter(pending_items)
        inflight: set[Future[tuple[str, int, list[dict[str, Any]]]]] = set()
        while True:
            while len(inflight) < workers and not stopped:
                elapsed_min = (time.monotonic() - t0) / 60.0
                if elapsed_min >= budget_min:
                    stopped = True
                    hb.log(f"[{source}] Budget reached ({elapsed_min:.1f}m >= {budget_min:.1f}m); draining {len(inflight)} active workers")
                    break
                nxt = next(it, None)
                if nxt is None:
                    break
                inflight.add(pool.submit(worker_fn, (nxt, str(crops_dir), str(tmp_root))))
            if not inflight:
                break
            done, inflight = wait(inflight, timeout=5.0, return_when=FIRST_COMPLETED)
            for fut in done:
                done_items += 1
                try:
                    _vid, w_cnt, fails = fut.result()
                    written += w_cnt
                    failed.extend(fails)
                except Exception as exc:  # noqa: BLE001
                    failed.append({"source": source, "error": f"worker_crash:{type(exc).__name__}: {exc}"})
            now = time.monotonic()
            hb.set_status(f"cutting {source} ({done_items}/{total_items} videos, cut={written})")
            if done_items == total_items or (now - last_log) >= 55.0 or (done and done_items % 10 == 0):
                last_log = now
                hb.log(
                    f"[{source}] videos={done_items}/{total_items} cut={written} "
                    f"failed={len(failed)} elapsed={(now - t0) / 60.0:.1f}m"
                )
    return written, failed, stopped, total_items - done_items


def run_cut_job(
    *,
    sources_path: Path = DEFAULT_SOURCES,
    crops_root: Path = DEFAULT_CROPS_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
    work_dir: Path = DEFAULT_WORK,
    budget_min: float = DEFAULT_BUDGET_MIN,
    workers: int = 0,
    skip_list_path: Path | None = None,
    max_part_bytes: int = MAX_PART_BYTES,
    selected_sources: tuple[str, ...] = CUT_SOURCES,
) -> dict[str, Any]:
    """Cut AVA and MEVA tubes into `crops_root/{ava,meva}`, write status files, and pack <=1 GB tar parts."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_root.mkdir(parents=True, exist_ok=True)
    tmp_root = work_dir / "decode_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    n_workers = workers if workers > 0 else max(1, os.cpu_count() or 2)
    sources = json.loads(sources_path.read_text(encoding="utf-8"))
    skip_sets = load_skip_sets(skip_list_path)

    per_source: dict[str, Any] = {}
    stopped_by_budget = False
    with Heartbeat("STAGE2-CUT") as hb:
        hb.log(
            f"Starting Stage-2 CPU cut | workers={n_workers} | budget={budget_min:.1f}m | "
            f"sources={list(selected_sources)} | ffmpeg={shutil.which('ffmpeg') or 'MISSING'}"
        )
        for src in selected_sources:
            if src not in CUT_SOURCES:
                raise ValueError(f"Unsupported cut source {src!r}; expected subset of {CUT_SOURCES}")
            src_dir = crops_root / src
            src_dir.mkdir(parents=True, exist_ok=True)
            items = list(sources.get(src, []))
            pending, total_tubes, skipped = _filter_pending_items(items, src_dir, skip_sets[src])
            pending_tubes = sum(len(it["tubes"]) for it in pending)
            hb.log(f"[{src}] total_tubes={total_tubes} skipped={skipped} pending_tubes={pending_tubes} videos={len(pending)}")
            if stopped_by_budget:
                written, failed, rem_vids = 0, [], len(pending)
            else:
                written, failed, stopped, rem_vids = _run_source_pool(
                    src, pending, src_dir, tmp_root,
                    workers=n_workers, t0=t0, budget_min=budget_min, hb=hb,
                )
                stopped_by_budget = stopped_by_budget or stopped

            (src_dir / "FAILED_CUTS.jsonl").write_text(
                "".join(json.dumps(f) + "\n" for f in failed), encoding="utf-8", newline="\n"
            )
            valid_local = sum(1 for p in src_dir.glob("*.webp") if is_valid_webp(p))
            done_total = skipped + valid_local
            src_status = {
                "source": src,
                "total_tubes": total_tubes,
                "skipped_resumed": skipped,
                "newly_written": written,
                "valid_in_session": valid_local,
                "failed": len(failed),
                "remaining_videos": rem_vids,
                "stopped_by_budget": stopped_by_budget,
                "complete": (not stopped_by_budget) and rem_vids == 0 and len(failed) == 0 and done_total >= total_tubes,
                "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
            }
            write_json_atomic(src_dir / "CUT_STATUS.json", src_status)
            per_source[src] = src_status

        hb.set_status("packing tar parts")
        entries: list[tuple[Path, str]] = []
        for src in selected_sources:
            src_dir = crops_root / src
            for p in sorted(src_dir.glob("*.webp")):
                if is_valid_webp(p):
                    entries.append((p, f"{src}/{p.name}"))
            for meta_fn in ("FAILED_CUTS.jsonl", "CUT_STATUS.json"):
                mp = src_dir / meta_fn
                if mp.is_file():
                    entries.append((mp, f"{src}/{meta_fn}"))

        hb.log(f"Packing {len(entries)} output files into <= {max_part_bytes / 1e9:.2f} GB tar parts...")
        manifest = pack_tar_parts(
            entries,
            out_dir,
            prefix="crops_ava_meva",
            max_part_bytes=max_part_bytes,
            manifest_name=PARTS_MANIFEST_NAME,
            extra_meta={"sources": list(selected_sources)},
        )
        overall = {
            "complete": all(st["complete"] for st in per_source.values()) and not stopped_by_budget,
            "stopped_by_budget": stopped_by_budget,
            "budget_min": budget_min,
            "workers": n_workers,
            "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
            "parts_count": len(manifest["parts"]),
            "total_packed_files": manifest["total_files"],
            "total_packed_bytes": manifest["total_bytes"],
            "by_source": per_source,
        }
        write_json_atomic(out_dir / "CUT_STATUS.json", overall)
        hb.log(
            f"Finished | complete={overall['complete']} stopped_by_budget={stopped_by_budget} "
            f"parts={overall['parts_count']} size={overall['total_packed_bytes'] / 1e6:.1f} MB "
            f"elapsed={overall['elapsed_min']:.1f}m"
        )
    shutil.rmtree(tmp_root, ignore_errors=True)
    return overall


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sources", type=Path, default=DEFAULT_SOURCES)
    ap.add_argument("--crops-root", type=Path, default=DEFAULT_CROPS_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--budget-min", type=float, default=DEFAULT_BUDGET_MIN)
    ap.add_argument("--workers", type=int, default=0, help="0 = auto (os.cpu_count())")
    ap.add_argument("--skip-list", type=Path, default=None)
    ap.add_argument("--max-part-bytes", type=int, default=MAX_PART_BYTES)
    ap.add_argument("--sources-filter", default="ava,meva", help="Comma-separated subset of ava,meva")
    args = ap.parse_args(argv)
    selected = tuple(s.strip() for s in args.sources_filter.split(",") if s.strip())
    run_cut_job(
        sources_path=args.sources,
        crops_root=args.crops_root,
        out_dir=args.out_dir,
        work_dir=args.work,
        budget_min=args.budget_min,
        workers=args.workers,
        skip_list_path=args.skip_list,
        max_part_bytes=args.max_part_bytes,
        selected_sources=selected,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
