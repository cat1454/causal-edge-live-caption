"""Kaggle 2x T4 (0 CU): storyboard strips + `coco_nearby` for the v6 AVA tube subset.

Strip-only pass: the tube features (tight/ctx/pose) already exist locally in `ava_v22_feats_unpacked`, so
this kernel runs no CLIP or ViTPose. Per movie it decodes 1-Hz frames from the CVDF S3 mirror (same decoder
as the v5 extractor), runs D-FINE-M only on the tube keyframes, and for each tube writes:

  - `{tube_id}.jpg`  : 448x448 2x2 green-box storyboard (same renderer as v5) into `ava_v6_strips_g{r}.zip`
  - one meta row     : `tube_id`, `video_id`, `person_id`, `ts8` (the 8 keyframes actually used, after the
                       v5 pad/subsample rule), `coco_nearby`, `img_wh`

The main process merges the per-GPU rows into `ava_v6_strip_meta.jsonl` and `AVA_V6_STRIPS_SUMMARY.json`.
Features are sliced locally from `ts8` afterwards, so strips and features always use the same steps.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

INPUT = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
PLAN_NAME = "ava_v6_strip_plan.json.gz"
CODE_PROBE = "ava_tube_strips.py"
MAX_MINUTES = 520  # graceful stop before the 12 h Kaggle cap
MIN_DECODED_FRAMES = 50
DET_BATCH = 16
MAX_GPUS = 2


def find_file(root: Path, name: str) -> Path | None:
    for dp, _dns, fns in os.walk(root, followlinks=True):
        if name in fns:
            return Path(dp) / name
    return None


def load_plan(path: Path) -> dict[str, Any]:
    """Read the plan as uploaded (`.json.gz`) or as Kaggle stores it (auto-decompressed `.json`)."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def tube_rows_for_movie(
    m: dict[str, Any],
    rgb_cache: dict[int, Any],
    dets_by_ts: dict[int, dict[str, Any]],
    zf: zipfile.ZipFile,
) -> tuple[list[dict[str, Any]], int]:
    """Render strips for one movie's tubes; returns (meta rows, skipped tube count)."""
    from online_lvc_pt.ava_tube_strips import coco_nearby, render_strip, select_steps_8

    rows: list[dict[str, Any]] = []
    skipped = 0
    for tb in m["tubes"]:
        valid = [(int(t), bn) for t, bn in zip(tb["ts_list"], tb["boxes_norm"], strict=True) if int(t) in rgb_cache]
        steps = select_steps_8(valid)
        if not steps:
            skipped += 1
            continue
        h0, w0 = rgb_cache[steps[0][0]].shape[:2]
        boxes_px = [[bn[0] * w0, bn[1] * h0, bn[2] * w0, bn[3] * h0] for _, bn in steps]
        jpg = render_strip([rgb_cache[t] for t, _ in steps], boxes_px)
        if not jpg:
            skipped += 1
            continue
        zf.writestr(f"{tb['tube_id']}.jpg", jpg)
        rows.append(
            {
                "tube_id": tb["tube_id"],
                "video_id": m["video_id"],
                "person_id": tb["person_id"],
                "ts8": [t for t, _ in steps],
                "coco_nearby": coco_nearby([dets_by_ts.get(t) for t, _ in steps], boxes_px),
                "img_wh": [int(w0), int(h0)],
            }
        )
    return rows, skipped


def run_worker(plan_path: Path, code_root: Path, gpu_rank: int, num_gpus: int) -> None:
    sys.path.insert(0, str(code_root))
    import cv2
    import numpy as np
    import torch

    from online_lvc_pt.infra.detector_dfine import FrozenDFinePersonDetector
    from scripts.extract_pt_ava_v22_kaggle import WORK, decode_ava_1hz_frames, log

    movies = load_plan(plan_path)["movies"][gpu_rank::num_gpus]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    detector = FrozenDFinePersonDetector.from_pretrained(device=device, dtype=dtype, verify=True)

    meta: list[dict[str, Any]] = []
    done, errs, skipped_total = [], [], 0
    t0 = time.monotonic()
    tmp_root = WORK / f"v6_frames_g{gpu_rank}"
    with zipfile.ZipFile(WORKING / f"ava_v6_strips_g{gpu_rank}.zip", "w", compression=zipfile.ZIP_STORED) as zf:
        for mi, m in enumerate(movies, start=1):
            if (time.monotonic() - t0) / 60.0 >= MAX_MINUTES:
                log(f"[G{gpu_rank}] watchdog stop at {mi - 1}/{len(movies)} movies")
                break
            vid = m["video_id"]
            fdir = tmp_root / vid
            try:
                fmap = decode_ava_1hz_frames(m["s3_file"], fdir)
                if len(fmap) < MIN_DECODED_FRAMES:
                    log(f"[G{gpu_rank} SKIP] {vid} decoded={len(fmap)}")
                    errs.append(vid)
                    continue
                need = sorted({int(t) for tb in m["tubes"] for t in tb["ts_list"] if int(t) in fmap})
                rgb_cache = {}
                for t in need:
                    bgr = cv2.imread(str(fmap[t]))
                    if bgr is not None:
                        rgb_cache[t] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                ts_ok = sorted(rgb_cache)
                dets_by_ts: dict[int, dict[str, Any]] = {}
                for s in range(0, len(ts_ok), DET_BATCH):
                    bts = ts_ok[s : s + DET_BATCH]
                    dets = detector.detect_persons_and_objects(np.stack([rgb_cache[t] for t in bts], axis=0))
                    dets_by_ts.update(zip(bts, dets, strict=True))
                rows, skipped = tube_rows_for_movie(m, rgb_cache, dets_by_ts, zf)
                meta.extend(rows)
                skipped_total += skipped
                done.append(vid)
                if mi <= 2 or mi % 10 == 0 or mi == len(movies):
                    el = (time.monotonic() - t0) / 60.0
                    log(f"[G{gpu_rank}] {mi}/{len(movies)} {vid} tubes={len(meta)} skip={skipped_total} el={el:.1f}m eta={el / mi * (len(movies) - mi):.1f}m")
            except Exception as exc:  # noqa: BLE001 - one bad movie must not kill the shard; it is listed in stats
                log(f"[G{gpu_rank} ERR] {vid}: {exc!r}")
                errs.append(vid)
            finally:
                shutil.rmtree(fdir, ignore_errors=True)
                if device == "cuda":
                    torch.cuda.empty_cache()

    (WORKING / f"ava_v6_meta_g{gpu_rank}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in meta), encoding="utf-8")
    stat = {
        "gpu_rank": gpu_rank,
        "planned_movies": len(movies),
        "done_movies": len(done),
        "err_movies": len(errs),
        "err_list": errs,
        "not_reached": [m["video_id"] for m in movies[len(done) + len(errs) :]],
        "tubes": len(meta),
        "skipped_tubes": skipped_total,
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
    }
    (WORKING / f"ava_v6_stat_g{gpu_rank}.json").write_text(json.dumps(stat, indent=2), encoding="utf-8")


def merge_outputs(n_gpus: int, plan: dict[str, Any], elapsed_min: float) -> dict[str, Any]:
    stats, rows = [], []
    for r in range(n_gpus):
        sp, mp = WORKING / f"ava_v6_stat_g{r}.json", WORKING / f"ava_v6_meta_g{r}.jsonl"
        if sp.exists():
            stats.append(json.loads(sp.read_text(encoding="utf-8")))
        if mp.exists():
            rows.extend(json.loads(ln) for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip())
            mp.unlink()
    (WORKING / "ava_v6_strip_meta.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return {
        "planned_movies": plan["n_movies"],
        "planned_tubes": plan["n_tubes"],
        "done_movies": sum(s["done_movies"] for s in stats),
        "err_movies": sum(s["err_movies"] for s in stats),
        "tubes": len(rows),
        "skipped_tubes": sum(s["skipped_tubes"] for s in stats),
        "elapsed_min": round(elapsed_min, 2),
        "workers": stats,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--gpu-rank", type=int, default=0)
    ap.add_argument("--num-gpus", type=int, default=1)
    ap.add_argument("--plan", type=Path, default=None)
    ap.add_argument("--code-root", type=Path, default=None)
    args = ap.parse_args()

    if args.worker:
        if args.plan is None or args.code_root is None:
            raise ValueError("--worker needs --plan and --code-root")
        run_worker(args.plan, args.code_root, args.gpu_rank, args.num_gpus)
        return 0

    t0 = time.monotonic()
    plan_path = find_file(INPUT, PLAN_NAME) or find_file(INPUT, PLAN_NAME.removesuffix(".gz"))
    probe = find_file(INPUT, CODE_PROBE)
    if plan_path is None:
        raise FileNotFoundError(f"missing {PLAN_NAME} (or its decompressed .json) under {INPUT}")
    if probe is None:
        raise FileNotFoundError(f"missing {CODE_PROBE} under {INPUT}")
    code_root = probe.parents[1]
    sys.path.insert(0, str(code_root))
    from scripts.extract_pt_ava_v22_kaggle import WORK, ensure_deps, gpu_count, log

    WORK.mkdir(parents=True, exist_ok=True)
    ensure_deps()
    n_gpus = min(MAX_GPUS, gpu_count())
    log(f"[AVA-V6 STRIPS] {n_gpus} GPUs | plan={plan_path} | code_root={code_root}")
    procs = []
    for r in range(n_gpus):
        cmd = [sys.executable, __file__, "--worker", "--gpu-rank", str(r), "--num-gpus", str(n_gpus), "--plan", str(plan_path), "--code-root", str(code_root)]
        procs.append(subprocess.Popen(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(r)}))
    rcs = [p.wait() for p in procs]
    summary = merge_outputs(n_gpus, load_plan(plan_path), (time.monotonic() - t0) / 60.0)
    summary["worker_rcs"] = rcs
    (WORKING / "AVA_V6_STRIPS_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"[AVA-V6 STRIPS DONE] {json.dumps({k: v for k, v in summary.items() if k != 'workers'})}")
    if any(rc != 0 for rc in rcs):
        raise RuntimeError(f"worker failure: rcs={rcs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
