"""Kaggle 2x T4 (internet on, 0 CU): recut Stage 2 person crops (AVA, MEVA, Charades) and CLIP-verify all tr/va tubes.

Unpacks the packaged dataset, verifies sha256, cuts lossless WebP 2x8 tiles into `crops/{part}_{i}.webp`
(resumable, 600-min watchdog), runs frozen CLIP-L/14 FP16 on every tr/va tube including shipped local crops,
writes `COSINE.npz`, `CROP_CHECK.json` and `STATUS.json`, and applies the CRITERIA_STAGE2.json crop gate.
Never trains. Locked-Test is never present or touched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MANIFEST, INDEX_REL, SOURCES_REL = "PACKAGE_MANIFEST.json", "data/index_tr_va.jsonl", "data/stage2_sources.json"
EXCLUDED_LOCAL_REL, LOCAL_CROPS_REL = "data/EXCLUDED_LOCAL.json", "local_crops"
CACHE_REL = "output/pt_n4_v5/models/n4_v5_packed_cache.npz"
TRANSFORMERS = "transformers==5.2.0"
WORK = Path("/kaggle/tmp/stage2_crops") if Path("/kaggle/tmp").is_dir() else Path("/tmp/stage2_crops")
OUT = Path("/kaggle/working/out")
WATCHDOG_MIN, CUT_WORKERS, TUBES_PER_BATCH = 600.0, 4, 8


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def unpack_and_verify(inputs: Path, work: Path) -> Path:
    """Copy the packaged dataset into `work` and verify sha256 of every file in `PACKAGE_MANIFEST.json`."""
    found = sorted(inputs.rglob(MANIFEST))
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one {MANIFEST} under {inputs}, found {len(found)}")
    shutil.copytree(found[0].parent, work, dirs_exist_ok=True)
    files = json.loads((work / MANIFEST).read_text(encoding="utf-8"))["sha256"]
    bad = [f for f, h in files.items() if not (work / f).is_file() or hashlib.sha256((work / f).read_bytes()).hexdigest() != h]
    if bad:
        raise RuntimeError(f"{len(bad)} package files failed sha256: {bad[:5]}")
    return work


def _fail_rec(src: str, tb: dict[str, Any], err: object) -> dict[str, Any]:
    return {"source": src, "part": tb["part"], "i": tb["i"], "tube_id": tb["tube_id"], "error": str(err)}


def _pending_tubes(tubes: list[dict[str, Any]], crops_dir: Path) -> list[dict[str, Any]]:
    from online_lvc_pt.c1_crop_recut import crop_filename

    return [tb for tb in tubes if not ((p := crops_dir / crop_filename(tb["part"], int(tb["i"]))).is_file() and p.stat().st_size > 0)]


def _cut_ava_movie(movie: dict[str, Any], crops_dir: Path, tmp_root: Path) -> tuple[int, list[dict[str, Any]]]:
    import cv2

    from online_lvc_pt import c1_crop_recut as cr
    from scripts.extract_pt_ava_v22_kaggle import decode_ava_1hz_frames

    todo = _pending_tubes(movie["tubes"], crops_dir)
    if not todo:
        return 0, []
    fdir = tmp_root / "ava" / str(movie["video_id"])
    written, failed = 0, []
    try:
        fmap = decode_ava_1hz_frames(str(movie["s3_file"]), fdir)
        rgb: dict[int, Any] = {}
        for ts in sorted({int(t) for tb in todo for t in tb["ts_8"]}):
            if (p := fmap.get(ts)) and p.is_file() and (bgr := cv2.imread(str(p))) is not None:
                rgb[ts] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for tb in todo:
            try:
                ts_8 = [int(t) for t in tb["ts_8"]]
                frames = [rgb[t] for t in ts_8]
                h0, w0 = frames[0].shape[:2]
                boxes = [[b[0] * w0, b[1] * h0, b[2] * w0, b[3] * h0] for b in tb["boxes_norm_8"]]
                cr.save_tube_webp(crops_dir / cr.crop_filename(tb["part"], int(tb["i"])), *cr.render_tube_tiles(frames, boxes))
                written += 1
            except Exception as exc:  # noqa: BLE001
                failed.append(_fail_rec("ava", tb, exc))
    except Exception as exc:  # noqa: BLE001
        failed.extend(_fail_rec("ava", tb, exc) for tb in todo)
    finally:
        shutil.rmtree(fdir, ignore_errors=True)
    return written, failed


def _read_meva_frames(vid_path: Path, need: set[int]) -> dict[int, Any]:
    import cv2

    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open MEVA video: {vid_path.name}")
    got, idx, max_fi = {}, 0, max(need)
    try:
        while idx <= max_fi and cap.grab():
            if idx in need:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    got[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()
    return got


def _cut_meva_video(video: dict[str, Any], trajs: dict[str, Any], crops_dir: Path, tmp_root: Path) -> tuple[int, list[dict[str, Any]]]:
    from online_lvc_pt import c1_crop_recut as cr
    from scripts.extract_and_label_pt_n4_v4_meva8b_kaggle import download_s3_video

    todo = _pending_tubes(video["tubes"], crops_dir)
    if not todo:
        return 0, []
    vid_dir = tmp_root / "meva"
    vid_dir.mkdir(parents=True, exist_ok=True)
    vid_path = vid_dir / f"{video['video_id']}.avi"
    written, failed = 0, []
    try:
        if not download_s3_video(str(video["s3_key"]), vid_path):
            raise RuntimeError(f"S3 download failed: {video['s3_key']}")
        got = _read_meva_frames(vid_path, {int(f) for tb in todo for f in tb["frames"]})
        for tb in todo:
            try:
                frames = [got[int(f)] for f in tb["frames"]]
                h0, w0 = frames[0].shape[:2]
                tr = trajs[tb["part"]][int(tb["i"])]
                ok_tr = float(tr[:, 2].min()) > 0 and float(tr[:, 3].min()) > 0
                boxes = cr.traj_to_boxes(tr, w0, h0) if ok_tr else tb["gt_frame_boxes"]
                cr.save_tube_webp(crops_dir / cr.crop_filename(tb["part"], int(tb["i"])), *cr.render_tube_tiles(frames, boxes))
                written += 1
            except Exception as exc:  # noqa: BLE001
                failed.append(_fail_rec("meva", tb, exc))
    except Exception as exc:  # noqa: BLE001
        failed.extend(_fail_rec("meva", tb, exc) for tb in todo)
    finally:
        vid_path.unlink(missing_ok=True)
    return written, failed


def _cut_charades_video(
    video: dict[str, Any], vid_map: dict[str, Path], trajs: dict[str, Any], crops_dir: Path
) -> tuple[int, list[dict[str, Any]]]:
    from online_lvc_pt import c1_crop_recut as cr
    from scripts.build_pt_c1_stage2_crops_local import read_charades_frames

    todo = _pending_tubes(video["tubes"], crops_dir)
    if not todo:
        return 0, []
    vp = vid_map.get(Path(str(video["video_id"])).stem)
    if vp is None:
        return 0, [_fail_rec("charades", tb, f"missing_mp4:{video['video_id']}") for tb in todo]
    written, failed = 0, []
    for tb in todo:
        try:
            frames = read_charades_frames(vp, float(tb["start_sec"]), float(tb["end_sec"]))
            h0, w0 = frames[0].shape[:2]
            boxes = cr.traj_to_boxes(trajs[tb["part"]][int(tb["i"])], w0, h0)
            cr.save_tube_webp(crops_dir / cr.crop_filename(tb["part"], int(tb["i"])), *cr.render_tube_tiles(frames, boxes))
            written += 1
        except Exception as exc:  # noqa: BLE001
            failed.append(_fail_rec("charades", tb, exc))
    return written, failed


def _run_pool_with_watchdog(
    label: str, items: list[dict[str, Any]], fn: Any, t0: float, watchdog_min: float, workers: int = CUT_WORKERS
) -> tuple[int, list[dict[str, Any]], bool]:
    written, failed, stopped = 0, [], False
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        it, inflight = iter(items), set()
        while True:
            while len(inflight) < workers and not stopped:
                if (time.monotonic() - t0) / 60.0 >= watchdog_min:
                    stopped = True
                    log(f"[{label}] Watchdog reached {watchdog_min:.0f}m; stopping new work")
                    break
                if (nxt := next(it, None)) is None:
                    break
                inflight.add(pool.submit(fn, nxt))
            if not inflight:
                break
            done = [f for f in inflight if f.done()]
            if not done:
                time.sleep(0.05)
                continue
            for fut in done:
                inflight.remove(fut)
                w_cnt, fails = fut.result()
                written += w_cnt
                failed.extend(fails)
    log(f"[{label}] cut={written} failed={len(failed)} stopped={stopped} elapsed={(time.monotonic()-t0)/60:.1f}m")
    return written, failed, stopped


def _is_exclude_local(work: Path) -> bool:
    mf = work / MANIFEST
    return bool(mf.is_file() and json.loads(mf.read_text(encoding="utf-8")).get("exclude_local")) or (work / EXCLUDED_LOCAL_REL).is_file()


def cut_all_remote_sources(work: Path, inputs: Path, crops_dir: Path, t0: float, watchdog_min: float) -> tuple[list[dict[str, Any]], bool]:
    """Copy shipped local crops (unless excluded) and cut Charades, MEVA, and AVA crops under a shared 600-min watchdog."""
    import cv2
    import numpy as np
    import torch

    from scripts.extract_and_label_pt_n4_v3_kaggle import index_charades_videos

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    crops_dir.mkdir(parents=True, exist_ok=True)
    if not _is_exclude_local(work) and (local_src := work / LOCAL_CROPS_REL).is_dir():
        for p in local_src.glob("*.webp"):
            if not ((dst := crops_dir / p.name).is_file() and dst.stat().st_size > 0):
                shutil.copy2(p, dst)
    with np.load(work / CACHE_REL, allow_pickle=False) as z:
        trajs = {"tr": z["tr_tr"].astype(np.float32), "va": z["va_tr"].astype(np.float32)}
    sources = json.loads((work / SOURCES_REL).read_text(encoding="utf-8"))
    vid_map = index_charades_videos(inputs)
    log(f"Indexed {len(vid_map)} Charades mp4s under {inputs}")
    all_failed, tmp_root = [], WORK / "decode_tmp"
    stages = [
        ("charades", sources["charades"], lambda v: _cut_charades_video(v, vid_map, trajs, crops_dir)),
        ("meva", sources["meva"], lambda v: _cut_meva_video(v, trajs, crops_dir, tmp_root)),
        ("ava", sources["ava"], lambda m: _cut_ava_movie(m, crops_dir, tmp_root)),
    ]
    stopped = False
    for name, items, fn in stages:
        if stopped:
            break
        _, fails, stopped = _run_pool_with_watchdog(name, items, fn, t0, watchdog_min)
        all_failed.extend(fails)
    return all_failed, stopped


def _flush_encode_batch(batch: list[tuple[str, int, Any, Any]], enc: Any, stored: dict[str, dict[str, Any]],
                        device: str, dtype: Any, out_lists: tuple[list[str], list[int], list[Any], list[Any]]) -> None:
    import numpy as np
    import torch

    from online_lvc_pt.c1_crop_recut import step_cosine, tiles_to_clip_tensor

    if not batch:
        return
    imgs = np.concatenate([np.concatenate([t, c], axis=0) for _, _, t, c in batch], axis=0)
    pix = tiles_to_clip_tensor(imgs, device=device).to(dtype=dtype)
    with torch.no_grad():
        cls = enc.encode(pix)["cls"].float().cpu().numpy().reshape(len(batch), 2, -1, 1024)
    parts_l, idxs_l, t_cos_l, c_cos_l = out_lists
    for (part, idx, _, _), vecs in zip(batch, cls, strict=True):
        parts_l.append(part)
        idxs_l.append(idx)
        t_cos_l.append(step_cosine(vecs[0], stored[part]["tight"][idx]))
        c_cos_l.append(step_cosine(vecs[1], stored[part]["ctx"][idx]))
    batch.clear()


def run_encode_shard(shard: int, num_shards: int, work: Path, out: Path, device: str) -> None:
    """Encode shard `shard::num_shards` of all tr/va WebP crops with frozen CLIP-L/14 and save step cosines."""
    import numpy as np
    import torch

    from online_lvc_pt import c1_crop_recut as cr
    from online_lvc_pt.infra.clip_encoder import FrozenClipImageEncoder

    rows = cr.load_tr_va_rows(work / INDEX_REL)[shard::num_shards]
    stored = cr.load_stored_raw_features(work / CACHE_REL)
    dtype = torch.float16 if device == "cuda" else torch.float32
    enc = FrozenClipImageEncoder.from_pretrained(device=device, dtype=dtype, verify=True)
    out_lists: tuple[list[str], list[int], list[Any], list[Any]] = ([], [], [], [])
    batch: list[tuple[str, int, Any, Any]] = []
    for row in rows:
        part, idx = str(row["part"]), int(row["i"])
        path = out / "crops" / cr.crop_filename(part, idx)
        if not (path.is_file() and path.stat().st_size > 0):
            continue
        try:
            tight, ctx = cr.load_tube_webp(path)
        except Exception as exc:  # noqa: BLE001
            log(f"[ENCODE-SHARD {shard}] bad webp {path.name}: {exc}")
            continue
        batch.append((part, idx, tight, ctx))
        if len(batch) >= TUBES_PER_BATCH:
            _flush_encode_batch(batch, enc, stored, device, dtype, out_lists)
    _flush_encode_batch(batch, enc, stored, device, dtype, out_lists)
    parts_l, idxs_l, t_cos_l, c_cos_l = out_lists
    np.savez(out / f"cosine_shard_{shard}.npz", parts=np.asarray(parts_l, dtype="<U2"), idxs=np.asarray(idxs_l, dtype=np.int32),
             tight=np.stack(t_cos_l, axis=0) if t_cos_l else np.zeros((0, 8), dtype=np.float32),
             ctx=np.stack(c_cos_l, axis=0) if c_cos_l else np.zeros((0, 8), dtype=np.float32))
    log(f"[ENCODE-SHARD {shard}] encoded {len(idxs_l)}/{len(rows)} tubes")


def merge_and_gate(
    rows: list[dict[str, Any]], tight_cos: dict[tuple[str, int], Any], ctx_cos: dict[tuple[str, int], Any],
    out: Path, extra_status: dict[str, Any] | None = None, *, exclude_local: bool = False,
) -> dict[str, Any]:
    """Write `COSINE.npz`, `CROP_CHECK.json`, and `STATUS.json`; apply CRITERIA_STAGE2.json crop gate."""
    import numpy as np

    from online_lvc_pt import c1_crop_recut as cr

    n_tr, n_va = sum(1 for r in rows if r["part"] == "tr"), sum(1 for r in rows if r["part"] == "va")
    arrays = {
        "tr_tight": np.full((n_tr, cr.STEPS), np.nan, dtype=np.float32), "tr_ctx": np.full((n_tr, cr.STEPS), np.nan, dtype=np.float32),
        "tr_ok": np.zeros((n_tr,), dtype=bool), "va_tight": np.full((n_va, cr.STEPS), np.nan, dtype=np.float32),
        "va_ctx": np.full((n_va, cr.STEPS), np.nan, dtype=np.float32), "va_ok": np.zeros((n_va,), dtype=bool),
    }
    for (part, idx), tc in tight_cos.items():
        arrays[f"{part}_tight"][idx], arrays[f"{part}_ctx"][idx], arrays[f"{part}_ok"][idx] = tc, ctx_cos[(part, idx)], True
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "COSINE.npz", **arrays)
    summary = cr.summarize_cosines(rows, tight_cos, ctx_cos)
    req_sources = tuple(s for s in cr.SOURCES if s != "local") if exclude_local else cr.SOURCES
    gate = cr.evaluate_crop_gate(summary, required_sources=req_sources)
    n_va_missing = int(n_va - arrays["va_ok"].sum())
    if n_va_missing:
        # Fixed-Val is never dropped (CRITERIA_STAGE2.json), so a missing va crop would enter eval as zeros.
        gate = {"decision": "STOP", "reasons": [*gate["reasons"], f"fixed_val_missing:{n_va_missing}"]}
    check = {**summary, "exclude_local": bool(exclude_local), "n_va_missing": n_va_missing, "gate": gate}
    (out / "CROP_CHECK.json").write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8", newline="\n")
    status = {
        "decision": gate["decision"], "reasons": gate["reasons"], "exclude_local": bool(exclude_local),
        "total_tubes": summary["total_tubes"], "total_ok": summary["total_ok"], "total_failed": summary["total_failed"],
        "total_dropped_tr_below_080": summary["total_dropped_tr_below_080"], **(extra_status or {}),
    }
    (out / "STATUS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8", newline="\n")
    return check


def _launch_encode_shards(work: Path, out: Path, n_gpus: int) -> tuple[dict[tuple[str, int], Any], dict[tuple[str, int], Any]]:
    import numpy as np

    n_enc = max(1, n_gpus)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONPATH": str(work)}
    procs = [
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--encode-shard", str(k), str(n_enc),
             "--work", str(work), "--out", str(out), "--device", "cuda" if n_gpus else "cpu"],
            cwd=work, env={**env, "CUDA_VISIBLE_DEVICES": str(k) if n_gpus else "-1"},
        )
        for k in range(n_enc)
    ]
    if any(rcs := [p.wait() for p in procs]):
        raise RuntimeError(f"CLIP encode shards failed: {rcs}")
    tight_cos, ctx_cos = {}, {}
    for k in range(n_enc):
        if not (sp := out / f"cosine_shard_{k}.npz").is_file():
            continue
        with np.load(sp, allow_pickle=False) as z:
            for p, i, tc, cc in zip(z["parts"], z["idxs"], z["tight"], z["ctx"], strict=True):
                tight_cos[(str(p), int(i))], ctx_cos[(str(p), int(i))] = tc.astype(np.float32), cc.astype(np.float32)
        sp.unlink(missing_ok=True)
    return tight_cos, ctx_cos


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--encode-shard", nargs=2, type=int, metavar=("K", "N"))
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--watchdog-min", type=float, default=WATCHDOG_MIN)
    args = ap.parse_args()
    if args.encode_shard:
        sys.path.insert(0, str(args.work))
        run_encode_shard(args.encode_shard[0], args.encode_shard[1], args.work, args.out, args.device)
        return 0
    t0 = time.monotonic()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", TRANSFORMERS], check=True)
    inputs = Path("/kaggle/input")
    work = unpack_and_verify(inputs, args.work)
    sys.path.insert(0, str(work))
    import torch

    from online_lvc_pt.c1_crop_recut import load_tr_va_rows

    n_gpus = torch.cuda.device_count()
    gpu_name = torch.cuda.get_device_name(0) if n_gpus else "cpu"
    exclude_local = _is_exclude_local(work)
    log(f"Unpacked & verified {work} | GPUs={n_gpus} ({gpu_name}) | exclude_local={exclude_local}")
    if exclude_local and (work / EXCLUDED_LOCAL_REL).is_file():
        args.out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(work / EXCLUDED_LOCAL_REL, args.out / "EXCLUDED_LOCAL.json")
    failed, stopped = cut_all_remote_sources(work, inputs, args.out / "crops", t0, args.watchdog_min)
    (args.out / "FAILED_CUTS.jsonl").write_text("".join(json.dumps(x) + "\n" for x in failed), encoding="utf-8", newline="\n")
    tight_cos, ctx_cos = _launch_encode_shards(work, args.out, n_gpus)
    check = merge_and_gate(
        load_tr_va_rows(work / INDEX_REL), tight_cos, ctx_cos, args.out, exclude_local=exclude_local,
        extra_status={"gpu": gpu_name, "n_gpus": n_gpus, "watchdog_stopped": stopped,
                      "elapsed_min": round((time.monotonic() - t0) / 60.0, 2)},
    )
    log(f"CROP GATE: {check['gate']['decision']} | reasons={check['gate']['reasons']}")
    return 0 if check["gate"]["decision"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
