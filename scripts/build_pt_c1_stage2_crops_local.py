"""Local CPU probe and local/Charades recutter for Stage 2 person crops (never uses GPU).

  CUDA_VISIBLE_DEVICES=-1 python -m scripts.build_pt_c1_stage2_crops_local --probe 16
  CUDA_VISIBLE_DEVICES=-1 python -m scripts.build_pt_c1_stage2_crops_local --local
  CUDA_VISIBLE_DEVICES=-1 python -m scripts.build_pt_c1_stage2_crops_local --source local --out D:/datasets/c1_stage2_crops
  CUDA_VISIBLE_DEVICES=-1 python -m scripts.build_pt_c1_stage2_crops_local --source charades --out D:/datasets/c1_stage2_crops
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from online_lvc_pt.c1_crop_recut import (
    STEPS,
    charades_frame_indices,
    crop_filename,
    decode_webp_rgb,
    encode_webp_lossless,
    load_stored_raw_features,
    load_tr_va_rows,
    local_frame_indices,
    pack_tiles,
    render_tube_tiles,
    save_tube_webp,
    step_cosine,
    summarize_cosines,
    tiles_to_clip_tensor,
    traj_to_boxes,
    unpack_tiles,
)
from online_lvc_pt.c1_stage2_colab import CROPS_ROOT, is_valid_webp, write_json_atomic
from online_lvc_pt.scene_sources import ROOT, read_jsonl

INDEX_PATH = ROOT / "output/pt_c1_h2_scene/index.jsonl"
V5_CACHE = ROOT / "output/pt_n4_v5/models/n4_v5_packed_cache.npz"
CHARADES_ZIP = ROOT / "data/charades_sta/Charades_v1_480.zip"
CHARADES_VIDEOS_DIR = Path("D:/datasets/charades_transitions/video")
CHARADES_MANIFEST = ROOT / "output/pt_n4_v3/charades_v3_manifest.jsonl"
LOCAL_MANIFEST = ROOT / "output/pt_n4_v2/tubes_manifest_v2.jsonl"
OUT_DIR = ROOT / "output/pt_c1_stage2_crops"
LOCAL_OUT = OUT_DIR / "local"
SEEK_GAP = 24
WORKERS = 4
JPEG_H2_QUALITY = 82
VIDEO_EXTS = (".mp4", ".avi", ".mkv", ".webm", ".mov")


def read_charades_frames(video_path: Path, start_sec: float, end_sec: float) -> list[np.ndarray]:
    """Read 8 RGB frames using the exact v3 Charades extractor frame indices and seek/grab loop."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fids = charades_frame_indices(start_sec, end_sec, fps, total, steps=STEPS)
        frames: list[np.ndarray] = []
        cursor = -1
        last: np.ndarray | None = None
        for fid in fids:
            if fid == cursor and last is not None:
                frames.append(last)
                continue
            if cursor < 0 or fid - cursor > SEEK_GAP:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            else:
                for _ in range(fid - cursor - 1):
                    cap.grab()
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise ValueError(f"{video_path.name}: failed reading frame {fid}")
            cursor = fid
            last = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(last)
        return frames
    finally:
        cap.release()


def read_local_frames(video_path: Path, start_sec: float, end_sec: float, sample_fps: float = 2.0) -> list[np.ndarray]:
    """Read 8 RGB frames sequentially matching `extract_pt_n4_v2_leakfree_tubes.py`."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        want = local_frame_indices(start_sec, end_sec, fps, sample_fps=sample_fps, steps=STEPS)
        need = set(want)
        got: dict[int, np.ndarray] = {}
        idx, max_w = 0, max(want)
        while idx <= max_w and cap.grab():
            if idx in need:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    got[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            idx += 1
        if any(w not in got for w in want):
            missing = [w for w in want if w not in got]
            raise ValueError(f"{video_path.name}: missing frames {missing}")
        return [got[w] for w in want]
    finally:
        cap.release()


def _resolve_local_video_map() -> dict[str, tuple[Path, float, float]]:
    """Map local `tube_id` -> `(video_path, start_sec, end_sec)` via leak-free source discovery."""
    from scripts.build_pt_c1_h2_scene_inputs import local_video
    from scripts.extract_pt_n4_v2_leakfree_tubes import discover_n4_v2_leakfree_sources

    sources = discover_n4_v2_leakfree_sources()
    out: dict[str, tuple[Path, float, float]] = {}
    for row in read_jsonl(LOCAL_MANIFEST):
        if row.get("split") == "locked_test":
            continue
        out[str(row["tube_id"])] = (local_video(row, sources), float(row["start_sec"]), float(row["end_sec"]))
    return out


def _select_spread(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Deterministically pick up to `count` rows evenly spread across `rows`."""
    if count <= 0 or len(rows) <= count:
        return list(rows)
    idxs = np.linspace(0, len(rows) - 1, count).round().astype(int).tolist()
    return [rows[k] for k in idxs]


def _encode_tiles_cpu(enc: Any, tight: np.ndarray, ctx: np.ndarray, chunk: int = 8) -> tuple[np.ndarray, np.ndarray]:
    import torch

    pix = tiles_to_clip_tensor(np.concatenate([tight, ctx], axis=0), device="cpu")
    parts = []
    with torch.no_grad():
        for s in range(0, len(pix), chunk):
            parts.append(enc.encode(pix[s : s + chunk])["cls"].float().cpu().numpy())
    cls = np.concatenate(parts, axis=0)
    return cls[: len(tight)], cls[len(tight) :]


def _jpeg_roundtrip_tiles(tight: np.ndarray, ctx: np.ndarray, quality: int = JPEG_H2_QUALITY) -> tuple[np.ndarray, np.ndarray]:
    grid = pack_tiles(tight, ctx)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    bgr = cv2.imdecode(np.frombuffer(buf.tobytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    return unpack_tiles(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _collect_probe_tiles(
    loc_rows: list[dict[str, Any]],
    ch_rows: list[dict[str, Any]],
    stored: dict[str, dict[str, np.ndarray]],
) -> list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Decode videos and round-trip tiles through WebP/JPEG before touching CLIP on CPU."""
    local_map = _resolve_local_video_map()
    ch_man = {r["tube_id"]: r for r in read_jsonl(CHARADES_MANIFEST)}
    collected: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def _pack_item(r: dict[str, Any], frames: list[np.ndarray]) -> None:
        h0, w0 = frames[0].shape[:2]
        boxes = traj_to_boxes(stored[r["part"]]["traj"][int(r["i"])], w0, h0)
        tight, ctx = render_tube_tiles(frames, boxes)
        rt_t, rt_c = unpack_tiles(decode_webp_rgb(encode_webp_lossless(pack_tiles(tight, ctx))))
        jt, jc = _jpeg_roundtrip_tiles(tight, ctx)
        collected.append((r, rt_t, rt_c, jt, jc))

    for r in loc_rows:
        _pack_item(r, read_local_frames(*local_map[r["tube_id"]]))
    with zipfile.ZipFile(CHARADES_ZIP) as zf, tempfile.TemporaryDirectory() as td:
        zmap = {Path(n).name: n for n in zf.namelist()}
        for r in ch_rows:
            mr = ch_man[r["tube_id"]]
            vp = Path(td) / mr["video_id"]
            if not vp.is_file():
                vp.write_bytes(zf.read(zmap[mr["video_id"]]))
            _pack_item(r, read_charades_frames(vp, float(mr["start_sec"]), float(mr["end_sec"])))
    return collected


def run_probe(n_per_source: int, out_json: Path = OUT_DIR / "PROBE_REPORT.json") -> dict[str, Any]:
    """CPU-only CLIP-L/14 probe on N local and N Charades tubes against stored raw features."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if os.name == "nt":
        os.environ.setdefault("MKL_ENABLE_INSTRUCTIONS", "SSE4_2")
    import torch

    from online_lvc_pt.infra.clip_encoder import FrozenClipImageEncoder

    rows = load_tr_va_rows(INDEX_PATH)
    stored = load_stored_raw_features(V5_CACHE)
    loc_rows = _select_spread([r for r in rows if r["source"] == "local"], n_per_source)
    ch_rows = _select_spread([r for r in rows if r["source"] == "charades"], n_per_source)
    collected = _collect_probe_tiles(loc_rows, ch_rows, stored)

    enc = FrozenClipImageEncoder.from_pretrained(device="cpu", dtype=torch.float32, verify=True)
    t_cos, c_cos, jpeg_t, jpeg_c, details = {}, {}, {}, {}, []
    for k, (r, rt_t, rt_c, jt, jc) in enumerate(collected, 1):
        part, idx, tid = r["part"], int(r["i"]), r["tube_id"]
        st_t, st_c = stored[part]["tight"][idx], stored[part]["ctx"][idx]
        et, ec = _encode_tiles_cpu(enc, rt_t, rt_c)
        jet, jec = _encode_tiles_cpu(enc, jt, jc)
        ct, cc = step_cosine(et, st_t), step_cosine(ec, st_c)
        t_cos[(part, idx)], c_cos[(part, idx)] = ct, cc
        jpeg_t[(part, idx)], jpeg_c[(part, idx)] = step_cosine(jet, st_t), step_cosine(jec, st_c)
        details.append({"source": r["source"], "part": part, "i": idx, "tube_id": tid,
                        "tight": [round(float(x), 5) for x in ct], "ctx": [round(float(x), 5) for x in cc]})
        jmed = float(np.median(jpeg_t[(part, idx)]))
        print(f"[probe {k}/{len(collected)}] {r['source']} {tid} tight_med={np.median(ct):.4f} jpeg_med={jmed:.4f}", flush=True)

    report = {
        "n_per_source": n_per_source,
        "lossless_webp": summarize_cosines(loc_rows + ch_rows, t_cos, c_cos),
        "jpeg_q82_comparison": summarize_cosines(loc_rows + ch_rows, jpeg_t, jpeg_c),
        "per_tube": details,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    _print_probe_table(report)
    return report


def _print_probe_table(report: dict[str, Any]) -> None:
    print("mode          | source   | tubes | tight_med | tight_p5 | ctx_med | ctx_p5 | <0.95")
    for mode_key in ("lossless_webp", "jpeg_q82_comparison"):
        for src, st in sorted(report[mode_key]["by_source"].items()):
            print(
                f"{mode_key:13s} | {src:8s} | {st['tubes']:5d} | "
                f"{st['tight_median']:9.5f} | {st['tight_p5']:8.5f} | "
                f"{st['ctx_median']:7.5f} | {st['ctx_p5']:6.5f} | {st['tight_share_below_095']:.4f}"
            )


def _cut_local_video_worker(job: tuple[str, list[dict[str, Any]], str]) -> tuple[int, list[dict[str, Any]]]:
    """Decode one local video once sequentially and write all pending tube WebPs for it."""
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    video_str, tubes, out_dir_str = job
    out_dir = Path(out_dir_str)
    failed: list[dict[str, Any]] = []
    written = 0
    cap = cv2.VideoCapture(video_str)
    if not cap.isOpened():
        for tb in tubes:
            failed.append({"part": tb["part"], "i": tb["i"], "tube_id": tb["tube_id"], "error": f"open_failed:{video_str}"})
        return 0, failed
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        wants = {tb["key"]: local_frame_indices(tb["start_sec"], tb["end_sec"], fps) for tb in tubes}
        need = {fid for w in wants.values() for fid in w}
        max_w = max(need)
        got: dict[int, np.ndarray] = {}
        idx = 0
        while idx <= max_w and cap.grab():
            if idx in need:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    got[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()

    for tb in tubes:
        try:
            w = wants[tb["key"]]
            if any(fid not in got for fid in w):
                raise ValueError(f"missing frames {[fid for fid in w if fid not in got]}")
            frames = [got[fid] for fid in w]
            h0, w0 = frames[0].shape[:2]
            boxes = traj_to_boxes(np.asarray(tb["traj"], dtype=np.float32), w0, h0)
            tight, ctx = render_tube_tiles(frames, boxes)
            save_tube_webp(out_dir / crop_filename(tb["part"], tb["i"]), tight, ctx)
            written += 1
        except Exception as exc:  # noqa: BLE001
            failed.append({"part": tb["part"], "i": tb["i"], "tube_id": tb["tube_id"], "error": f"{type(exc).__name__}: {exc}"})
    return written, failed


def run_local_cut(out_dir: Path = LOCAL_OUT, workers: int = WORKERS) -> dict[str, Any]:
    """Cut all 365 local tr/va tubes into `out_dir` (resumable, process pool, writes `FAILED.jsonl`)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for r in load_tr_va_rows(INDEX_PATH) if r["source"] == "local"]
    stored, local_map = load_stored_raw_features(V5_CACHE), _resolve_local_video_map()
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped, failed_all = 0, []
    for r in rows:
        part, idx, tid = r["part"], int(r["i"]), r["tube_id"]
        dst = out_dir / crop_filename(part, idx)
        if dst.is_file() and dst.stat().st_size > 0:
            skipped += 1
            continue
        if tid not in local_map:
            failed_all.append({"part": part, "i": idx, "tube_id": tid, "error": "video_not_found"})
            continue
        vp, s_sec, e_sec = local_map[tid]
        by_video[str(vp)].append({"key": f"{part}_{idx}", "part": part, "i": idx, "tube_id": tid,
                                  "start_sec": s_sec, "end_sec": e_sec, "traj": stored[part]["traj"][idx].tolist()})
    jobs = [(vp, tbs, str(out_dir)) for vp, tbs in sorted(by_video.items())]
    written = 0
    if jobs:
        with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
            for w_cnt, fails in pool.map(_cut_local_video_worker, jobs):
                written += w_cnt
                failed_all.extend(fails)
    (out_dir / "FAILED.jsonl").write_text("".join(json.dumps(f) + "\n" for f in failed_all), encoding="utf-8", newline="\n")
    summary = {"total_local_rows": len(rows), "skipped_existing": skipped, "newly_written": written,
               "failed": len(failed_all), "elapsed_sec": round(time.monotonic() - t0, 2)}
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def _load_tr_va_trajs(cache_path: Path) -> dict[str, np.ndarray]:
    """Read only `tr_tr` and `va_tr` trajectories from packed v5 cache (never reads `te_*`)."""
    with np.load(cache_path, allow_pickle=False) as z:
        return {"tr": z["tr_tr"].astype(np.float32), "va": z["va_tr"].astype(np.float32)}


def _index_video_dir(videos_dir: Path) -> dict[str, Path]:
    """Map exact filename and stem -> Path for video files under `videos_dir`."""
    out: dict[str, Path] = {}
    if not videos_dir.is_dir():
        return out
    for dp, _dns, fns in os.walk(videos_dir, followlinks=True):
        for fn in fns:
            p = Path(dp) / fn
            if p.suffix.lower() in VIDEO_EXTS:
                out[p.name] = p
                out.setdefault(p.stem, p)
    return out


def _cut_charades_video_worker(
    job: tuple[str, str, list[dict[str, Any]], str],
) -> tuple[int, list[dict[str, Any]]]:
    """Cut all pending Charades tubes for one video on CPU using `read_charades_frames` and trajectory boxes."""
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    video_str, video_id, tubes, out_dir_str = job
    out_dir, vp = Path(out_dir_str), Path(video_str)
    written, failed = 0, []
    for tb in tubes:
        try:
            frames = read_charades_frames(vp, float(tb["start_sec"]), float(tb["end_sec"]))
            h0, w0 = frames[0].shape[:2]
            boxes = traj_to_boxes(np.asarray(tb["traj"], dtype=np.float32), w0, h0)
            tight, ctx = render_tube_tiles(frames, boxes)
            save_tube_webp(out_dir / crop_filename(tb["part"], int(tb["i"])), tight, ctx)
            written += 1
        except Exception as exc:  # noqa: BLE001
            failed.append({
                "source": "charades",
                "part": tb["part"],
                "i": int(tb["i"]),
                "tube_id": tb["tube_id"],
                "video_id": video_id,
                "error": f"{type(exc).__name__}: {exc}",
            })
    return written, failed


def _copy_webp_worker(job: tuple[str, str, dict[str, Any]]) -> tuple[int, list[dict[str, Any]]]:
    """Atomically copy one existing valid WebP tile to destination."""
    src_str, dst_str, row = job
    src, dst = Path(src_str), Path(dst_str)
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        return 1, []
    except Exception as exc:  # noqa: BLE001
        return 0, [{
            "source": "local",
            "part": row["part"],
            "i": int(row["i"]),
            "tube_id": row["tube_id"],
            "error": f"{type(exc).__name__}: {exc}",
        }]


def run_charades_cut(
    *,
    out_root: Path = CROPS_ROOT,
    videos_dir: Path = CHARADES_VIDEOS_DIR,
    workers: int = WORKERS,
    index_path: Path = INDEX_PATH,
    cache_path: Path = V5_CACHE,
    charades_manifest: Path = CHARADES_MANIFEST,
) -> dict[str, Any]:
    """Cut all tr/va Charades tubes from `videos_dir` into `out_root/charades` (resumable CPU pool)."""
    t0 = time.monotonic()
    src_dir = Path(out_root) / "charades"
    src_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for r in load_tr_va_rows(index_path) if r["source"] == "charades"]
    trajs = _load_tr_va_trajs(cache_path)
    ch_map = {str(r["tube_id"]): r for r in read_jsonl(charades_manifest) if r.get("split") != "locked_test"}
    vid_map = _index_video_dir(videos_dir)

    by_video: dict[str, tuple[Path, list[dict[str, Any]]]] = {}
    skipped, failed_all = 0, []
    for r in rows:
        part, idx, tid = str(r["part"]), int(r["i"]), str(r["tube_id"])
        dst = src_dir / crop_filename(part, idx)
        if is_valid_webp(dst):
            skipped += 1
            continue
        mr = ch_map.get(tid)
        if mr is None:
            failed_all.append({"source": "charades", "part": part, "i": idx, "tube_id": tid, "error": "missing_manifest_row"})
            continue
        vid_id = str(mr["video_id"])
        vp = vid_map.get(vid_id) or vid_map.get(Path(vid_id).stem)
        if vp is None:
            failed_all.append({
                "source": "charades", "part": part, "i": idx, "tube_id": tid, "video_id": vid_id,
                "error": f"missing_video:{vid_id}",
            })
            continue
        _, tlist = by_video.setdefault(vid_id, (vp, []))
        tlist.append({
            "part": part, "i": idx, "tube_id": tid,
            "start_sec": float(mr["start_sec"]), "end_sec": float(mr["end_sec"]),
            "traj": trajs[part][idx].tolist(),
        })

    jobs = [(str(vp), vid_id, tbs, str(src_dir)) for vid_id, (vp, tbs) in sorted(by_video.items())]
    written, last_log = 0, time.monotonic()
    if jobs:
        with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
            for k, (w_cnt, fails) in enumerate(pool.map(_cut_charades_video_worker, jobs), 1):
                written += w_cnt
                failed_all.extend(fails)
                now = time.monotonic()
                if k == len(jobs) or k % 100 == 0 or (now - last_log) >= 60.0:
                    last_log = now
                    print(
                        f"[charades] videos={k}/{len(jobs)} written={written} skipped={skipped} "
                        f"failed={len(failed_all)} elapsed={(now - t0) / 60.0:.1f}m",
                        flush=True,
                    )

    (src_dir / "FAILED_CUTS.jsonl").write_text(
        "".join(json.dumps(f) + "\n" for f in failed_all), encoding="utf-8", newline="\n"
    )
    valid_on_disk = sum(1 for r in rows if is_valid_webp(src_dir / crop_filename(str(r["part"]), int(r["i"]))))
    status = {
        "source": "charades",
        "out_dir": str(src_dir),
        "total_rows": len(rows),
        "skipped_existing": skipped,
        "newly_written": written,
        "valid_on_disk": valid_on_disk,
        "failed": len(failed_all),
        "complete": valid_on_disk == len(rows) and len(failed_all) == 0,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    write_json_atomic(src_dir / "CUT_STATUS.json", status)
    print(json.dumps(status, indent=2), flush=True)
    return status


def run_local_source_sync(
    *,
    out_root: Path = CROPS_ROOT,
    local_src: Path = LOCAL_OUT,
    workers: int = WORKERS,
    index_path: Path = INDEX_PATH,
    cache_path: Path = V5_CACHE,
) -> dict[str, Any]:
    """Copy or recut all tr/va local crops into `out_root/local` (resumable CPU pool)."""
    t0 = time.monotonic()
    src_dir = Path(out_root) / "local"
    src_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for r in load_tr_va_rows(index_path) if r["source"] == "local"]

    skipped, copied, recut_written = 0, 0, 0
    copy_jobs: list[tuple[str, str, dict[str, Any]]] = []
    need_cut: list[dict[str, Any]] = []
    failed_all: list[dict[str, Any]] = []

    for r in rows:
        part, idx = str(r["part"]), int(r["i"])
        fn = crop_filename(part, idx)
        dst = src_dir / fn
        if is_valid_webp(dst):
            skipped += 1
            continue
        existing = Path(local_src) / fn
        if is_valid_webp(existing):
            copy_jobs.append((str(existing), str(dst), r))
        else:
            need_cut.append(r)

    if copy_jobs:
        with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
            for w_cnt, fails in pool.map(_copy_webp_worker, copy_jobs):
                copied += w_cnt
                failed_all.extend(fails)

    if need_cut:
        trajs, local_map = _load_tr_va_trajs(cache_path), _resolve_local_video_map()
        by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in need_cut:
            part, idx, tid = str(r["part"]), int(r["i"]), str(r["tube_id"])
            if tid not in local_map:
                failed_all.append({"source": "local", "part": part, "i": idx, "tube_id": tid, "error": "video_not_found"})
                continue
            vp, s_sec, e_sec = local_map[tid]
            by_video[str(vp)].append({
                "key": f"{part}_{idx}", "part": part, "i": idx, "tube_id": tid,
                "start_sec": s_sec, "end_sec": e_sec, "traj": trajs[part][idx].tolist(),
            })
        cut_jobs = [(vp, tbs, str(src_dir)) for vp, tbs in sorted(by_video.items())]
        if cut_jobs:
            with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
                for w_cnt, fails in pool.map(_cut_local_video_worker, cut_jobs):
                    recut_written += w_cnt
                    failed_all.extend({"source": "local", **f} for f in fails)

    (src_dir / "FAILED_CUTS.jsonl").write_text(
        "".join(json.dumps(f) + "\n" for f in failed_all), encoding="utf-8", newline="\n"
    )
    valid_on_disk = sum(1 for r in rows if is_valid_webp(src_dir / crop_filename(str(r["part"]), int(r["i"]))))
    status = {
        "source": "local",
        "out_dir": str(src_dir),
        "total_rows": len(rows),
        "skipped_existing": skipped,
        "copied_existing": copied,
        "newly_written": recut_written,
        "valid_on_disk": valid_on_disk,
        "failed": len(failed_all),
        "complete": valid_on_disk == len(rows) and len(failed_all) == 0,
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    write_json_atomic(src_dir / "CUT_STATUS.json", status)
    print(json.dumps(status, indent=2), flush=True)
    return status


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", type=int, metavar="N", help="Run CPU CLIP probe on N local and N charades tubes")
    mode.add_argument("--local", action="store_true", help="Cut all 365 local tr/va tubes to lossless WebP")
    mode.add_argument("--source", choices=("charades", "local"), help="Cut Charades or sync/cut local crops into --out")
    ap.add_argument("--out", type=Path, default=CROPS_ROOT, help="CROPS_ROOT destination for --source")
    ap.add_argument("--charades-videos", type=Path, default=CHARADES_VIDEOS_DIR)
    ap.add_argument("--local-src", type=Path, default=LOCAL_OUT)
    ap.add_argument("--workers", type=int, default=WORKERS)
    args = ap.parse_args()
    if args.probe is not None:
        run_probe(args.probe)
    elif args.local:
        run_local_cut(workers=args.workers)
    elif args.source == "charades":
        run_charades_cut(out_root=args.out, videos_dir=args.charades_videos, workers=args.workers)
    else:
        run_local_source_sync(out_root=args.out, local_src=args.local_src, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
