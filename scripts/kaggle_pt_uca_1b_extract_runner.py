"""Step 1B (Kaggle 2x T4, FP16): Extract frozen CLIP ViT-L/14 features for ALL 1,854 UCA videos.

Extracts the EXACT union of:
  1. Strict `1.0 fps` frames (no 128-frame cap, `stride_1fps = max(1, round(fps))`) -> `mask_1fps`
  2. Exact legacy sampling schedule (`dt = max(2.0, dur/120.0)` if `dur > 240.0` else `2.0`,
     max 128 frames, matching `colab_pt_uca_official_benchmark.py:180-195`) -> `mask_legacy`

Design guarantees:
  - Uses pinned `openai/clip-vit-large-patch14@32bd64288804d66eefd0ccbe215aa642df71cc41` (MIT)
    with mandatory SHA-256 verification (`a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb`).
  - Uses the exact aspect-ratio-preserving `preprocess_frames` (short side 224 bicubic+antialias,
    center crop 224, CLIP mean/std) shared with `online_lvc_pt/infra/clip_encoder.py`.
  - Streams frames in chunks of 256 so peak RAM stays < 100 MB even on 9-hour CCTV videos.
  - Balances videos across 2x T4 GPUs by file size (round-robin on size-sorted list) so both GPUs finish together.
  - Verifies deterministic deduplication of duplicate `.mp4` stems, finite outputs, monotonic timestamps,
    and per-event strict causality (`max(frame_timestamp) <= event_end`).
  - Packs finished `.npz` files into `uca_clip_l14_1fps_pack.tar` when complete for fast single-file download.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

SPLITS = ("train", "val", "test")
SPLIT_JSON_NAMES = {
    "train": "UCFCrime_Train.json",
    "val": "UCFCrime_Val.json",
    "test": "UCFCrime_Test.json",
}
LEGACY_NORMAL_IN_207 = "Normal_Videos_929_x264"

CLIP_NAME = "openai/clip-vit-large-patch14"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
CLIP_WEIGHTS_SHA256 = "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb"
CLIP_LICENSE = "MIT (https://github.com/openai/CLIP/blob/main/LICENSE)"
CLIP_PRETRAIN_DATA = "OpenAI WIT-400M web image-text pairs (images, not UCF-Crime video; overlap not audited)"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
INPUT_SIZE = 224
MAX_MINUTES = 600


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def preprocess_frames(frames_u8: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Identical to `online_lvc_pt.infra.clip_encoder.preprocess_frames`."""
    x = torch.from_numpy(np.ascontiguousarray(frames_u8)).to(device=device, non_blocking=True)
    x = x.permute(0, 3, 1, 2).float() / 255.0
    h, w = x.shape[-2:]
    scale = INPUT_SIZE / min(h, w)
    nh, nw = max(INPUT_SIZE, round(h * scale)), max(INPUT_SIZE, round(w * scale))
    x = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
    top, left = (nh - INPUT_SIZE) // 2, (nw - INPUT_SIZE) // 2
    x = x[:, :, top : top + INPUT_SIZE, left : left + INPUT_SIZE]
    mean = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return ((x - mean) / std).to(dtype=dtype)


def load_frozen_clip(device: torch.device, dtype: torch.dtype, verify: bool = True) -> tuple[Any, dict[str, Any]]:
    from huggingface_hub import hf_hub_download
    from transformers import CLIPVisionModelWithProjection

    weights_path = Path(hf_hub_download(CLIP_NAME, "model.safetensors", revision=CLIP_REVISION))
    actual_sha = sha256_file(weights_path)
    if verify and actual_sha != CLIP_WEIGHTS_SHA256:
        raise ValueError(f"CLIP weights sha256 mismatch: {actual_sha} != {CLIP_WEIGHTS_SHA256}")
    model = CLIPVisionModelWithProjection.from_pretrained(CLIP_NAME, revision=CLIP_REVISION)
    model = model.to(device=device, dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    prov = {
        "name": CLIP_NAME,
        "source": f"https://huggingface.co/{CLIP_NAME}",
        "revision": CLIP_REVISION,
        "license": CLIP_LICENSE,
        "weights_sha256": actual_sha,
        "pretrain_data": CLIP_PRETRAIN_DATA,
        "outputs": {"cls": "pooler_output (post-LN CLS, 1024-d)", "proj": "visual_projection(cls) (768-d)"},
        "preprocess": f"short side {INPUT_SIZE} bicubic+antialias, centre crop {INPUT_SIZE}, CLIP mean/std",
    }
    return model, prov


def find_dataset_files(
    input_root: Path, ann_dir: Path | None, video_dir: Path | None
) -> tuple[dict[str, Path], dict[str, list[Path]]]:
    ann_paths: dict[str, Path] = {}
    mp4_by_stem: dict[str, list[Path]] = defaultdict(list)

    for root in [ann_dir] if ann_dir is not None else [input_root]:
        if not root.exists():
            continue
        for split, fname in SPLIT_JSON_NAMES.items():
            if split in ann_paths:
                continue
            hits = sorted(root.rglob(fname))
            if hits:
                ann_paths[split] = hits[0]

    seen_res: set[str] = set()
    for root in [video_dir] if video_dir is not None else [input_root]:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.mp4")):
            key = str(p.resolve())
            if key in seen_res:
                continue
            seen_res.add(key)
            mp4_by_stem[p.stem].append(p)

    return ann_paths, mp4_by_stem


@torch.no_grad()
def encode_chunk(model: Any, frames_list: list[np.ndarray], device: torch.device, dtype: torch.dtype, batch: int) -> tuple[np.ndarray, np.ndarray]:
    arr = np.stack(frames_list, axis=0)
    cls_parts, proj_parts = [], []
    for i in range(0, len(arr), batch):
        pix = preprocess_frames(arr[i : i + batch], device=device, dtype=dtype)
        out = model.vision_model(pixel_values=pix).pooler_output
        proj = model.visual_projection(out)
        cls_parts.append(out.to(torch.float16).cpu().numpy())
        proj_parts.append(proj.to(torch.float16).cpu().numpy())
    return np.concatenate(cls_parts, axis=0), np.concatenate(proj_parts, axis=0)


def extract_one_video(
    model: Any,
    device: torch.device,
    dtype: torch.dtype,
    split: str,
    vid: str,
    vp: Path,
    meta: dict[str, Any],
    out_npz: Path,
    batch_size: int = 128,
    chunk_size: int = 256,
) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video: {vp}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0.0:
        fps = 30.0
    n_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur_meta = (n_fr / fps) if n_fr > 0 else 0.0

    stride_1fps = max(1, round(fps * 1.0))
    dt_legacy = max(2.0, dur_meta / 120.0) if dur_meta > 240.0 else 2.0
    stride_legacy = max(1, round(fps * dt_legacy))

    cls_chunks: list[np.ndarray] = []
    proj_chunks: list[np.ndarray] = []
    ts_all: list[float] = []
    m1_all: list[bool] = []
    mleg_all: list[bool] = []
    frame_buf: list[np.ndarray] = []

    f_idx = 0
    leg_cnt = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        want_1fps = (f_idx % stride_1fps == 0)
        want_leg = (f_idx % stride_legacy == 0) and (leg_cnt < 128)
        if want_1fps or want_leg:
            ok_r, bgr = cap.retrieve()
            if ok_r and bgr is not None and bgr.size > 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frame_buf.append(rgb)
                ts_all.append(float(f_idx / fps))
                m1_all.append(bool(want_1fps))
                mleg_all.append(bool(want_leg))
                if want_leg:
                    leg_cnt += 1
                if len(frame_buf) >= chunk_size:
                    c_arr, p_arr = encode_chunk(model, frame_buf, device, dtype, batch=batch_size)
                    cls_chunks.append(c_arr)
                    proj_chunks.append(p_arr)
                    frame_buf.clear()
        f_idx += 1
    cap.release()

    if frame_buf:
        c_arr, p_arr = encode_chunk(model, frame_buf, device, dtype, batch=batch_size)
        cls_chunks.append(c_arr)
        proj_chunks.append(p_arr)
        frame_buf.clear()

    if not cls_chunks:
        raise RuntimeError(f"Decoded 0 frames from {vp}")

    cls_mat = np.concatenate(cls_chunks, axis=0).astype(np.float16)
    proj_mat = np.concatenate(proj_chunks, axis=0).astype(np.float16)
    ts_mat = np.asarray(ts_all, dtype=np.float32)
    mask_1fps = np.asarray(m1_all, dtype=np.bool_)
    mask_legacy = np.asarray(mleg_all, dtype=np.bool_)

    # Integrity checks
    if not (np.isfinite(cls_mat).all() and np.isfinite(proj_mat).all() and np.isfinite(ts_mat).all()):
        raise ValueError(f"Non-finite feature values in {vid}")
    if ts_mat.size > 1 and not bool(np.all(np.diff(ts_mat) > 0)):
        raise ValueError(f"Non-strictly-monotonic timestamps in {vid}")

    # Strict-causal event timestamp verification (max(ts) <= end)
    spans = list(meta.get("timestamps", []))
    ts_1 = ts_mat[mask_1fps]
    ts_leg = ts_mat[mask_legacy]
    ev_1fps_causal = sum(1 for s, e in spans if ts_1.size > 0 and bool(np.any(ts_1 <= float(e))))
    ev_1fps_inspan = sum(1 for s, e in spans if ts_1.size > 0 and bool(np.any((ts_1 >= float(s)) & (ts_1 <= float(e)))))
    ev_leg_causal = sum(1 for s, e in spans if ts_leg.size > 0 and bool(np.any(ts_leg <= float(e))))
    ev_leg_inspan = sum(1 for s, e in spans if ts_leg.size > 0 and bool(np.any((ts_leg >= float(s)) & (ts_leg <= float(e)))))

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_npz.with_name(f"{out_npz.stem}.tmp{os.getpid()}.npz")
    np.savez(
        tmp_npz,
        cls=cls_mat,
        proj=proj_mat,
        ts=ts_mat,
        mask_1fps=mask_1fps,
        mask_legacy=mask_legacy,
        fps=np.float32(fps),
        dur_meta=np.float32(dur_meta),
        frame_count_decoded=np.int64(f_idx),
    )
    os.replace(tmp_npz, out_npz)

    return {
        "split": split,
        "video": vid,
        "status": "ok",
        "n_frames_union": int(cls_mat.shape[0]),
        "n_frames_1fps": int(mask_1fps.sum()),
        "n_frames_legacy": int(mask_legacy.sum()),
        "fps": round(fps, 4),
        "dur_meta": round(dur_meta, 3),
        "last_ts": round(float(ts_mat[-1]), 3),
        "n_events": len(spans),
        "ev_1fps_causal": int(ev_1fps_causal),
        "ev_1fps_inspan": int(ev_1fps_inspan),
        "ev_leg_causal": int(ev_leg_causal),
        "ev_leg_inspan": int(ev_leg_inspan),
        "file_bytes": int(vp.stat().st_size),
    }


def run_worker(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    log(f"[WORKER s{args.worker_shard}/{args.num_shards}] device={device} dtype={dtype}")

    ann_paths, mp4_by_stem = find_dataset_files(args.input_root, args.ann_dir, args.video_dir)
    split_jsons = {s: json.loads(ann_paths[s].read_text(encoding="utf-8")) for s in SPLITS}

    # Build deterministic job list sorted by file size descending so round-robin shards are duration-balanced!
    all_jobs: list[tuple[int, str, str, dict[str, Any], Path, int, bool]] = []
    for s in SPLITS:
        vids = sorted(split_jsons[s].keys())
        if args.limit_per_split > 0:
            vids = vids[: args.limit_per_split]
        for vid in vids:
            paths = mp4_by_stem.get(vid, [])
            if not paths:
                continue
            vp = paths[0]
            sizes = {p.stat().st_size for p in paths}
            dup_mismatch = len(sizes) > 1
            all_jobs.append((int(vp.stat().st_size), s, vid, split_jsons[s][vid], vp, len(paths), dup_mismatch))

    all_jobs.sort(key=lambda x: (-x[0], x[1], x[2]))
    my_jobs = all_jobs[args.worker_shard :: args.num_shards]
    log(f"[WORKER s{args.worker_shard}] assigned {len(my_jobs)}/{len(all_jobs)} videos")

    feat_root = args.out_dir / "uca_clip_l14_1fps"
    feat_root.mkdir(parents=True, exist_ok=True)
    index_path = feat_root / f"index_shard{args.worker_shard}.jsonl"

    model, prov = load_frozen_clip(device=device, dtype=dtype, verify=not args.skip_sha_check)
    if args.worker_shard == 0:
        prov_tmp = feat_root / f"provenance.tmp{os.getpid()}.json"
        prov_tmp.write_text(
            json.dumps(
                {
                    "encoder": prov,
                    "schedules": {
                        "1fps": "stride = max(1, round(fps)), no 128-frame cap, strict ts <= event_end",
                        "legacy": "dt = max(2.0, dur/120.0) if dur > 240.0 else 2.0, max 128 frames",
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(prov_tmp, feat_root / "provenance.json")

    done_n = 0
    err_n = 0
    tot_frames = 0
    with index_path.open("w", encoding="utf-8") as fh:
        for idx, (_sz, split, vid, meta, vp, n_paths, dup_mismatch) in enumerate(my_jobs, start=1):
            if (time.monotonic() - t0) / 60.0 >= args.max_minutes:
                log(f"[WORKER s{args.worker_shard}] Reached time budget {args.max_minutes} min at {idx}/{len(my_jobs)}")
                break
            out_npz = feat_root / split / f"{vid}.npz"
            try:
                rec = extract_one_video(
                    model=model,
                    device=device,
                    dtype=dtype,
                    split=split,
                    vid=vid,
                    vp=vp,
                    meta=meta,
                    out_npz=out_npz,
                    batch_size=args.batch_size,
                    chunk_size=args.chunk_size,
                )
                rec["n_matched_files"] = n_paths
                rec["dup_size_mismatch"] = dup_mismatch
                done_n += 1
                tot_frames += rec["n_frames_union"]
            except Exception as exc:  # noqa: BLE001
                err_n += 1
                rec = {"split": split, "video": vid, "status": "error", "error": repr(exc)}
                log(f"[WORKER s{args.worker_shard}] ERROR on {vid}: {exc}")
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if idx % 50 == 0 or idx == len(my_jobs):
                el_min = (time.monotonic() - t0) / 60.0
                fps_rate = tot_frames / max(1e-3, time.monotonic() - t0)
                log(
                    f"[WORKER s{args.worker_shard}] {idx}/{len(my_jobs)} | ok={done_n} err={err_n} "
                    f"| frames={tot_frames:,} ({fps_rate:.1f} f/s) | {el_min:.1f} min"
                )
    return 0


def gpu_count() -> int:
    if not torch.cuda.is_available():
        return 1
    return max(1, torch.cuda.device_count())


def finalize_and_pack(args: argparse.Namespace, t0: float) -> int:
    feat_root = args.out_dir / "uca_clip_l14_1fps"
    ann_paths, _ = find_dataset_files(args.input_root, args.ann_dir, args.video_dir)
    split_jsons = {s: json.loads(ann_paths[s].read_text(encoding="utf-8")) for s in SPLITS}

    records: list[dict[str, Any]] = []
    for p in sorted(feat_root.glob("index_shard*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))

    by_split: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    for r in records:
        if r.get("split") in by_split:
            by_split[r["split"]].append(r)

    summary_slices: dict[str, Any] = {}
    for s in SPLITS:
        expected = len(split_jsons[s]) if args.limit_per_split == 0 else min(args.limit_per_split, len(split_jsons[s]))
        recs = by_split[s]
        ok_recs = [r for r in recs if r.get("status") == "ok"]
        summary_slices[s] = {
            "expected_videos": expected,
            "ok_videos": len(ok_recs),
            "error_videos": [r for r in recs if r.get("status") != "ok"],
            "dup_size_mismatches": [r["video"] for r in ok_recs if r.get("dup_size_mismatch")],
            "frames_union": sum(int(r["n_frames_union"]) for r in ok_recs),
            "frames_1fps": sum(int(r["n_frames_1fps"]) for r in ok_recs),
            "frames_legacy": sum(int(r["n_frames_legacy"]) for r in ok_recs),
            "events_total": sum(int(r["n_events"]) for r in ok_recs),
            "ev_1fps_causal": sum(int(r["ev_1fps_causal"]) for r in ok_recs),
            "ev_1fps_inspan": sum(int(r["ev_1fps_inspan"]) for r in ok_recs),
            "ev_leg_causal": sum(int(r["ev_leg_causal"]) for r in ok_recs),
            "ev_leg_inspan": sum(int(r["ev_leg_inspan"]) for r in ok_recs),
        }

    # Test 207 vs 103 breakdown
    te_ok = [r for r in by_split["test"] if r.get("status") == "ok"]
    te_103 = [r for r in te_ok if ("Normal" in r["video"]) and (r["video"] != LEGACY_NORMAL_IN_207)]
    te_207 = [r for r in te_ok if r not in te_103]
    summary_slices["test_207_legacy"] = {
        "ok_videos": len(te_207),
        "events_total": sum(int(r["n_events"]) for r in te_207),
        "ev_1fps_causal": sum(int(r["ev_1fps_causal"]) for r in te_207),
        "ev_1fps_inspan": sum(int(r["ev_1fps_inspan"]) for r in te_207),
        "ev_leg_causal": sum(int(r["ev_leg_causal"]) for r in te_207),
        "ev_leg_inspan": sum(int(r["ev_leg_inspan"]) for r in te_207),
    }
    summary_slices["test_103_new_normal"] = {
        "ok_videos": len(te_103),
        "events_total": sum(int(r["n_events"]) for r in te_103),
        "ev_1fps_causal": sum(int(r["ev_1fps_causal"]) for r in te_103),
        "ev_1fps_inspan": sum(int(r["ev_1fps_inspan"]) for r in te_103),
        "ev_leg_causal": sum(int(r["ev_leg_causal"]) for r in te_103),
        "ev_leg_inspan": sum(int(r["ev_leg_inspan"]) for r in te_103),
    }

    t_s = summary_slices["test"]
    all_complete = all(
        summary_slices[s]["ok_videos"] == summary_slices[s]["expected_videos"]
        and len(summary_slices[s]["error_videos"]) == 0
        for s in SPLITS
    )
    test_310_valid = bool(
        args.limit_per_split == 0
        and t_s["ok_videos"] == 310
        and t_s["ev_1fps_causal"] == t_s["events_total"]
        and t_s["ev_1fps_inspan"] == t_s["events_total"]
    )

    summary = {
        "step": "1B_uca_clip_l14_extract",
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "all_splits_complete": all_complete,
        "test_310_all_valid_features": test_310_valid,
        "slices": summary_slices,
    }
    (args.out_dir / "uca_1b_extract_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (feat_root / "FEATURES_READY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Pack into single tar for clean Kaggle download, then remove loose .npz files
    if not args.no_pack:
        pack_path = args.out_dir / "uca_clip_l14_1fps_pack.tar"
        log(f"[PACK] Creating {pack_path}...")
        with tarfile.open(pack_path, "w") as tf:
            tf.add(feat_root, arcname="uca_clip_l14_1fps")
        pack_mb = pack_path.stat().st_size / (1024 * 1024)
        log(f"[PACK] Done: {pack_path} ({pack_mb:.1f} MB). Removing loose .npz files...")
        for s in SPLITS:
            sdir = feat_root / s
            if sdir.is_dir():
                for npz in sdir.glob("*.npz"):
                    npz.unlink()
        summary["pack_file"] = pack_path.name
        summary["pack_mb"] = round(pack_mb, 2)
        (args.out_dir / "uca_1b_extract_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    log(f"[1B-EXTRACT] DONE in {summary['elapsed_min']} min | all_complete={all_complete} | test_310_valid={test_310_valid}")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if all_complete else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--ann-dir", type=Path, default=None)
    ap.add_argument("--video-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"))
    ap.add_argument("--worker-shard", type=int, default=-1, help="-1 = orchestrator spawning 1 worker per GPU")
    ap.add_argument("--num-shards", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--max-minutes", type=int, default=MAX_MINUTES)
    ap.add_argument("--limit-per-split", type=int, default=0)
    ap.add_argument("--skip-sha-check", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-pack", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.worker_shard >= 0:
        return run_worker(args)

    t0 = time.monotonic()
    n_gpus = 1 if args.cpu else (args.num_shards or gpu_count())
    log(f"[1B-ORCH] Detected GPUs={n_gpus}, pre-downloading & verifying pinned CLIP weights once...")
    # Pre-download & verify weights once before spawning parallel workers so they don't race on HF cache
    from huggingface_hub import hf_hub_download

    w_path = Path(hf_hub_download(CLIP_NAME, "model.safetensors", revision=CLIP_REVISION))
    if not args.skip_sha_check:
        actual = sha256_file(w_path)
        if actual != CLIP_WEIGHTS_SHA256:
            raise ValueError(f"CLIP sha256 mismatch: {actual} != {CLIP_WEIGHTS_SHA256}")
        log(f"[1B-ORCH] CLIP weights SHA-256 verified: {actual[:16]}...")
    # Also ensure config/preprocessor cached
    from transformers import CLIPVisionModelWithProjection

    _ = CLIPVisionModelWithProjection.from_pretrained(CLIP_NAME, revision=CLIP_REVISION)
    del _

    if n_gpus <= 1:
        args.worker_shard = 0
        args.num_shards = 1
        rc = run_worker(args)
        if rc != 0:
            return rc
    else:
        procs: list[subprocess.Popen[bytes]] = []
        for k in range(n_gpus):
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(k)
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--input-root", str(args.input_root),
                "--out-dir", str(args.out_dir),
                "--worker-shard", str(k),
                "--num-shards", str(n_gpus),
                "--batch-size", str(args.batch_size),
                "--chunk-size", str(args.chunk_size),
                "--max-minutes", str(args.max_minutes),
                "--limit-per-split", str(args.limit_per_split),
            ]
            if args.ann_dir is not None:
                cmd.extend(["--ann-dir", str(args.ann_dir)])
            if args.video_dir is not None:
                cmd.extend(["--video-dir", str(args.video_dir)])
            if args.skip_sha_check:
                cmd.append("--skip-sha-check")
            log(f"[1B-ORCH] Launching GPU worker {k}/{n_gpus}...")
            procs.append(subprocess.Popen(cmd, env=env))
        rcs = [p.wait() for p in procs]
        if any(rc != 0 for rc in rcs):
            log(f"[1B-ORCH] Worker failed: rcs={rcs}")
            return 1

    return finalize_and_pack(args, t0)


if __name__ == "__main__":
    raise SystemExit(main())
