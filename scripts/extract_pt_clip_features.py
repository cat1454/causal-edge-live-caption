"""E2: extract frozen CLIP ViT-L/14 features at 1 fps (causal sampling) for ActivityNet Captions videos.

One `.npz` per video (format in `online_lvc_pt/features.py`), plus `index_shard{k}.jsonl` (one line per video:
frames, last pts, status) and `provenance.json` (encoder name, pinned revision, license, weights sha256).
Resumable: videos whose `.npz` exists are skipped. `--shard k --num-shards n` splits the id list round-robin, so
two processes can share two GPUs. CPU threads decode the next videos while the GPU encodes the current one.

  python -m scripts.extract_pt_clip_features --videos-root D:/datasets/activitynet_val \
      --split-json output/split_v4/split_v4.json --lists train dev test --out-dir <dir> [--limit 20]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from online_lvc_pt.features import decode_causal_frames, save_video_features
from online_lvc_pt.infra.clip_encoder import FrozenClipImageEncoder, preprocess_frames

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".avi", ".mov"}
FEATURE_FPS = 1.0


def index_videos(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for dp, _dns, fns in os.walk(root, followlinks=True):
        for fn in fns:
            p = Path(dp) / fn
            if p.suffix.lower() in VIDEO_EXTS:
                found.setdefault(p.stem, p)
    return found


def load_ids(args: argparse.Namespace) -> list[str]:
    if args.ids_file:
        ids = [x.strip() for x in Path(args.ids_file).read_text(encoding="utf-8").splitlines() if x.strip()]
    else:
        split = json.loads(Path(args.split_json).read_text(encoding="utf-8"))["activitynet"]
        ids = [v for name in args.lists for v in split[name]]
    ids = sorted(dict.fromkeys(ids))
    ids = ids[args.shard::args.num_shards]
    return ids[:args.limit] if args.limit else ids


@torch.no_grad()
def encode_video(enc: FrozenClipImageEncoder, frames: np.ndarray, device: str, batch: int
                 ) -> tuple[np.ndarray, np.ndarray]:
    cls_parts, proj_parts = [], []
    for i in range(0, len(frames), batch):
        out = enc.encode(preprocess_frames(frames[i:i + batch], device=device))
        cls_parts.append(out["cls"].float().cpu().numpy())
        proj_parts.append(out["proj"].float().cpu().numpy())
    return np.concatenate(cls_parts), np.concatenate(proj_parts)


def _decode_job(vid: str, path: Path | None) -> tuple[str, Path | None, object]:
    if path is None:
        return vid, None, FileNotFoundError("video not found")
    try:
        return vid, path, decode_causal_frames(path, FEATURE_FPS)
    except Exception as exc:  # noqa: BLE001 - recorded per video, extraction continues
        return vid, path, exc


def _log(index_fh, row: dict) -> None:
    index_fh.write(json.dumps(row) + "\n")
    index_fh.flush()


def run(args: argparse.Namespace) -> dict[str, int]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    videos = index_videos(Path(args.videos_root))
    todo = [v for v in load_ids(args) if not (out_dir / f"{v}.npz").exists()]
    enc = FrozenClipImageEncoder.from_pretrained(device=args.device, verify=not args.skip_sha_check)
    prov_tmp = out_dir / f"provenance.tmp{os.getpid()}.json"
    prov_tmp.write_text(json.dumps({"encoder": enc.describe(), "fps": FEATURE_FPS,
                                    "sampling": "latest frame with pts <= k/fps"}, indent=1), encoding="utf-8")
    os.replace(prov_tmp, out_dir / "provenance.json")
    counts = {"done": 0, "missing": 0, "error": 0, "frames": 0}
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.decode_workers) as pool, \
            (out_dir / f"index_shard{args.shard}.jsonl").open("a", encoding="utf-8") as index_fh:
        pending: deque[Future] = deque()
        queue = iter(todo)
        for vid in queue:
            pending.append(pool.submit(_decode_job, vid, videos.get(vid)))
            if len(pending) >= args.prefetch:
                break
        while pending:
            if args.max_minutes and (time.monotonic() - t0) / 60.0 > args.max_minutes:
                counts["stopped_for_time"] = 1
                print(f"[E2] shard {args.shard}: time budget reached, stopping (resume skips finished videos)",
                      flush=True)
                break
            vid, path, res = pending.popleft().result()
            nxt = next(queue, None)
            if nxt is not None:
                pending.append(pool.submit(_decode_job, nxt, videos.get(nxt)))
            if isinstance(res, Exception):
                key = "missing" if path is None else "error"
                counts[key] += 1
                _log(index_fh, {"vid": vid, "status": key, "error": f"{type(res).__name__}: {str(res)[:200]}"})
                continue
            frames, times, pts = res
            cls, proj = encode_video(enc, frames, args.device, args.batch_size)
            save_video_features(out_dir, vid, cls, proj, times, pts,
                                {"fps": FEATURE_FPS, "video_file": path.name, "video_bytes": path.stat().st_size,
                                 "frame_hw": list(frames.shape[1:3]), "encoder": enc.provenance.name,
                                 "revision": enc.provenance.revision})
            counts["done"] += 1
            counts["frames"] += len(times)
            _log(index_fh, {"vid": vid, "status": "ok", "n": len(times), "last_pts": float(pts[-1])})
            if counts["done"] % args.report_every == 0:
                el = time.monotonic() - t0
                print(f"[E2] shard {args.shard}: {counts['done']}/{len(todo)} videos, "
                      f"{counts['frames'] / el:.0f} frames/s", flush=True)
    counts["seconds"] = int(time.monotonic() - t0)
    print(f"[E2] shard {args.shard} finished: {counts}", flush=True)
    return counts


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--videos-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ids-file", default=None)
    ap.add_argument("--split-json", default="output/split_v4/split_v4.json")
    ap.add_argument("--lists", nargs="+", default=["train", "dev", "test"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--decode-workers", type=int, default=3)
    ap.add_argument("--prefetch", type=int, default=6)
    ap.add_argument("--report-every", type=int, default=100)
    ap.add_argument("--skip-sha-check", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="stop starting new videos after this")
    return ap


def main(argv: list[str] | None = None) -> int:
    counts = run(build_arg_parser().parse_args(argv))
    return 0 if counts["error"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
