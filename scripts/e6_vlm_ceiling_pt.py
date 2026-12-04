"""E6: frozen Qwen3-VL-2B-Instruct reference ceiling on the C1 live grid (offline reference only).

Evaluates Qwen3-VL-2B-Instruct on a deterministic subset of ActivityNet Captions test videos under
the exact C1 live protocol (4 s grid, causal 1 fps frames with frame_pts <= e and time > e - W,
evenly subsampled to at most K frames keeping the latest visible frame). The output is a reference
point only — never a training target, never used for checkpoint selection, and never used to train
or score a model that learns from it.

  python -m scripts.e6_vlm_ceiling_pt --n-videos 500 --window-sec 32 --max-frames 8 --out-dir output/pt_e6
"""

from __future__ import annotations

import argparse
import json
import random
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from online_lvc_pt.c1_data import segment_windows
from online_lvc_pt.features import decode_causal_frames
from online_lvc_pt.infra.vlm_qwen import (
    CAPTION_PROMPT,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_MODEL_DIR,
    FALLBACK_CAPTION,
    FRAME_MAX_SIDE,
    FRAME_TIMING_MODE,
    QWEN3_VL_2B,
    FrozenQwen3VLCaptioner,
    postprocess_caption,
    video_size_for_max_frames,
)
from scripts.eval_pt_c1_test import subset_gaps
from scripts.lvc_grounding_gap import shuffle_predictions
from scripts.lvc_live_score import evaluate as live_score

ROOT = Path(__file__).resolve().parents[1]
VAL_DIR = ROOT / "third_party/lvc_official/data/validation"
SPLIT_PATH = ROOT / "output/split_v4/split_v4.json"
OVERLAP_PATH = ROOT / "output/lvc_benchmark/E0/kinetics_overlap.json"
DEFAULT_VIDEO_DIR = Path("D:/datasets/activitynet_val")
DEFAULT_OUT_DIR = ROOT / "output/pt_e6"
SAMPLE_SEED = 20261202

COMPARATORS: dict[str, Path] = {
    "centroid": ROOT / "output/lvc_benchmark/E0/pred/centroid_emitted.json",
    "lvc_paper": ROOT / "output/lvc_benchmark/E0/pred/lvc_paper_emitted.json",
    "e1_knn": ROOT / "output/pt_e1/test_W32_pred.json",
}
REPORT_NOTE = (
    "Reference ceiling only: never a training target, never used for checkpoint selection, "
    "and never used to train or score a model that learns from it. Qwen3-VL-2B-Instruct was "
    "pretrained on undisclosed web-scale image/video-text data and may have seen ActivityNet "
    "(contamination risk)."
)

CaptionerFn = Callable[[np.ndarray, np.ndarray], str]
DecoderFn = Callable[[Path], tuple[np.ndarray, np.ndarray, np.ndarray]]


def select_videos(
    test_ids: Sequence[str],
    video_dir: Path,
    n_videos: int = 500,
    seed: int = SAMPLE_SEED,
) -> tuple[list[str], dict[str, int]]:
    """Deterministically sample up to `n_videos` test-split ids that have `<video_dir>/<id>.mp4`."""
    unique_test = sorted(set(test_ids))
    vdir = Path(video_dir)
    available = [vid for vid in unique_test if (vdir / f"{vid}.mp4").is_file()]
    k = min(max(0, n_videos), len(available))
    chosen = random.Random(seed).sample(available, k)
    coverage = {
        "test_ids": len(unique_test),
        "with_local_video": len(available),
        "chosen": len(chosen),
    }
    return chosen, coverage


def load_durations(gt_files: Sequence[Path], vids: Sequence[str]) -> dict[str, float]:
    """Read video durations from val_1 + val_2 using the same first-file-wins rule as C1 test eval."""
    gts = [json.loads(Path(p).read_text(encoding="utf-8")) for p in gt_files]
    durations: dict[str, float] = {}
    for vid in vids:
        ann = next((g[vid] for g in gts if vid in g), None)
        if ann is None:
            raise KeyError(f"Missing ground-truth duration for {vid}")
        durations[vid] = float(ann["duration"])
    return durations


def downscale_frames(frames: np.ndarray, max_short_side: int = FRAME_MAX_SIDE) -> np.ndarray:
    """Downscale `[T, H, W, 3]` uint8 frames so `min(H, W) <= max_short_side`, keeping aspect ratio."""
    if max_short_side < 1:
        raise ValueError(f"max_short_side must be >= 1, got {max_short_side}")
    if frames.ndim != 4 or len(frames) == 0:
        return frames
    h, w = int(frames.shape[1]), int(frames.shape[2])
    short = min(h, w)
    if short <= max_short_side:
        return frames
    scale = max_short_side / short
    new_h = max(1, round(h * scale))
    new_w = max(1, round(w * scale))
    out = np.empty((len(frames), new_h, new_w, frames.shape[3]), dtype=frames.dtype)
    for i, frame in enumerate(frames):
        out[i] = np.asarray(Image.fromarray(frame).resize((new_w, new_h), Image.Resampling.BICUBIC))
    return out


def decode_video_frames(
    path: Path,
    fps: float = 1.0,
    max_short_side: int = FRAME_MAX_SIDE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode causal 1 fps frames once and immediately downscale to cap RAM; times/pts unchanged."""
    frames, times, frame_pts = decode_causal_frames(path, fps=fps)
    return downscale_frames(frames, max_short_side=max_short_side), times, frame_pts


def select_causal_window(
    frames: np.ndarray,
    times: np.ndarray,
    frame_pts: np.ndarray,
    emit_time: float,
    window_sec: float = 32.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Frames and target times visible at `emit_time`: frame_pts <= emit_time & time > emit_time - W."""
    sel = np.nonzero((frame_pts <= emit_time) & (times > emit_time - window_sec))[0]
    if sel.size == 0:
        return frames[:0], times[:0]
    return frames[sel], times[sel]


def subsample_frames(
    frames: np.ndarray,
    times: np.ndarray,
    max_frames: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Evenly subsample frames and times to at most `max_frames`, always keeping the latest frame."""
    if max_frames < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")
    if len(frames) != len(times):
        raise ValueError(f"frames ({len(frames)}) and times ({len(times)}) length mismatch")
    n = len(frames)
    if n <= max_frames:
        return frames, times
    if max_frames == 1:
        return frames[-1:], times[-1:]
    idx = np.floor(np.linspace(0, n - 1, max_frames) + 0.5).astype(int)
    return frames[idx], times[idx]


def cache_meta_path(cache_path: Path) -> Path:
    return Path(cache_path).with_name("cache_meta.json")


def build_cache_meta(
    window_sec: float,
    max_frames: int,
    prompt: str = CAPTION_PROMPT,
    video_size: dict[str, int] | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    weights_sha256: str = QWEN3_VL_2B.weights_sha256,
) -> dict[str, Any]:
    size = dict(video_size) if video_size is not None else video_size_for_max_frames(max_frames)
    return {
        "window_sec": float(window_sec),
        "max_frames": int(max_frames),
        "prompt": prompt,
        "video_size": size,
        "max_new_tokens": int(max_new_tokens),
        "weights_sha256": weights_sha256,
    }


def check_cache_meta(cache_path: Path, expected_meta: dict[str, Any]) -> None:
    """Refuse to append when a non-empty cache exists and `cache_meta.json` is missing or differs."""
    cpath = Path(cache_path)
    if not cpath.exists() or not cpath.read_text(encoding="utf-8").strip():
        return
    mpath = cache_meta_path(cpath)
    if not mpath.exists():
        raise ValueError(
            f"Cache {cpath} exists but {mpath.name} is missing; refusing to mix results "
            f"(remove the old cache or use --score-only)"
        )
    actual = json.loads(mpath.read_text(encoding="utf-8"))
    diffs = [
        f"{k} (cached={actual.get(k)!r} != current={v!r})"
        for k, v in expected_meta.items()
        if actual.get(k) != v
    ]
    if diffs:
        raise ValueError(f"Cache settings mismatch in {mpath}: " + "; ".join(diffs))


def write_cache_meta(cache_path: Path, meta: dict[str, Any]) -> Path:
    mpath = cache_meta_path(cache_path)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return mpath


def read_cache_meta(cache_path: Path) -> dict[str, Any] | None:
    """Read `cache_meta.json` for `--score-only`; warn and return None for legacy caches."""
    mpath = cache_meta_path(cache_path)
    if not mpath.exists():
        print(
            f"[E6] WARNING: {mpath} missing for existing cache {cache_path}; "
            "continuing with current CLI settings",
            flush=True,
        )
        return None
    return json.loads(mpath.read_text(encoding="utf-8"))


def load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Load per-video cached `{vid, sentences, ...}` records from a JSONL file."""
    path = Path(cache_path)
    if not path.exists():
        return {}
    cached: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cached[str(row["vid"])] = row
    return cached


def append_cache(cache_path: Path, vid: str, sentences: list[str], calls: int, elapsed: float) -> None:
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "vid": vid,
        "sentences": sentences,
        "caption_calls": calls,
        "caption_seconds": round(elapsed, 4),
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
        fh.flush()


def caption_video(
    frames: np.ndarray,
    times: np.ndarray,
    frame_pts: np.ndarray,
    duration: float,
    captioner: CaptionerFn,
    window_sec: float = 32.0,
    max_frames: int = 8,
) -> tuple[list[str], int, float]:
    """Generate one caption per `segment_windows(duration)` segment with strict causality."""
    sentences: list[str] = []
    calls = 0
    elapsed = 0.0
    for _, emit_time in segment_windows(duration):
        vis_frames, vis_times = select_causal_window(frames, times, frame_pts, emit_time, window_sec)
        if len(vis_frames) == 0:
            sentences.append(FALLBACK_CAPTION)
            continue
        clip_frames, clip_times = subsample_frames(vis_frames, vis_times, max_frames)
        t0 = time.monotonic()
        raw = captioner(clip_frames, clip_times)
        elapsed += time.monotonic() - t0
        calls += 1
        sentences.append(postprocess_caption(raw))
    return sentences, calls, elapsed


def _build_results_from_cache(
    vids: Sequence[str],
    durations: dict[str, float],
    cache: dict[str, dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    results: dict[str, list[dict[str, Any]]] = {}
    total_calls = 0
    total_seconds = 0.0
    for vid in vids:
        grid = segment_windows(durations[vid])
        row = cache[vid]
        sents = list(row["sentences"])
        if len(sents) != len(grid):
            raise ValueError(f"{vid}: cached {len(sents)} sentences != {len(grid)} grid segments")
        results[vid] = [{"timestamp": [s, e], "sentence": c} for (s, e), c in zip(grid, sents)]
        total_calls += int(row.get("caption_calls", 0))
        total_seconds += float(row.get("caption_seconds", 0.0))
    mean_sec = round(total_seconds / total_calls, 4) if total_calls > 0 else None
    timing = {
        "caption_calls": total_calls,
        "caption_seconds": round(total_seconds, 2),
        "mean_seconds_per_caption_call": mean_sec,
    }
    return results, timing


def run_inference(
    vids: Sequence[str],
    durations: dict[str, float],
    video_dir: Path,
    cache_path: Path,
    captioner: CaptionerFn | None,
    window_sec: float = 32.0,
    max_frames: int = 8,
    decoder: DecoderFn | None = None,
    expected_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Run resumable video captioning over `vids`, guarding cache compatibility before appending."""
    cache = load_cache(cache_path)
    meta = expected_meta if expected_meta is not None else build_cache_meta(window_sec, max_frames)
    if any(vid not in cache for vid in vids):
        check_cache_meta(cache_path, meta)
        if not cache_meta_path(cache_path).exists() or not Path(cache_path).exists():
            write_cache_meta(cache_path, meta)
    decode_fn: DecoderFn = decoder or decode_video_frames
    vdir = Path(video_dir)
    for idx, vid in enumerate(vids, 1):
        if vid in cache:
            continue
        if captioner is None:
            raise RuntimeError(f"Video {vid} is not cached and no captioner was provided")
        frames, times, frame_pts = decode_fn(vdir / f"{vid}.mp4")
        sents, calls, elapsed = caption_video(
            frames, times, frame_pts, durations[vid], captioner, window_sec, max_frames
        )
        append_cache(cache_path, vid, sents, calls, elapsed)
        cache[vid] = {
            "vid": vid,
            "sentences": sents,
            "caption_calls": calls,
            "caption_seconds": elapsed,
        }
        sec_per_call = elapsed / max(1, calls)
        print(
            f"[E6] {idx}/{len(vids)} {vid}: {len(sents)} segs, {sec_per_call:.2f}s/call",
            flush=True,
        )
    return _build_results_from_cache(vids, durations, cache)


def build_submission(
    results: dict[str, list[dict[str, Any]]],
    details: str = QWEN3_VL_2B.name,
) -> dict[str, Any]:
    return {
        "version": "VERSION 1.0",
        "external_data": {"used": True, "details": details},
        "results": results,
    }


def extract_results(payload: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Support either a submission wrapper with `'results'` or a bare `{vid: [...]}` dict."""
    if "results" in payload and isinstance(payload["results"], dict):
        return payload["results"]
    return payload


def uniq_ratio(results: dict[str, list[dict[str, Any]]]) -> float:
    sents = [seg["sentence"] for segs in results.values() for seg in segs]
    return round(len(set(sents)) / max(1, len(sents)), 4)


def score_submission(
    sub: dict[str, Any],
    gt_files: list[Path],
    overlap: set[str],
    pred_path: Path,
    shuf_path: Path,
) -> dict[str, Any]:
    """Write `sub` and its cyclic shuffle, then compute Live Score and All/Clean/Overlap gaps."""
    pred_path.write_text(json.dumps(sub), encoding="utf-8")
    shuf_path.write_text(json.dumps(shuffle_predictions(sub)), encoding="utf-8")
    own = live_score(pred_path, gt_files)
    shuf = live_score(shuf_path, gt_files)
    return {
        "n_videos": own["n_videos"],
        "LS": own["summary_x100"],
        "LS_shuffled": shuf["summary_x100"]["LS"],
        "subsets": subset_gaps(own["per_video"], shuf["per_video"], overlap),
        "uniq_ratio": uniq_ratio(sub["results"]),
    }


def score_comparators(
    chosen_vids: Sequence[str],
    gt_files: list[Path],
    overlap: set[str],
    comparators: dict[str, Path] = COMPARATORS,
) -> dict[str, Any]:
    """Restrict existing comparator predictions to `chosen_vids` and score them identically."""
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for name, path in comparators.items():
            if not path.exists():
                out[name] = {"missing": str(path)}
                continue
            raw = extract_results(json.loads(path.read_text(encoding="utf-8")))
            restricted = {vid: raw[vid] for vid in chosen_vids if vid in raw}
            sub = {"version": "VERSION 1.0", "external_data": {"used": False}, "results": restricted}
            scored = score_submission(
                sub, gt_files, overlap, tmp_dir / f"{name}_pred.json", tmp_dir / f"{name}_shuf.json"
            )
            out[name] = {"path": str(path), **scored}
            print(f"[E6] comparator {name}: n={scored['n_videos']} LS={scored['LS']['LS']}", flush=True)
    return out


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-videos", type=int, default=500)
    ap.add_argument("--window-sec", type=float, default=32.0)
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--limit-videos", type=int, default=0, help="cap chosen videos for smoke runs")
    ap.add_argument("--score-only", action="store_true", help="rescore cache without loading the model")
    ap.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    return ap.parse_args(argv)


def _resolve_vids(
    args: argparse.Namespace,
    cache_path: Path,
    ids_path: Path,
) -> tuple[list[str], dict[str, int]]:
    test_ids = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["activitynet"]["test"]
    chosen, coverage = select_videos(test_ids, args.video_dir, args.n_videos, SAMPLE_SEED)
    if args.limit_videos > 0:
        chosen = chosen[: args.limit_videos]
        coverage["chosen"] = len(chosen)
    if args.score_only:
        cache = load_cache(cache_path)
        if not chosen and ids_path.exists():
            chosen = [v.strip() for v in ids_path.read_text(encoding="utf-8").splitlines() if v.strip()]
        scored = [v for v in chosen if v in cache] if chosen else sorted(cache)
        if not scored:
            raise FileNotFoundError(f"No cached videos found in {cache_path} for --score-only")
        coverage["scored_from_cache"] = len(scored)
        return scored, coverage
    ids_path.write_text("\n".join(chosen) + ("\n" if chosen else ""), encoding="utf-8")
    return chosen, coverage


def _prepare_captioner_and_meta(
    args: argparse.Namespace,
    chosen: Sequence[str],
    cache_path: Path,
) -> tuple[FrozenQwen3VLCaptioner | None, dict[str, Any], dict[str, Any] | None]:
    video_size = video_size_for_max_frames(args.max_frames)
    expected_meta = build_cache_meta(args.window_sec, args.max_frames, video_size=video_size)
    cached = load_cache(cache_path)
    needs_model = (not args.score_only) and any(v not in cached for v in chosen)
    if needs_model:
        check_cache_meta(cache_path, expected_meta)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[E6] verifying & loading {QWEN3_VL_2B.name} on {device}...", flush=True)
        captioner = FrozenQwen3VLCaptioner.from_pretrained(
            model_dir=args.model_dir, device=device, verify=True, video_size=video_size
        )
        return captioner, captioner.generation_params(), expected_meta
    stored_meta = read_cache_meta(cache_path)
    eff_size = stored_meta["video_size"] if stored_meta and "video_size" in stored_meta else video_size
    eff_tokens = (
        int(stored_meta["max_new_tokens"])
        if stored_meta and "max_new_tokens" in stored_meta
        else DEFAULT_MAX_NEW_TOKENS
    )
    gen_params: dict[str, Any] = {
        "do_sample": False,
        "max_new_tokens": eff_tokens,
        "attn_implementation": "sdpa",
        "video_size": dict(eff_size),
        "frame_timing": FRAME_TIMING_MODE,
    }
    return None, gen_params, stored_meta


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "cache.jsonl"
    chosen, coverage = _resolve_vids(args, cache_path, out_dir / "video_ids.txt")
    gt_files = [VAL_DIR / "val_1.json", VAL_DIR / "val_2.json"]
    durations = load_durations(gt_files, chosen)
    captioner, gen_params, cache_meta = _prepare_captioner_and_meta(args, chosen, cache_path)
    results, timing = run_inference(
        chosen, durations, args.video_dir, cache_path, captioner, args.window_sec,
        args.max_frames, expected_meta=cache_meta,
    )
    sub = build_submission(results, details=QWEN3_VL_2B.name)
    overlap = set(json.loads(OVERLAP_PATH.read_text(encoding="utf-8"))["any_split"])
    scored = score_submission(
        sub, gt_files, overlap, out_dir / "test500_pred.json", out_dir / "test500_pred_shuffled.json"
    )
    report = {
        "provenance": QWEN3_VL_2B.as_record(),
        "prompt": cache_meta["prompt"] if cache_meta and "prompt" in cache_meta else CAPTION_PROMPT,
        "generation_params": gen_params,
        "window_sec": float(cache_meta["window_sec"]) if cache_meta else args.window_sec,
        "max_frames": int(cache_meta["max_frames"]) if cache_meta else args.max_frames,
        "frame_timing": FRAME_TIMING_MODE,
        "cache_meta": cache_meta,
        "coverage": coverage,
        "LS": scored["LS"],
        "LS_shuffled": scored["LS_shuffled"],
        "subsets": scored["subsets"],
        "uniq_ratio": scored["uniq_ratio"],
        "mean_seconds_per_caption_call": timing["mean_seconds_per_caption_call"],
        "timing": timing,
        "comparators": score_comparators(chosen, gt_files, overlap),
        "note": REPORT_NOTE,
    }
    (out_dir / "E6_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"LS": report["LS"]["LS"], "uniq_ratio": report["uniq_ratio"]}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
