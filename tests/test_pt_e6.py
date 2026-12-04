"""Unit tests for E6 (frozen Qwen3-VL-2B-Instruct reference ceiling on the live grid).

CPU only, no model weights loaded, no GPU calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from online_lvc_pt.c1_data import segment_windows
from online_lvc_pt.infra.vlm_qwen import (
    CAPTION_PROMPT,
    FALLBACK_CAPTION,
    FRAME_TIMING_MODE,
    QWEN3_VL_2B,
    FrozenQwen3VLCaptioner,
    postprocess_caption,
    video_size_for_max_frames,
)
from scripts.e6_vlm_ceiling_pt import (
    build_cache_meta,
    build_submission,
    cache_meta_path,
    caption_video,
    downscale_frames,
    extract_results,
    load_cache,
    read_cache_meta,
    run_inference,
    select_causal_window,
    select_videos,
    subsample_frames,
    write_cache_meta,
)

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_frames(n: int) -> np.ndarray:
    """Create `[n, 2, 2, 3]` uint8 frames where frame `i` is filled with `i`."""
    return np.arange(n, dtype=np.uint8)[:, None, None, None] * np.ones((1, 2, 2, 3), dtype=np.uint8)


def test_causal_window_respects_frame_pts_not_just_target_time() -> None:
    frames = _synthetic_frames(4)
    times = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32)
    pts = np.array([0.0, 1.0, 2.6, 3.0], dtype=np.float32)  # frame at t=2 is from the future
    win, win_t = select_causal_window(frames, times, pts, emit_time=2.0, window_sec=8.0)
    assert win.shape[0] == 2
    assert [int(f[0, 0, 0]) for f in win] == [0, 1]
    assert win_t.tolist() == [0.0, 1.0]

    # Mutating future frames (pts > emit_time) must not affect the window at emit_time=2.0
    frames_mut = frames.copy()
    frames_mut[2:] = 255
    win_after, win_t_after = select_causal_window(frames_mut, times, pts, emit_time=2.0, window_sec=8.0)
    assert np.array_equal(win, win_after)
    assert np.array_equal(win_t, win_t_after)

    # Lower window bound matches c1_data.window_features: time > emit_time - window_sec
    times2 = np.arange(0, 10, dtype=np.float32)
    win_b, win_bt = select_causal_window(_synthetic_frames(10), times2, times2.copy(), emit_time=8.0, window_sec=4.0)
    assert [int(f[0, 0, 0]) for f in win_b] == [5, 6, 7, 8]
    assert win_bt.tolist() == [5.0, 6.0, 7.0, 8.0]

    # Empty when no frame satisfies pts <= emit_time
    win_e, win_et = select_causal_window(frames, times, np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32), 4.0, 32.0)
    assert len(win_e) == 0 and len(win_et) == 0


def test_subsample_frames_bounds_order_and_keeps_latest() -> None:
    for n, k in [(0, 8), (1, 8), (5, 8), (8, 8), (9, 8), (32, 8), (15, 1), (17, 4)]:
        frames = _synthetic_frames(n)
        times = np.arange(n, dtype=np.float32) * 2.0
        sub_f, sub_t = subsample_frames(frames, times, max_frames=k)
        assert len(sub_f) <= k and len(sub_t) == len(sub_f)
        if n == 0:
            assert len(sub_f) == 0
            continue
        ids = [int(f[0, 0, 0]) for f in sub_f]
        assert ids == sorted(ids)
        assert len(ids) == len(set(ids))
        assert ids[-1] == n - 1  # latest visible frame is always kept
        assert sub_t.tolist() == [i * 2.0 for i in ids]
        if n >= k:
            assert len(ids) == k

    with pytest.raises(ValueError):
        subsample_frames(_synthetic_frames(4), np.arange(4, dtype=np.float32), max_frames=0)


def test_prepare_inputs_sets_fps_from_real_frame_spacing() -> None:
    class _FakeModel:
        def eval(self) -> _FakeModel:
            return self

        def requires_grad_(self, _: bool) -> _FakeModel:
            return self

        def generate(self, **kwargs: Any) -> torch.Tensor:
            return torch.tensor([[10, 11, 12, 13]])

    class _FakeProcessor:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
            return "<video>prompt"

        def __call__(self, **kwargs: Any) -> dict[str, torch.Tensor]:
            self.calls.append(kwargs)
            return {"input_ids": torch.tensor([[10, 11]]), "pixel_values_videos": torch.zeros((1, 4))}

        def decode(self, ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
            return "A man walks."

    proc = _FakeProcessor()
    vsize = video_size_for_max_frames(8)
    cap = FrozenQwen3VLCaptioner(_FakeModel(), proc, device="cpu", dtype=torch.float32, video_size=vsize)

    # 8 frames spanning 28 s -> (8 - 1) / 28 = 0.25 fps
    frames8 = _synthetic_frames(8)
    times8 = np.linspace(4.0, 32.0, 8, dtype=np.float32)
    assert cap(frames8, times8) == "A man walks."
    meta = proc.calls[-1]["video_metadata"][0]
    assert meta["fps"] == pytest.approx(0.25, rel=1e-5)
    assert meta["total_num_frames"] == 8
    assert meta["frames_indices"] == list(range(8))
    assert proc.calls[-1]["size"] == {"shortest_edge": 4096, "longest_edge": 8 * 448 * 448}
    assert proc.calls[-1]["do_sample_frames"] is False

    # Single frame or zero span falls back to fps=1.0
    cap(_synthetic_frames(1), np.array([5.0], dtype=np.float32))
    assert proc.calls[-1]["video_metadata"][0]["fps"] == 1.0
    cap(_synthetic_frames(2), np.array([5.0, 5.0], dtype=np.float32))
    assert proc.calls[-1]["video_metadata"][0]["fps"] == 1.0
    assert cap.generation_params()["frame_timing"] == FRAME_TIMING_MODE


def test_downscale_frames_caps_short_side_and_never_upscales() -> None:
    hd = np.zeros((2, 720, 1280, 3), dtype=np.uint8)
    small_hd = downscale_frames(hd)
    assert small_hd.shape[0] == 2 and small_hd.shape[3] == 3 and small_hd.dtype == np.uint8
    assert small_hd.shape[1] == 448
    assert abs(small_hd.shape[2] - 796) <= 1

    portrait = np.zeros((1, 1280, 720, 3), dtype=np.uint8)
    small_p = downscale_frames(portrait)
    assert small_p.shape[2] == 448 and abs(small_p.shape[1] - 796) <= 1

    small = np.arange(300 * 400 * 3, dtype=np.uint8).reshape(1, 300, 400, 3)
    unchanged = downscale_frames(small)
    assert unchanged.shape == (1, 300, 400, 3)
    assert np.array_equal(unchanged, small)

    assert video_size_for_max_frames(4) == {"shortest_edge": 4096, "longest_edge": 4 * 448 * 448}
    assert video_size_for_max_frames(8) == {"shortest_edge": 4096, "longest_edge": 8 * 448 * 448}


def test_select_videos_is_deterministic_test_only_and_skips_missing(tmp_path: Path) -> None:
    test_ids = [f"v_test_{i:02d}" for i in range(10)]
    present_test = test_ids[:7]
    for vid in present_test:
        (tmp_path / f"{vid}.mp4").write_bytes(b"fake")
    # Non-test video present on disk must never be selected
    (tmp_path / "v_train_only.mp4").write_bytes(b"fake")

    chosen_a, cov_a = select_videos(test_ids, tmp_path, n_videos=5, seed=20261202)
    chosen_b, cov_b = select_videos(list(reversed(test_ids)), tmp_path, n_videos=5, seed=20261202)

    assert chosen_a == chosen_b
    assert len(chosen_a) == 5
    assert set(chosen_a).issubset(set(present_test))
    assert "v_train_only" not in chosen_a
    assert cov_a == cov_b == {"test_ids": 10, "with_local_video": 7, "chosen": 5}


def test_postprocess_caption_first_sentence_wrappers_and_fallback() -> None:
    assert postprocess_caption("") == FALLBACK_CAPTION == "a person"
    assert postprocess_caption("   \n\t  ") == "a person"
    assert postprocess_caption('""') == "a person"
    assert postprocess_caption("The video shows.") == "a person"

    assert postprocess_caption("A man runs. He stops immediately.") == "A man runs."
    assert postprocess_caption("A woman dances!\nThen she bows.") == "A woman dances!"
    assert postprocess_caption('"A dog jumps over a fence." Another clip follows.') == "A dog jumps over a fence."
    assert postprocess_caption("The video shows a boy riding a bike. He waves.") == "a boy riding a bike."
    assert postprocess_caption("In this video, we see a girl playing piano.") == "a girl playing piano."
    assert (
        postprocess_caption('Here is the caption:\n"This clip depicts two men wrestling." Then they stand up.')
        == "two men wrestling."
    )
    assert postprocess_caption("Caption: A chef chops onions") == "A chef chops onions"


def test_submission_covers_every_grid_segment_and_timestamps(tmp_path: Path) -> None:
    durations = {"v_a": 13.0, "v_b": 6.5}

    def fake_decoder(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if path.stem == "v_a":
            # First frame arrives at pts=4.5, so segment [0, 4) has no visible frames -> fallback
            times = np.array([4.0, 5.0, 8.0, 12.0], dtype=np.float32)
            pts = np.array([4.5, 5.0, 8.0, 12.0], dtype=np.float32)
            return _synthetic_frames(4), times, pts
        times = np.arange(0, 7, dtype=np.float32)
        return _synthetic_frames(7), times, times.copy()

    def fake_captioner(clip: np.ndarray, clip_times: np.ndarray) -> str:
        assert len(clip) == len(clip_times)
        return f"The video shows frame {int(clip[-1, 0, 0, 0])}. Ignored second sentence."

    results, timing = run_inference(
        vids=["v_a", "v_b"],
        durations=durations,
        video_dir=tmp_path,
        cache_path=tmp_path / "cache.jsonl",
        captioner=fake_captioner,
        window_sec=32.0,
        max_frames=8,
        decoder=fake_decoder,
    )
    sub = build_submission(results)
    assert sub["version"] == "VERSION 1.0"
    assert sub["external_data"] == {"used": True, "details": QWEN3_VL_2B.name}
    assert set(sub["results"]) == {"v_a", "v_b"}
    for vid, dur in durations.items():
        expected_ts = [[s, e] for s, e in segment_windows(dur)]
        assert [seg["timestamp"] for seg in sub["results"][vid]] == expected_ts
        assert all(isinstance(seg["sentence"], str) and seg["sentence"] for seg in sub["results"][vid])
    # First segment of v_a had no causal frame visible -> fallback without calling captioner
    assert sub["results"]["v_a"][0]["sentence"] == FALLBACK_CAPTION
    assert timing["caption_calls"] == (len(segment_windows(13.0)) - 1) + len(segment_windows(6.5))
    assert cache_meta_path(tmp_path / "cache.jsonl").exists()


def test_caption_video_never_passes_future_frames_to_captioner() -> None:
    frames = _synthetic_frames(10)
    times = np.arange(10, dtype=np.float32)
    pts = np.array([0.0, 1.0, 2.0, 3.0, 4.5, 5.0, 6.0, 7.0, 8.5, 9.0], dtype=np.float32)
    seen_max_ids: list[int] = []
    seen_last_times: list[float] = []

    def spy_captioner(clip: np.ndarray, clip_times: np.ndarray) -> str:
        seen_max_ids.append(int(clip[-1, 0, 0, 0]))
        seen_last_times.append(float(clip_times[-1]))
        return "a man walks."

    sents, calls, _ = caption_video(frames, times, pts, duration=8.0, captioner=spy_captioner, max_frames=8)
    assert len(sents) == 2 and calls == 2
    # At e=4.0, frame 4 has pts=4.5 > 4.0 so latest visible is frame 3; at e=8.0, frame 8 has pts=8.5 > 8.0 -> frame 7
    assert seen_max_ids == [3, 7]
    assert seen_last_times == [3.0, 7.0]


def test_static_isolation_and_local_files_only() -> None:
    c1_files = sorted((ROOT / "online_lvc_pt").glob("c1_*.py"))
    assert c1_files, "expected online_lvc_pt/c1_*.py files to exist"
    live_files = [*c1_files, ROOT / "online_lvc_pt" / "features.py"]
    for path in live_files:
        text = path.read_text(encoding="utf-8")
        assert "vlm_qwen" not in text, f"{path.name} must not import or reference vlm_qwen"

    vlm_src = (ROOT / "online_lvc_pt" / "infra" / "vlm_qwen.py").read_text(encoding="utf-8")
    assert "local_files_only=True" in vlm_src
    assert QWEN3_VL_2B.name == "Qwen3-VL-2B-Instruct"
    assert QWEN3_VL_2B.license == "Apache-2.0"
    assert QWEN3_VL_2B.weights_sha256 == "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0"
    assert isinstance(CAPTION_PROMPT, str) and len(CAPTION_PROMPT) > 20


def test_cache_resume_skips_cached_videos(tmp_path: Path) -> None:
    durations = {"v_cached": 8.0, "v_new": 4.0}
    cache_path = tmp_path / "cache.jsonl"
    # Pre-populate cache with minimal `{vid, sentences}` schema and matching cache_meta.json
    cache_path.write_text(
        json.dumps({"vid": "v_cached", "sentences": ["cached first.", "cached second."]}) + "\n",
        encoding="utf-8",
    )
    write_cache_meta(cache_path, build_cache_meta(window_sec=32.0, max_frames=8))

    decoded_vids: list[str] = []
    caption_calls = 0

    def fake_decoder(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        decoded_vids.append(path.stem)
        t = np.arange(5, dtype=np.float32)
        return _synthetic_frames(5), t, t.copy()

    def fake_captioner(clip: np.ndarray, clip_times: np.ndarray) -> str:
        nonlocal caption_calls
        caption_calls += 1
        return "newly captioned."

    results, _ = run_inference(
        vids=["v_cached", "v_new"],
        durations=durations,
        video_dir=tmp_path,
        cache_path=cache_path,
        captioner=fake_captioner,
        decoder=fake_decoder,
    )
    assert decoded_vids == ["v_new"]
    assert caption_calls == 1
    assert [s["sentence"] for s in results["v_cached"]] == ["cached first.", "cached second."]
    assert [s["sentence"] for s in results["v_new"]] == ["newly captioned."]
    assert set(load_cache(cache_path)) == {"v_cached", "v_new"}

    # Second run over the same vids must not call decoder or captioner at all
    decoded_vids.clear()
    caption_calls = 0
    results2, _ = run_inference(
        vids=["v_cached", "v_new"],
        durations=durations,
        video_dir=tmp_path,
        cache_path=cache_path,
        captioner=fake_captioner,
        decoder=fake_decoder,
    )
    assert decoded_vids == []
    assert caption_calls == 0
    assert results2 == results


def test_cache_meta_mismatch_and_missing_meta_guard(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    durations = {"v_cached": 4.0, "v_new": 4.0}
    cache_path = tmp_path / "cache.jsonl"
    initial_line = json.dumps({"vid": "v_cached", "sentences": ["cached."]}) + "\n"
    cache_path.write_text(initial_line, encoding="utf-8")

    called = 0

    def fake_decoder(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t = np.arange(5, dtype=np.float32)
        return _synthetic_frames(5), t, t.copy()

    def fake_captioner(clip: np.ndarray, clip_times: np.ndarray) -> str:
        nonlocal called
        called += 1
        return "should not run."

    # 1. Missing cache_meta.json with an existing cache raises and does not append
    with pytest.raises(ValueError, match="cache_meta.json"):
        run_inference(
            ["v_cached", "v_new"], durations, tmp_path, cache_path, fake_captioner, decoder=fake_decoder
        )
    assert called == 0
    assert cache_path.read_text(encoding="utf-8") == initial_line

    # 2. Score-only helper still works on an old cache without meta and prints a warning
    assert read_cache_meta(cache_path) is None
    assert "WARNING" in capsys.readouterr().out

    # 3. Mismatched window_sec / max_frames names the differing fields and does not append
    write_cache_meta(cache_path, build_cache_meta(window_sec=32.0, max_frames=8))
    assert read_cache_meta(cache_path)["window_sec"] == 32.0
    with pytest.raises(ValueError, match="window_sec"):
        run_inference(
            ["v_cached", "v_new"],
            durations,
            tmp_path,
            cache_path,
            fake_captioner,
            window_sec=16.0,
            max_frames=8,
            decoder=fake_decoder,
        )
    with pytest.raises(ValueError, match="max_frames"):
        run_inference(
            ["v_cached", "v_new"],
            durations,
            tmp_path,
            cache_path,
            fake_captioner,
            window_sec=32.0,
            max_frames=4,
            decoder=fake_decoder,
        )
    assert called == 0
    assert cache_path.read_text(encoding="utf-8") == initial_line


def test_extract_results_handles_wrapped_and_bare_formats() -> None:
    bare = {"v1": [{"timestamp": [0.0, 4.0], "sentence": "a man runs."}]}
    wrapped = {"version": "VERSION 1.0", "external_data": {"used": False}, "results": bare}
    assert extract_results(bare) == bare
    assert extract_results(wrapped) == bare
