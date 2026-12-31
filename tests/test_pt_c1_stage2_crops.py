"""CPU-only unit tests for Stage 2 person-crop recutting, gating, and Locked-Test isolation."""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from online_lvc_pt.c1_crop_recut import (
    CTX_PAD,
    EXCLUDED_LOCAL_REL,
    STEPS,
    TIGHT_PAD,
    TILE_SIZE,
    assert_no_media_in_package,
    crop_filename,
    evaluate_crop_gate,
    load_tr_va_rows,
    load_tube_webp,
    pack_tiles,
    render_clip_tile,
    render_tube_tiles,
    save_tube_webp,
    select_ava_tube_steps,
    summarize_cosines,
    tiles_to_clip_tensor,
    traj_to_boxes,
    unpack_tiles,
)
from online_lvc_pt.infra.clip_encoder import CLIP_MEAN, CLIP_STD, INPUT_SIZE
from online_lvc_pt.meva_crops import square_padded_box, trajectory_features
from scripts.build_pt_c1_stage2_crops_local import (
    read_charades_frames,
    read_local_frames,
)
from scripts.kaggle_pt_c1_stage2_crops_runner import (
    INDEX_REL,
    LOCAL_CROPS_REL,
    MANIFEST,
    SOURCES_REL,
    cut_all_remote_sources,
    merge_and_gate,
    unpack_and_verify,
)
from scripts.package_kaggle_pt_c1_stage2 import (
    DS_SLUG as STAGE2_DS_SLUG,
)
from scripts.package_kaggle_pt_c1_stage2 import (
    build_dataset as build_stage2_dataset,
)
from scripts.package_kaggle_pt_c1_stage2 import (
    build_kernel as build_stage2_kernel,
)
from scripts.package_kaggle_pt_c1_stage2_crops import (
    CHARADES_DS_SLUG,
    CROPS_ENTRYPOINTS,
    DS_SLUG,
    DS_SLUG_NOLOCAL,
    DS_TITLE_NOLOCAL,
    KERNEL_SLUG,
    assert_no_locked_test_in_package,
    build_dataset,
    build_kernel,
    collect_first_party_imports,
    verify_isolated_package_imports,
)
from tests.fresh_process import WIN_PYTEST_CLOSURE_REASON, run_body_in_fresh_process


def _reference_prep_clip_crop(frame_rgb: np.ndarray, box: tuple[int, int, int, int]) -> torch.Tensor:
    """Exact `_prep_clip_crop` formula from `scripts/colab_pt_ava_shard0_runner.py`."""
    fr_t = torch.from_numpy(np.ascontiguousarray(frame_rgb)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    x1, y1, x2, y2 = box
    crop = fr_t[:, :, y1:y2, x1:x2]
    h, w = crop.shape[-2:]
    sc = INPUT_SIZE / max(1, min(h, w))
    nh, nw = max(INPUT_SIZE, round(h * sc)), max(INPUT_SIZE, round(w * sc))
    res = F.interpolate(crop, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
    top, left = (nh - INPUT_SIZE) // 2, (nw - INPUT_SIZE) // 2
    mean = torch.tensor(CLIP_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, dtype=torch.float32).view(1, 3, 1, 1)
    return (res[:, :, top : top + INPUT_SIZE, left : left + INPUT_SIZE] - mean) / std


def test_webp_tile_pack_unpack_lossless_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(1234)
    tight = rng.integers(0, 256, size=(STEPS, TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)
    ctx = rng.integers(0, 256, size=(STEPS, TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)

    grid = pack_tiles(tight, ctx)
    assert grid.shape == (2 * TILE_SIZE, STEPS * TILE_SIZE, 3)
    assert grid.dtype == np.uint8
    t0, c0 = unpack_tiles(grid)
    assert np.array_equal(t0, tight)
    assert np.array_equal(c0, ctx)

    webp_path = tmp_path / crop_filename("tr", 42)
    save_tube_webp(webp_path, tight, ctx)
    rt_tight, rt_ctx = load_tube_webp(webp_path)
    assert np.array_equal(rt_tight, tight)
    assert np.array_equal(rt_ctx, ctx)


def test_render_clip_tile_matches_prep_clip_crop() -> None:
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(360, 480, 3), dtype=np.uint8)
    box = [112.4, 58.7, 236.2, 294.9]
    mean = np.asarray(CLIP_MEAN, dtype=np.float32)
    std = np.asarray(CLIP_STD, dtype=np.float32)

    for pad in (TIGHT_PAD, CTX_PAD):
        sq = square_padded_box(box, 480, 360, pad_ratio=pad)
        ref_norm = _reference_prep_clip_crop(frame, sq)[0].permute(1, 2, 0).numpy()
        ref_u8 = ((ref_norm * std + mean) * 255.0).round().clip(0, 255).astype(np.uint8)
        got_u8 = render_clip_tile(frame, box, pad_ratio=pad)
        assert got_u8.shape == (TILE_SIZE, TILE_SIZE, 3)
        assert got_u8.dtype == np.uint8
        assert int(np.abs(got_u8.astype(np.int16) - ref_u8.astype(np.int16)).max()) <= 1
        got_norm = tiles_to_clip_tensor(got_u8[None])[0].permute(1, 2, 0).numpy()
        assert float(np.abs(got_norm - ref_norm).max()) < 0.02


def test_trajectory_to_box_roundtrip_within_half_pixel() -> None:
    boxes = [
        [120.2, 80.5, 240.8, 360.1],
        [125.0, 82.0, 245.5, 362.4],
        [130.6, 85.1, 252.2, 365.0],
        [135.1, 84.3, 258.9, 368.8],
        [140.4, 88.2, 265.1, 370.2],
        [145.9, 90.0, 270.0, 372.6],
        [150.0, 91.5, 275.4, 375.1],
        [155.3, 93.2, 280.8, 378.0],
    ]
    for img_w, img_h in ((640, 480), (1920, 1080)):
        traj = trajectory_features(boxes, img_w, img_h)
        recovered = traj_to_boxes(traj, img_w, img_h)
        diff = np.abs(np.asarray(recovered) - np.asarray(boxes)).max()
        assert float(diff) < 0.5


def test_row_map_never_yields_locked_test(tmp_path: Path) -> None:
    rows = [
        {"part": "tr", "i": 0, "source": "ava", "tube_id": "a0", "video": "v0"},
        {"part": "va", "i": 0, "source": "meva", "tube_id": "m0", "video": "v1"},
        {"part": "te", "i": 0, "source": "local", "tube_id": "secret_te", "video": "place_F.mp4"},
        {"part": "ex", "i": 0, "source": "action_clip", "tube_id": "x0", "video": "v2"},
        {"part": "ho", "i": 0, "source": "action_clip", "tube_id": "h0", "video": "v3"},
        {"part": "wi", "i": 0, "source": "wimans", "tube_id": "w0", "video": "v4"},
    ]
    idx_path = tmp_path / "index.jsonl"
    idx_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    loaded = load_tr_va_rows(idx_path)
    assert [(r["part"], r["i"]) for r in loaded] == [("tr", 0), ("va", 0)]
    assert all(r["part"] in ("tr", "va") for r in loaded)


def _make_fake_rows() -> list[dict[str, Any]]:
    rows = []
    tr_i = 0
    for va_i, src in enumerate(("ava", "charades", "meva", "local")):
        for _ in range(3):
            rows.append({"part": "tr", "i": tr_i, "source": src, "tube_id": f"{src}_tr_{tr_i}", "video": "v"})
            tr_i += 1
        rows.append({"part": "va", "i": va_i, "source": src, "tube_id": f"{src}_va_{va_i}", "video": "v"})
    return rows


def test_runner_crop_gate_pass_and_stop(tmp_path: Path) -> None:
    rows = _make_fake_rows()

    def _cos_map(per_src: dict[str, float], bad_tr_key: tuple[str, int] | None = None) -> tuple[dict, dict]:
        tc, cc = {}, {}
        for r in rows:
            key = (r["part"], int(r["i"]))
            val = 0.70 if key == bad_tr_key else per_src[r["source"]]
            tc[key] = np.full((STEPS,), val, dtype=np.float32)
            cc[key] = np.full((STEPS,), val, dtype=np.float32)
        return tc, cc

    # PASS case (including one dropped train tube < 0.80 whose source median remains >= 0.90)
    tc_ok, cc_ok = _cos_map({"ava": 0.996, "meva": 0.997, "charades": 0.995, "local": 0.994}, bad_tr_key=("tr", 3))
    out_pass = tmp_path / "pass_out"
    check = merge_and_gate(rows, tc_ok, cc_ok, out_pass)
    assert check["gate"]["decision"] == "PASS"
    assert check["total_dropped_tr_below_080"] == 1
    assert (out_pass / "COSINE.npz").is_file()
    assert (out_pass / "CROP_CHECK.json").is_file()
    status = json.loads((out_pass / "STATUS.json").read_text(encoding="utf-8"))
    assert status["decision"] == "PASS"

    # STOP: MEVA below 0.99
    tc_meva, cc_meva = _cos_map({"ava": 0.996, "meva": 0.985, "charades": 0.995, "local": 0.994})
    assert evaluate_crop_gate(summarize_cosines(rows, tc_meva, cc_meva))["decision"] == "STOP"

    # STOP: AVA below 0.99
    tc_ava, cc_ava = _cos_map({"ava": 0.989, "meva": 0.997, "charades": 0.995, "local": 0.994})
    assert evaluate_crop_gate(summarize_cosines(rows, tc_ava, cc_ava))["decision"] == "STOP"

    # STOP: Charades below 0.90
    tc_ch, cc_ch = _cos_map({"ava": 0.996, "meva": 0.997, "charades": 0.89, "local": 0.994})
    assert evaluate_crop_gate(summarize_cosines(rows, tc_ch, cc_ch))["decision"] == "STOP"

    # STOP: missing source
    rows_no_ava = [r for r in rows if r["source"] != "ava"]
    assert evaluate_crop_gate(summarize_cosines(rows_no_ava, tc_ok, cc_ok))["decision"] == "STOP"


def _write_synthetic_cache_and_index(tmp_path: Path) -> tuple[Path, Path]:
    idx_rows = [
        {"part": "tr", "i": 0, "source": "ava", "tube_id": "ava_t0", "video": "v_ava"},
        {"part": "tr", "i": 1, "source": "meva", "tube_id": "meva_t0", "video": "v_meva"},
        {"part": "va", "i": 0, "source": "charades", "tube_id": "ch_v0", "video": "CH0.mp4"},
        {"part": "va", "i": 1, "source": "local", "tube_id": "loc_v0", "video": "loc.mp4"},
        {"part": "te", "i": 0, "source": "local", "tube_id": "LOCKED_SECRET", "video": "place_F.mp4"},
    ]
    index_path = tmp_path / "index.jsonl"
    index_path.write_text("".join(json.dumps(r) + "\n" for r in idx_rows), encoding="utf-8")

    models = tmp_path / "models"
    models.mkdir()
    np.savez(
        models / "n4_v5_packed_cache.npz",
        ns_tight_mean=np.zeros((1, 1, 1024), dtype=np.float32),
        ns_tight_std=np.ones((1, 1, 1024), dtype=np.float32),
        ns_ctx_mean=np.zeros((1, 1, 1024), dtype=np.float32),
        ns_ctx_std=np.ones((1, 1, 1024), dtype=np.float32),
        tr_t=np.zeros((2, STEPS, 1024), dtype=np.float16),
        tr_c=np.zeros((2, STEPS, 1024), dtype=np.float16),
        tr_tr=np.full((2, STEPS, 8), 0.5, dtype=np.float32),
        va_t_raw=np.zeros((2, STEPS, 1024), dtype=np.float16),
        va_c_raw=np.zeros((2, STEPS, 1024), dtype=np.float16),
        va_tr=np.full((2, STEPS, 8), 0.5, dtype=np.float32),
        te_t=np.ones((5, STEPS, 1024), dtype=np.float16),
        te_tr=np.ones((5, STEPS, 8), dtype=np.float32),
    )
    meta = {"tr_caps": ["a", "b"], "va_caps": ["c", "d"], "te_caps": ["LOCKED_CAPTION"] * 5}
    (models / "n4_v5_packed_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return index_path, models


def _write_synthetic_package_inputs(tmp_path: Path) -> dict[str, Path]:
    index_path, models = _write_synthetic_cache_and_index(tmp_path)
    ava_dir = tmp_path / "ava_plans"
    ava_dir.mkdir()
    ava_plan = {
        "movies": [{
            "video_id": "v_ava", "s3_file": "v_ava.mp4",
            "tubes": [{"tube_id": "ava_t0", "person_id": "p1", "ts_list": [900, 901, 902, 903],
                       "boxes_norm": [[0.1, 0.1, 0.4, 0.8]] * 4}],
        }]
    }
    with gzip.open(ava_dir / "ava_v22_shard0.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(ava_plan, fh)
    meva_gz = tmp_path / "meva_v4_candidates.json.gz"
    meva_plan = {
        "videos": [{
            "video_id": "v_meva", "s3_key": "k/v_meva.avi",
            "events": [{"tube_id": "meva_t0", "frame_indices": list(range(STEPS)),
                        "gt_frame_boxes": [[10.0, 10.0, 60.0, 120.0]] * STEPS}],
        }]
    }
    with gzip.open(meva_gz, "wt", encoding="utf-8") as fh:
        json.dump(meva_plan, fh)
    ch_man = tmp_path / "charades_v3_manifest.jsonl"
    ch_man.write_text(
        json.dumps({"tube_id": "ch_v0", "video_id": "CH0.mp4", "start_sec": 0.0, "end_sec": 3.0, "split": "val"}) + "\n"
        + json.dumps({"tube_id": "ch_te", "video_id": "TE.mp4", "start_sec": 0.0, "end_sec": 3.0, "split": "locked_test"}) + "\n",
        encoding="utf-8",
    )
    local_dir = tmp_path / "local_crops"
    zeros = np.zeros((STEPS, TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)
    save_tube_webp(local_dir / crop_filename("va", 1), zeros, zeros)
    return {"index": index_path, "models": models, "ava": ava_dir, "meva": meva_gz, "ch": ch_man, "local": local_dir}


def test_package_contains_zero_locked_test_and_verifies_sha256(tmp_path: Path) -> None:
    inp = _write_synthetic_package_inputs(tmp_path)
    ds_dir = tmp_path / "inputs" / "ds_out"
    kernel_dir = tmp_path / "kernel_out"
    info = build_dataset(
        ds_dir=ds_dir,
        index_path=inp["index"],
        models_src=inp["models"],
        ava_plans_dir=inp["ava"],
        meva_cands_path=inp["meva"],
        charades_manifest=inp["ch"],
        local_crops_dir=inp["local"],
    )
    assert info["rows_tr_va"] == 4
    assert info["local_crops"] == 1
    assert_no_locked_test_in_package(ds_dir)

    for p in sorted(ds_dir.rglob("*")):
        if p.is_file() and p.suffix in (".jsonl", ".json") and p.name != MANIFEST:
            txt = p.read_text(encoding="utf-8")
            assert "LOCKED_SECRET" not in txt
            assert "LOCKED_CAPTION" not in txt

    work = unpack_and_verify(ds_dir.parent, tmp_path / "unpacked")
    assert (work / MANIFEST).is_file()
    assert SOURCES_REL == "data/stage2_sources.json"
    sources = json.loads((work / SOURCES_REL).read_text(encoding="utf-8"))
    assert set(sources) == {"ava", "meva", "charades"}
    assert list(ds_dir.rglob("*.gz")) == []

    (ds_dir / "data/index_tr_va.jsonl").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="sha256"):
        unpack_and_verify(ds_dir.parent, tmp_path / "unpacked_bad")

    ds_meta = json.loads((ds_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert ds_meta["id"] == f"pipilegend/{DS_SLUG}" == "pipilegend/pbl6-c1-stage2-crops-v2"
    assert ds_meta["title"] == "PBL6 C1 stage2 crops v2"
    assert ds_meta["title"].lower().replace(" ", "-") == ds_meta["id"].split("/", 1)[1]

    k_dir = build_kernel(kernel_dir=kernel_dir)
    assert list(k_dir.rglob("*.gz")) == []
    k_meta = json.loads((k_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert k_meta["id"].endswith(f"/{KERNEL_SLUG}")
    assert k_meta["title"] == "PBL6 PT C1 stage2 crops"
    assert k_meta["title"].lower().replace(" ", "-") == k_meta["id"].split("/", 1)[1]
    assert k_meta["is_private"] is True and k_meta["enable_gpu"] is True and k_meta["enable_internet"] is True
    assert k_meta["dataset_sources"] == [ds_meta["id"], CHARADES_DS_SLUG]


def test_synthetic_video_readers_and_ava_step_select(tmp_path: Path) -> None:
    vid_path = tmp_path / "synth.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for i in range(45):
        frame = np.full((120, 160, 3), (i * 5) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    ch_frames = read_charades_frames(vid_path, 0.5, 3.5)
    loc_frames = read_local_frames(vid_path, 0.0, 4.0, sample_fps=2.0)
    assert len(ch_frames) == STEPS and ch_frames[0].shape == (120, 160, 3)
    assert len(loc_frames) == STEPS and loc_frames[0].shape == (120, 160, 3)

    boxes = [[20.0, 15.0, 100.0, 110.0]] * STEPS
    tight, ctx = render_tube_tiles(ch_frames, boxes)
    assert tight.shape == (STEPS, TILE_SIZE, TILE_SIZE, 3)
    assert ctx.shape == (STEPS, TILE_SIZE, TILE_SIZE, 3)

    ts_short, bn_short = select_ava_tube_steps([900, 901, 902, 903], [[0.1, 0.2, 0.5, 0.9]] * 4)
    assert ts_short == [900, 901, 902, 903, 903, 903, 903, 903]
    assert len(bn_short) == STEPS
    ts_long, bn_long = select_ava_tube_steps(list(range(900, 912)), [[0.1, 0.2, 0.5, 0.9]] * 12)
    assert ts_long[0] == 900 and ts_long[-1] == 911 and len(bn_long) == STEPS


def _crops_package_isolated_imports_all_closure_modules_body(tmp_path: Path) -> None:
    inp = _write_synthetic_package_inputs(tmp_path)
    ds_dir = tmp_path / "pkg_crops"
    build_dataset(
        ds_dir=ds_dir,
        index_path=inp["index"],
        models_src=inp["models"],
        ava_plans_dir=inp["ava"],
        meva_cands_path=inp["meva"],
        charades_manifest=inp["ch"],
        local_crops_dir=inp["local"],
    )
    closure = collect_first_party_imports(CROPS_ENTRYPOINTS)
    for expected in (
        "scratch_caption.common",
        "scripts.fetch_meva_kf1_subset",
        "scripts.extract_pt_ava_v22_kaggle",
        "scripts.extract_and_label_pt_n4_v4_meva8b_kaggle",
        "scripts.extract_and_label_pt_n4_v3_kaggle",
        "scripts.build_pt_c1_stage2_crops_local",
        "online_lvc_pt.infra.clip_encoder",
    ):
        assert expected in closure
        assert (ds_dir / closure[expected]).is_file()
    assert not (ds_dir / "third_party").exists()
    assert not any("soda" in p.parts for p in ds_dir.rglob("*"))

    ok = verify_isolated_package_imports(ds_dir, list(closure))
    assert ok.returncode == 0, f"Isolated import failed:\nSTDOUT:\n{ok.stdout}\nSTDERR:\n{ok.stderr}"

    (ds_dir / "scratch_caption/common.py").unlink()
    bad = verify_isolated_package_imports(ds_dir, ["scripts.fetch_meva_kf1_subset"])
    assert bad.returncode != 0 and "ModuleNotFoundError" in bad.stderr


def _write_interspersed_local_inputs(tmp_path: Path) -> dict[str, Path]:
    idx_rows = [
        {"part": "tr", "i": 0, "source": "ava", "tube_id": "ava_t0", "video": "v_ava"},
        {"part": "tr", "i": 1, "source": "local", "tube_id": "loc_t0", "video": "loc_tr.mp4"},
        {"part": "tr", "i": 2, "source": "meva", "tube_id": "meva_t0", "video": "v_meva"},
        {"part": "va", "i": 0, "source": "charades", "tube_id": "ch_v0", "video": "CH0.mp4"},
        {"part": "va", "i": 1, "source": "local", "tube_id": "loc_v0", "video": "loc_va.mp4"},
        {"part": "va", "i": 2, "source": "ava", "tube_id": "ava_v0", "video": "v_ava"},
        {"part": "te", "i": 0, "source": "local", "tube_id": "LOCKED_SECRET", "video": "place_F.mp4"},
    ]
    index_path = tmp_path / "index.jsonl"
    index_path.write_text("".join(json.dumps(r) + "\n" for r in idx_rows), encoding="utf-8")
    models = tmp_path / "models"
    models.mkdir()
    tr_t = np.stack([np.full((STEPS, 1024), float(k), dtype=np.float16) for k in range(3)])
    va_t = np.stack([np.full((STEPS, 1024), float(10 + k), dtype=np.float16) for k in range(3)])
    np.savez(
        models / "n4_v5_packed_cache.npz",
        ns_tight_mean=np.zeros((1, 1, 1024), dtype=np.float32), ns_tight_std=np.ones((1, 1, 1024), dtype=np.float32),
        ns_ctx_mean=np.zeros((1, 1, 1024), dtype=np.float32), ns_ctx_std=np.ones((1, 1, 1024), dtype=np.float32),
        ns_pose_mean=np.zeros((1, 1, 93), dtype=np.float32), ns_pose_std=np.ones((1, 1, 93), dtype=np.float32),
        tr_t=tr_t, tr_c=tr_t, tr_p=np.zeros((3, STEPS, 93), dtype=np.float16),
        tr_tr=np.full((3, STEPS, 8), 0.5, dtype=np.float32), tr_co=np.zeros((3, 15), dtype=np.float32),
        tr_cl=np.arange(3, dtype=np.int64),
        va_t_raw=va_t, va_c_raw=va_t, va_p_raw=np.zeros((3, STEPS, 93), dtype=np.float16),
        va_t=va_t, va_c=va_t, va_p=np.zeros((3, STEPS, 93), dtype=np.float16),
        va_tr=np.full((3, STEPS, 8), 0.5, dtype=np.float32), va_co=np.zeros((3, 15), dtype=np.float32),
        va_cl=np.arange(3, dtype=np.int64),
        te_t=np.ones((2, STEPS, 1024), dtype=np.float16), te_tr=np.ones((2, STEPS, 8), dtype=np.float32),
    )
    meta = {
        "mix_summary": {"train_total": 3, "fixed_val_total": 3, "locked_test_total": 2},
        "tr_caps": ["cap_ava_tr", "cap_loc_tr", "cap_meva_tr"],
        "va_caps": ["cap_ch_va", "cap_loc_va", "cap_ava_va"],
        "te_caps": ["LOCKED_CAPTION"] * 2,
    }
    (models / "n4_v5_packed_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    ava_dir = tmp_path / "ava_plans"
    ava_dir.mkdir()
    ava_plan = {
        "movies": [{
            "video_id": "v_ava", "s3_file": "v_ava.mp4",
            "tubes": [
                {"tube_id": "ava_t0", "person_id": "p1", "ts_list": [900, 901], "boxes_norm": [[0.1, 0.1, 0.4, 0.8]] * 2},
                {"tube_id": "ava_v0", "person_id": "p2", "ts_list": [902, 903], "boxes_norm": [[0.2, 0.2, 0.5, 0.9]] * 2},
            ],
        }]
    }
    with gzip.open(ava_dir / "ava_v22_shard0.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(ava_plan, fh)
    meva_gz = tmp_path / "meva_v4_candidates.json.gz"
    with gzip.open(meva_gz, "wt", encoding="utf-8") as fh:
        json.dump({"videos": [{"video_id": "v_meva", "s3_key": "k/v.avi", "events": [
            {"tube_id": "meva_t0", "frame_indices": list(range(STEPS)), "gt_frame_boxes": [[10.0, 10.0, 60.0, 120.0]] * STEPS},
        ]}]}, fh)
    ch_man = tmp_path / "charades_v3_manifest.jsonl"
    ch_man.write_text(json.dumps({"tube_id": "ch_v0", "video_id": "CH0.mp4", "start_sec": 0.0, "end_sec": 3.0, "split": "val"}) + "\n", encoding="utf-8")
    local_dir = tmp_path / "local_crops"
    zeros = np.zeros((STEPS, TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)
    save_tube_webp(local_dir / crop_filename("tr", 1), zeros, zeros)
    save_tube_webp(local_dir / crop_filename("va", 1), zeros, zeros)
    crit = tmp_path / "CRITERIA_STAGE2.json"
    crit.write_text('{"ok": true}\n', encoding="utf-8")
    return {"index": index_path, "models": models, "ava": ava_dir, "meva": meva_gz, "ch": ch_man, "local": local_dir, "crit": crit}


def test_exclude_local_both_packages_consistent_no_media_and_default_unchanged(tmp_path: Path) -> None:
    inp = _write_interspersed_local_inputs(tmp_path)
    crops_def, crops_nl = tmp_path / "crops_def", tmp_path / "crops_nl"
    s2_def, s2_nl = tmp_path / "s2_def", tmp_path / "s2_nl"
    kw_crops = {
        "index_path": inp["index"], "models_src": inp["models"], "ava_plans_dir": inp["ava"],
        "meva_cands_path": inp["meva"], "charades_manifest": inp["ch"], "local_crops_dir": inp["local"],
    }
    info_def = build_dataset(ds_dir=crops_def, **kw_crops)
    info_nl = build_dataset(ds_dir=crops_nl, exclude_local=True, **kw_crops)
    build_stage2_dataset(ds_dir=s2_def, cache_src=inp["models"], criteria_path=inp["crit"], index_path=inp["index"])
    build_stage2_dataset(ds_dir=s2_nl, cache_src=inp["models"], criteria_path=inp["crit"], index_path=inp["index"], exclude_local=True)

    # Default builds remain unchanged
    assert info_def["rows_tr_va"] == 6 and info_def["local_crops"] == 2
    assert (crops_def / LOCAL_CROPS_REL).is_dir() and not (crops_def / EXCLUDED_LOCAL_REL).exists()
    assert "exclude_local" not in json.loads((crops_def / MANIFEST).read_text(encoding="utf-8"))
    assert not (s2_def / EXCLUDED_LOCAL_REL).exists()
    assert "exclude_local" not in json.loads((s2_def / MANIFEST).read_text(encoding="utf-8"))
    assert len(json.loads((s2_def / "output/pt_n4_v5/models/n4_v5_packed_meta.json").read_text(encoding="utf-8"))["tr_caps"]) == 3

    # Both nolocal packages: zero forbidden media extensions, zero local rows, matching row sets & cache
    bad_exts = {".webp", ".jpg", ".jpeg", ".png", ".bmp", ".gif", ".mp4", ".avi", ".mkv", ".npy", ".npy-images"}
    for pkg in (crops_nl, s2_nl):
        assert_no_locked_test_in_package(pkg)
        assert not (pkg / LOCAL_CROPS_REL).exists()
        assert [p for p in pkg.rglob("*") if p.is_file() and p.suffix.lower() in bad_exts] == []
        mf = json.loads((pkg / MANIFEST).read_text(encoding="utf-8"))
        assert mf.get("exclude_local") is True
        rows = load_tr_va_rows(pkg / INDEX_REL)
        assert all(r["source"] != "local" for r in rows)
        assert [(r["part"], r["i"], r["tube_id"]) for r in rows] == [
            ("tr", 0, "ava_t0"), ("tr", 1, "meva_t0"), ("va", 0, "ch_v0"), ("va", 1, "ava_v0"),
        ]

    assert info_nl["local_crops"] == 0 and info_nl["rows_tr_va"] == 4
    assert (crops_nl / INDEX_REL).read_text(encoding="utf-8") == (s2_nl / INDEX_REL).read_text(encoding="utf-8")
    excl_c = json.loads((crops_nl / EXCLUDED_LOCAL_REL).read_text(encoding="utf-8"))
    excl_s = json.loads((s2_nl / EXCLUDED_LOCAL_REL).read_text(encoding="utf-8"))
    assert excl_c == excl_s
    assert excl_c["counts"] == {"tr": 1, "va": 1, "total": 2}
    assert excl_c["tr_tube_ids"] == ["loc_t0"] and excl_c["va_tube_ids"] == ["loc_v0"]

    m_rel = "output/pt_n4_v5/models/n4_v5_packed_meta.json"
    z_rel = "output/pt_n4_v5/models/n4_v5_packed_cache.npz"
    mc, ms = json.loads((crops_nl / m_rel).read_text(encoding="utf-8")), json.loads((s2_nl / m_rel).read_text(encoding="utf-8"))
    assert mc == ms and mc["tr_caps"] == ["cap_ava_tr", "cap_meva_tr"] and mc["va_caps"] == ["cap_ch_va", "cap_ava_va"]
    with np.load(crops_nl / z_rel, allow_pickle=False) as zc, np.load(s2_nl / z_rel, allow_pickle=False) as zs:
        assert zc["tr_t"].shape[0] == zs["tr_t"].shape[0] == 2
        assert zc["va_t_raw"].shape[0] == zs["va_t_raw"].shape[0] == 2
        assert np.array_equal(zc["tr_t"], zs["tr_t"]) and np.array_equal(zc["va_t_raw"], zs["va_t_raw"])
        assert float(zc["tr_t"][1, 0, 0]) == 2.0 and float(zc["va_t_raw"][1, 0, 0]) == 12.0

    # Metadata ids/titles/dataset_sources
    dm_c = json.loads((crops_nl / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert dm_c["id"] == f"pipilegend/{DS_SLUG_NOLOCAL}" == "pipilegend/pbl6-c1-stage2-crops-nolocal"
    assert dm_c["title"] == DS_TITLE_NOLOCAL == "PBL6 C1 stage2 crops nolocal"
    k_c = build_kernel(kernel_dir=tmp_path / "k_crops_nl", exclude_local=True)
    km_c = json.loads((k_c / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert km_c["dataset_sources"] == [dm_c["id"], CHARADES_DS_SLUG]

    dm_s = json.loads((s2_nl / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert dm_s["id"] == f"pipilegend/{STAGE2_DS_SLUG}" == "pipilegend/pbl6-c1-stage2-cliptune"
    k_s = build_stage2_kernel(kernel_dir=tmp_path / "k_s2_nl")
    assert json.loads((k_s / "kernel-metadata.json").read_text(encoding="utf-8"))["dataset_sources"] == [dm_s["id"]]

    # Guard rejects forbidden extension even if added manually
    probe_dir = tmp_path / "media_guard"
    probe_dir.mkdir()
    (probe_dir / "x.npy-images").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="image/video"):
        assert_no_media_in_package(probe_dir)


def test_crops_runner_accepts_nolocal_package_without_local_tubes(tmp_path: Path) -> None:
    rows = [r for r in _make_fake_rows() if r["source"] != "local"]
    tr_i = va_i = 0
    compact = []
    for r in rows:
        if r["part"] == "tr":
            compact.append({**r, "i": tr_i})
            tr_i += 1
        else:
            compact.append({**r, "i": va_i})
            va_i += 1
    tc = {(r["part"], r["i"]): np.full((STEPS,), 0.996, dtype=np.float32) for r in compact}
    cc = {(r["part"], r["i"]): np.full((STEPS,), 0.996, dtype=np.float32) for r in compact}

    check_nl = merge_and_gate(compact, tc, cc, tmp_path / "nl_out", exclude_local=True)
    assert check_nl["gate"]["decision"] == "PASS" and check_nl["exclude_local"] is True
    assert "local" not in check_nl["by_source"]
    assert merge_and_gate(compact, tc, cc, tmp_path / "def_out", exclude_local=False)["gate"]["decision"] == "STOP"
    no_ava_rows = [r for r in compact if r["source"] != "ava"]
    no_ava, tc_na, cc_na = [], {}, {}
    nt = nv = 0
    for r in no_ava_rows:
        ni = nt if r["part"] == "tr" else nv
        if r["part"] == "tr":
            nt += 1
        else:
            nv += 1
        no_ava.append({**r, "i": ni})
        tc_na[(r["part"], ni)] = np.full((STEPS,), 0.996, dtype=np.float32)
        cc_na[(r["part"], ni)] = np.full((STEPS,), 0.996, dtype=np.float32)
    assert merge_and_gate(no_ava, tc_na, cc_na, tmp_path / "no_ava_out", exclude_local=True)["gate"]["decision"] == "STOP"

    work = tmp_path / "work_nl"
    (work / "data").mkdir(parents=True)
    (work / "output/pt_n4_v5/models").mkdir(parents=True)
    (work / MANIFEST).write_text(json.dumps({"exclude_local": True, "sha256": {}}), encoding="utf-8")
    (work / SOURCES_REL).write_text(json.dumps({"ava": [], "meva": [], "charades": []}), encoding="utf-8")
    np.savez(
        work / "output/pt_n4_v5/models/n4_v5_packed_cache.npz",
        tr_tr=np.zeros((1, STEPS, 8), dtype=np.float32), va_tr=np.zeros((1, STEPS, 8), dtype=np.float32),
    )
    failed, stopped = cut_all_remote_sources(work, tmp_path / "empty_inputs", tmp_path / "out_crops", time.monotonic(), 600.0)
    assert failed == [] and stopped is False and list((tmp_path / "out_crops").glob("*")) == []


@pytest.mark.skipif(sys.platform == "win32", reason=WIN_PYTEST_CLOSURE_REASON)
def test_crops_package_isolated_imports_all_closure_modules(tmp_path: Path) -> None:
    run_body_in_fresh_process('tests.test_pt_c1_stage2_crops', '_crops_package_isolated_imports_all_closure_modules_body', tmp_path)
