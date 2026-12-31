"""Tests for the v6 AVA strip-pass plan selection and the shared strip / coco_nearby helpers."""

from __future__ import annotations

import zipfile
from io import BytesIO

import numpy as np
import pytest

from online_lvc_pt.ava_tube_strips import coco_nearby, render_strip, select_steps_8
from scripts.build_pt_ava_v6_strip_plan import (
    check_train_only,
    restrict_to_feature_steps,
    select_capped,
)
from scripts.render_pt_ava_v6_strips_kaggle import load_plan, tube_rows_for_movie


def _cand(tid: str, vid: str = "v1", bucket: str = "eat", n: int = 8, split: str = "train") -> dict:
    return {"tube_id": tid, "video_id": vid, "bucket": bucket, "n_feat_steps": n, "split": split, "person_id": "1"}


def _box_row(ts: list[int]) -> dict:
    return {
        "tube_id": "t",
        "person_id": "7",
        "ts_list": ts,
        "boxes_norm": [[0.2, 0.2, 0.5, 0.8]] * len(ts),
    }


def test_select_steps_8_pads_short_and_subsamples_long() -> None:
    # Arrange
    short, long_ = list(range(5)), list(range(12))
    # Act
    padded, sub = select_steps_8(short), select_steps_8(long_)
    # Assert
    assert padded == [0, 1, 2, 3, 4, 4, 4, 4]
    assert len(sub) == 8 and sub[0] == 0 and sub[-1] == 11
    assert select_steps_8([0, 1, 2]) == []


def test_restrict_to_feature_steps_keeps_only_steps_with_features() -> None:
    # Arrange
    cand = {**_box_row([10, 11, 12, 13, 14]), "person_id": "7"}
    keys = {(10, "7"), (11, "7"), (13, "7"), (14, "7"), (12, "8")}
    # Act
    out = restrict_to_feature_steps(cand, keys)
    dropped = restrict_to_feature_steps(cand, {(10, "7"), (11, "7")})
    # Assert
    assert out is not None and out["ts_list"] == [10, 11, 13, 14] and out["n_feat_steps"] == 4
    assert len(out["boxes_norm"]) == 4 and cand["ts_list"] == [10, 11, 12, 13, 14]
    assert dropped is None


def test_select_capped_limits_per_movie_bucket_and_prefers_more_steps() -> None:
    # Arrange
    cands = [_cand(f"a{i}", n=4) for i in range(6)] + [_cand("full", n=8), _cand("b0", vid="v2")]
    # Act
    picked = select_capped(cands, cap=2, seed=42)
    again = select_capped(list(reversed(cands)), cap=2, seed=42)
    # Assert
    v1 = [c["tube_id"] for c in picked if c["video_id"] == "v1"]
    assert len(v1) == 2 and "full" in v1
    assert [c["tube_id"] for c in picked] == [c["tube_id"] for c in again]
    assert any(c["tube_id"] == "b0" for c in picked)


def test_check_train_only_raises_on_val_movie() -> None:
    # Arrange
    val = {f"val{i}" for i in range(64)}
    # Act / Assert
    check_train_only([_cand("ok")], val)
    with pytest.raises(RuntimeError, match="leak"):
        check_train_only([_cand("bad", vid="val3")], val)


def test_coco_nearby_counts_close_objects_only() -> None:
    # Arrange
    person = [100.0, 100.0, 150.0, 250.0]
    det = {
        "object_boxes": [[140, 150, 170, 180], [900, 900, 950, 950], [120, 120, 130, 130]],
        "object_labels": ["cup", "car", "phone"],
        "object_scores": [0.9, 0.9, 0.1],
    }
    # Act
    labels = coco_nearby([det, None, det], [person, person, person])
    # Assert
    assert labels == ["cup"]


def test_tube_rows_for_movie_writes_strip_and_ts8() -> None:
    # Arrange
    frames = {t: np.full((240, 320, 3), 120, dtype=np.uint8) for t in (10, 11, 12, 13, 14)}
    movie = {"video_id": "v1", "tubes": [_box_row([10, 11, 12, 13, 14]), {**_box_row([10, 11, 99]), "tube_id": "short"}]}
    buf = BytesIO()
    # Act
    with zipfile.ZipFile(buf, "w") as zf:
        rows, skipped = tube_rows_for_movie(movie, frames, {}, zf)
    # Assert
    assert skipped == 1 and len(rows) == 1
    assert rows[0]["ts8"] == [10, 11, 12, 13, 14, 14, 14, 14] and rows[0]["img_wh"] == [320, 240]
    with zipfile.ZipFile(buf) as zf:
        assert zf.namelist() == ["t.jpg"] and zf.read("t.jpg")[:2] == b"\xff\xd8"


def test_render_strip_is_448_square_jpeg() -> None:
    # Arrange
    import cv2

    frames = [np.zeros((480, 640, 3), dtype=np.uint8)] * 8
    boxes = [[200.0, 100.0, 300.0, 400.0]] * 8
    # Act
    jpg = render_strip(frames, boxes)
    # Assert
    img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (448, 448, 3)


def test_load_plan_reads_gzip_and_kaggle_decompressed_json(tmp_path) -> None:
    # Arrange
    import gzip
    import json

    plan = {"n_movies": 1, "movies": [{"video_id": "v1"}]}
    gz_path, json_path = tmp_path / "p.json.gz", tmp_path / "p.json"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        json.dump(plan, fh)
    json_path.write_text(json.dumps(plan), encoding="utf-8")
    # Act / Assert
    assert load_plan(gz_path) == plan
    assert load_plan(json_path) == plan
