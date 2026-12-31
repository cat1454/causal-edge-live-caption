"""Unit tests for online_lvc_pt.action_clip_sources (labels, groups, holdout, frame sampling)."""

from __future__ import annotations

from pathlib import Path

from online_lvc_pt.action_clip_sources import (
    KEEP_CLASSES,
    make_clip,
    parse_hmdb_name,
    sample_indices,
)


def test_parse_hmdb_name_reads_group_and_meta() -> None:
    group, meta = parse_hmdb_name("April_09_brush_hair_u_nm_np1_ba_goo_0", "brush_hair")
    assert group == "April_09"
    assert meta == {"body": "u", "camera_motion": "nm", "people": "np1", "viewpoint": "ba", "quality": "goo"}


def test_hmdb_clips_of_one_movie_share_group_and_split() -> None:
    a = make_clip("hmdb51", Path("x/sit/Movie_A_sit_f_nm_np1_fr_med_0.avi"), "sit")
    b = make_clip("hmdb51", Path("x/sit/Movie_A_sit_f_nm_np1_fr_med_3.avi"), "sit")
    assert a.group == b.group == "hmdb51/Movie_A"
    assert a.split == b.split
    assert a.action == "sit_down"


def test_cctv_group_and_action_map() -> None:
    c = make_clip("cctv_har", Path("Videos/grab/UCFCRIME_Shoplifting012_grab_4.mp4"), "grab")
    assert c.group == "cctv_har/UCFCRIME_Shoplifting012"
    assert c.action == "pick_up" and c.meta == {"source": "UCFCRIME"}


def test_msr_holdout_by_subject() -> None:
    held = make_clip("msr_daily3d", Path("raw/stand up/a12_s10_e01_rgb.avi"), "stand up")
    kept = make_clip("msr_daily3d", Path("raw/stand up/a12_s03_e01_rgb.avi"), "stand up")
    assert held.split == "holdout" and kept.split == "train"
    assert held.action == "stand_up" and held.clip_id == "msr_daily3d__stand_up__a12_s10_e01_rgb"


def test_violent_classes_are_not_kept() -> None:
    for bad in ("gun", "hit", "struggle", "kick", "punch", "shoot_gun", "sword"):
        assert all(bad not in keep for keep in KEEP_CLASSES.values())


def test_sample_indices_short_and_long_clips() -> None:
    short, step_short = sample_indices(90, 30.0)  # 3 s clip -> whole clip
    long_, step_long = sample_indices(600, 30.0)  # 20 s clip -> centred 7 s window at 1 Hz
    assert short[0] == 0 and short[-1] == 89 and len(short) == 8
    assert abs(step_short - round(89 / 7 / 30, 3)) < 1e-9
    assert abs(step_long - 1.0) < 1e-6 and long_[0] == (600 - 211) // 2
    assert sample_indices(5, 30.0) == ([], 0.0)
