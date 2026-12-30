"""Unit tests for stable person identity registry and live_pipeline gap/chunking integration."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import torch

from online_lvc_pt.infra.pose_vitpose import POSE_RAW_DIM
from online_lvc_pt.infra.track_identity import IdentityConfig, TrackIdentityRegistry
from online_lvc_pt.live_pipeline import (
    MAX_CONTIGUOUS_TICK_GAP_SEC,
    LivePerPersonPipeline,
    LiveStreamState,
    _TrackHistory,
)
from online_lvc_pt.r2_interaction import R2_INTERACTION_CLASSES
from online_lvc_pt.r3_attributes import R3_CARRY_ATTRS
from online_lvc_pt.r4_state_model import R4Config

ROOT = Path(__file__).resolve().parents[1]
IMG_W, IMG_H = 640, 480


def _det(raw_id: int, box: list[float], score: float = 0.9) -> dict[str, Any]:
    return {
        "track_id": raw_id,
        "box_xyxy": np.array(box, dtype=np.float32),
        "score": score,
        "hits": 1,
        "age": 1,
    }


def _unit_vec(seed: int, dim: int = 16) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=dim).astype(np.float32)
    return v / float(np.linalg.norm(v))


def _mix_cos(base: np.ndarray, target_cos: float, seed: int = 99) -> np.ndarray:
    """Return a unit vector whose cosine similarity with `base` is `target_cos`."""
    orth = _unit_vec(seed, len(base))
    orth = orth - float(np.dot(orth, base)) * base
    orth = orth / float(np.linalg.norm(orth))
    sin_part = float(np.sqrt(max(0.0, 1.0 - target_cos * target_cos)))
    vec = target_cos * base + sin_part * orth
    return (vec / float(np.linalg.norm(vec))).astype(np.float32)


def test_track_identity_has_no_torch_import() -> None:
    src = (ROOT / "online_lvc_pt" / "infra" / "track_identity.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("torch")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("torch")


def test_id_kept_through_6s_occlusion_with_embeddings() -> None:
    reg = TrackIdentityRegistry()
    emb = _unit_vec(1)
    box = [280.0, 180.0, 340.0, 320.0]

    out0 = reg.assign([_det(10, box)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    assert out0[0]["track_id"] == 1
    assert out0[0]["raw_track_id"] == 10
    assert out0[0]["first_seen_sec"] == 0.0
    assert out0[0]["reacquired"] is False
    reg.observe_embedding(1, emb)

    # Disappear for 6 seconds in the middle of the frame
    reg.assign([], ts_sec=3.0, img_w=IMG_W, img_h=IMG_H)
    re_emb = _mix_cos(emb, 0.92, seed=2)
    out1 = reg.assign(
        [_det(20, [295.0, 182.0, 355.0, 322.0])],
        ts_sec=6.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda boxes: np.stack([re_emb for _ in boxes], axis=0),
    )
    assert out1[0]["track_id"] == 1
    assert out1[0]["raw_track_id"] == 20
    assert out1[0]["first_seen_sec"] == 0.0
    assert out1[0]["reacquired"] is True


def test_id_kept_through_2s_without_embeddings() -> None:
    reg = TrackIdentityRegistry()
    box = [200.0, 150.0, 260.0, 290.0]
    out0 = reg.assign([_det(1, box)], ts_sec=1.0, img_w=IMG_W, img_h=IMG_H)
    assert out0[0]["track_id"] == 1

    reg.assign([], ts_sec=2.0, img_w=IMG_W, img_h=IMG_H)
    out1 = reg.assign([_det(2, [215.0, 150.0, 275.0, 290.0])], ts_sec=3.0, img_w=IMG_W, img_h=IMG_H)
    assert out1[0]["track_id"] == 1
    assert out1[0]["reacquired"] is True


def test_missing_embedding_blocks_match_beyond_5s() -> None:
    reg = TrackIdentityRegistry()
    box = [200.0, 150.0, 260.0, 290.0]
    reg.assign([_det(1, box)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    out = reg.assign([_det(2, box)], ts_sec=6.0, img_w=IMG_W, img_h=IMG_H)
    assert out[0]["track_id"] == 2
    assert out[0]["reacquired"] is False


def test_two_people_crossing_hidden_clearly_separated_keep_ids() -> None:
    reg = TrackIdentityRegistry()
    emb_a = _unit_vec(10)
    emb_b = _mix_cos(emb_a, 0.1, seed=11)
    box_a = [160.0, 160.0, 210.0, 280.0]
    box_b = [360.0, 160.0, 410.0, 280.0]

    out0 = reg.assign([_det(1, box_a), _det(2, box_b)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    assert [r["track_id"] for r in out0] == [1, 2]
    reg.observe_embedding(1, emb_a)
    reg.observe_embedding(2, emb_b)

    # Both hidden briefly, then both reappear clearly separated near their prior positions
    reg.assign([], ts_sec=1.0, img_w=IMG_W, img_h=IMG_H)
    new_a = [175.0, 160.0, 225.0, 280.0]
    new_b = [345.0, 160.0, 395.0, 280.0]
    out1 = reg.assign(
        [_det(30, new_b), _det(31, new_a)],
        ts_sec=3.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda boxes: np.stack(
            [_mix_cos(emb_b, 0.94, seed=12) if b[0] > 250 else _mix_cos(emb_a, 0.94, seed=13) for b in boxes],
            axis=0,
        ),
    )
    by_raw = {r["raw_track_id"]: r for r in out1}
    assert by_raw[31]["track_id"] == 1 and by_raw[31]["reacquired"] is True
    assert by_raw[30]["track_id"] == 2 and by_raw[30]["reacquired"] is True


def test_two_equally_plausible_candidates_spawn_new_id() -> None:
    reg = TrackIdentityRegistry()
    emb = _unit_vec(21)
    box = [260.0, 160.0, 320.0, 300.0]

    reg.assign([_det(1, box), _det(2, box)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    reg.observe_embedding(1, emb)
    reg.observe_embedding(2, emb)

    reg.assign([], ts_sec=1.0, img_w=IMG_W, img_h=IMG_H)
    out = reg.assign(
        [_det(3, box)],
        ts_sec=2.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda boxes: np.stack([emb for _ in boxes], axis=0),
    )
    assert out[0]["track_id"] == 3
    assert out[0]["reacquired"] is False


def test_person_walks_out_left_edge_and_another_enters_gets_new_id() -> None:
    reg = TrackIdentityRegistry()
    emb = _unit_vec(31)
    # Person stays present >= 3.0 s, then walks left toward and touches the left edge at > 0.15 box heights/s
    steps = [
        (0.0, [80.0, 180.0, 140.0, 300.0]),
        (2.5, [80.0, 180.0, 140.0, 300.0]),
        (3.0, [40.0, 180.0, 100.0, 300.0]),
        (3.5, [2.0, 180.0, 62.0, 300.0]),
    ]
    for ts_sec, box in steps:
        out = reg.assign([_det(1, box)], ts_sec=ts_sec, img_w=IMG_W, img_h=IMG_H)
        assert out[0]["track_id"] == 1
        reg.observe_embedding(1, emb)

    # Missing for >= 1.0 s, then another person enters at the left edge
    out_new = reg.assign(
        [_det(2, [4.0, 180.0, 64.0, 300.0])],
        ts_sec=5.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda b: np.stack([emb for _ in b], axis=0),
    )
    assert out_new[0]["track_id"] == 2
    assert out_new[0]["reacquired"] is False
    roster = {r["track_id"]: r for r in reg.roster(5.0)}
    assert roster[1]["status"] == "left"
    assert roster[2]["status"] == "visible"


def test_seated_person_cut_by_bottom_edge_hidden_10s_keeps_id() -> None:
    reg = TrackIdentityRegistry()
    emb = _unit_vec(41)
    box = [260.0, 260.0, 380.0, 480.0]  # touching bottom edge, stationary
    for t in (0.0, 1.0, 2.0, 3.0):
        reg.assign([_det(1, box)], ts_sec=t, img_w=IMG_W, img_h=IMG_H)
        reg.observe_embedding(1, emb)

    # Hidden for 10 s; must stay occluded (not "left") and reacquire with embedding
    reg.assign([], ts_sec=7.0, img_w=IMG_W, img_h=IMG_H)
    roster_mid = {r["track_id"]: r for r in reg.roster(7.0)}
    assert roster_mid[1]["status"] == "occluded"

    out = reg.assign(
        [_det(2, box)],
        ts_sec=13.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda b: np.stack([_mix_cos(emb, 0.90, seed=42) for _ in b], axis=0),
    )
    assert out[0]["track_id"] == 1
    assert out[0]["reacquired"] is True


def test_appearance_below_veto_spawns_new_id() -> None:
    box = [250.0, 150.0, 310.0, 290.0]
    for gap, cos_below, cos_above in ((2.0, 0.74, 0.76), (10.0, 0.82, 0.84), (45.0, 0.87, 0.89)):
        reg_bad = TrackIdentityRegistry()
        emb = _unit_vec(50)
        reg_bad.assign([_det(1, box)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
        reg_bad.observe_embedding(1, emb)
        bad_emb = _mix_cos(emb, cos_below, seed=51)
        out_bad = reg_bad.assign(
            [_det(2, box)],
            ts_sec=gap,
            img_w=IMG_W,
            img_h=IMG_H,
            embed_fn=lambda b, v=bad_emb: np.stack([v for _ in b], axis=0),
        )
        assert out_bad[0]["track_id"] == 2, f"Expected veto for gap={gap}, cos={cos_below}"

        reg_ok = TrackIdentityRegistry()
        reg_ok.assign([_det(1, box)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
        reg_ok.observe_embedding(1, emb)
        good_emb = _mix_cos(emb, cos_above, seed=52)
        out_ok = reg_ok.assign(
            [_det(2, box)],
            ts_sec=gap,
            img_w=IMG_W,
            img_h=IMG_H,
            embed_fn=lambda b, v=good_emb: np.stack([v for _ in b], axis=0),
        )
        assert out_ok[0]["track_id"] == 1, f"Expected match for gap={gap}, cos={cos_above}"


def test_too_far_for_gap_spawns_new_id() -> None:
    reg = TrackIdentityRegistry()
    emb = _unit_vec(60)
    # Box height = 100; at gap = 1.0s allowed reach = 0.6 + 0.8*1.0 = 1.4 heights = 140 px
    reg.assign([_det(1, [100.0, 150.0, 150.0, 250.0])], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    reg.observe_embedding(1, emb)
    out = reg.assign(
        [_det(2, [350.0, 150.0, 400.0, 250.0])],
        ts_sec=1.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda b: np.stack([emb for _ in b], axis=0),
    )
    assert out[0]["track_id"] == 2


def test_after_max_gap_sec_becomes_left() -> None:
    cfg = IdentityConfig(max_gap_sec=120.0)
    reg = TrackIdentityRegistry(cfg)
    emb = _unit_vec(70)
    box = [250.0, 150.0, 310.0, 290.0]
    reg.assign([_det(1, box)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    reg.assign([_det(1, box)], ts_sec=3.0, img_w=IMG_W, img_h=IMG_H)
    reg.observe_embedding(1, emb)

    out = reg.assign(
        [_det(2, box)],
        ts_sec=124.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda b: np.stack([emb for _ in b], axis=0),
    )
    assert out[0]["track_id"] == 2
    roster = {r["track_id"]: r for r in reg.roster(124.0)}
    assert roster[1]["status"] == "left"


def test_two_new_tracks_cannot_take_one_identity() -> None:
    reg = TrackIdentityRegistry()
    emb = _unit_vec(80)
    box = [260.0, 160.0, 320.0, 300.0]
    reg.assign([_det(1, box)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    reg.observe_embedding(1, emb)

    # Track 2 is close with matching embedding, track 3 is farther away with different embedding
    other_emb = _mix_cos(emb, 0.2, seed=81)
    out = reg.assign(
        [_det(2, [265.0, 160.0, 325.0, 300.0]), _det(3, [340.0, 160.0, 400.0, 300.0])],
        ts_sec=1.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda boxes: np.stack([emb if b[0] < 300 else other_emb for b in boxes], axis=0),
    )
    ids = [r["track_id"] for r in out]
    assert len(set(ids)) == 2
    assert set(ids) == {1, 2}


def test_old_raw_id_reappearing_after_rebinding_no_duplicate_person_ids() -> None:
    reg = TrackIdentityRegistry()
    emb = _unit_vec(90)
    box = [260.0, 160.0, 320.0, 300.0]
    reg.assign([_det(10, box)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    reg.observe_embedding(1, emb)

    # Raw 10 briefly missed; raw 11 rebinds person 1
    out1 = reg.assign(
        [_det(11, box)],
        ts_sec=1.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda b: np.stack([emb for _ in b], axis=0),
    )
    assert out1[0]["track_id"] == 1 and out1[0]["reacquired"] is True

    # Old raw 10 reappears alongside raw 11 -> must get a fresh person ID, no duplicates
    out2 = reg.assign([_det(10, box), _det(11, box)], ts_sec=2.0, img_w=IMG_W, img_h=IMG_H)
    ids = [r["track_id"] for r in out2]
    assert len(ids) == 2 and len(set(ids)) == 2
    by_raw = {r["raw_track_id"]: r["track_id"] for r in out2}
    assert by_raw[11] == 1 and by_raw[10] == 2


def test_embed_fn_not_called_without_candidates_and_at_most_once() -> None:
    reg = TrackIdentityRegistry()
    calls: list[int] = []

    def _embed(boxes: list[Any]) -> np.ndarray:
        calls.append(len(boxes))
        return np.stack([_unit_vec(100 + i) for i in range(len(boxes))], axis=0)

    # First frame: no occluded candidates -> embed_fn must not be called
    reg.assign([_det(1, [100.0, 100.0, 150.0, 200.0])], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H, embed_fn=_embed)
    assert calls == []

    # Second frame: new raw ID far away from occluded person 1 -> fails place gate -> not called
    reg.assign([_det(2, [550.0, 350.0, 600.0, 450.0])], ts_sec=0.5, img_w=IMG_W, img_h=IMG_H, embed_fn=_embed)
    assert calls == []

    # Third frame: two new raw IDs near occluded person 1 -> embed_fn called ONCE with both boxes
    reg.assign(
        [_det(3, [105.0, 100.0, 155.0, 200.0]), _det(4, [110.0, 100.0, 160.0, 200.0])],
        ts_sec=1.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=_embed,
    )
    assert calls == [2]


def test_resumed_raw_track_jumping_onto_stranger() -> None:
    # Raw track 10 jumps onto a stranger after 1 s -> stranger gets new ID 2, person 1 returns as ID 1
    reg = TrackIdentityRegistry()
    emb_p1 = _unit_vec(301)
    emb_stranger = _mix_cos(emb_p1, 0.25, seed=302)
    box = [220.0, 150.0, 280.0, 290.0]

    out0 = reg.assign([_det(10, box)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    assert out0[0]["track_id"] == 1
    reg.observe_embedding(1, emb_p1)

    reg.assign([], ts_sec=0.5, img_w=IMG_W, img_h=IMG_H)
    out1 = reg.assign(
        [_det(10, box)],
        ts_sec=1.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda b: np.stack([emb_stranger for _ in b], axis=0),
    )
    assert out1[0]["track_id"] == 2
    assert out1[0]["reacquired"] is False

    out2 = reg.assign(
        [_det(20, [225.0, 150.0, 285.0, 290.0])],
        ts_sec=1.5,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda b: np.stack([_mix_cos(emb_p1, 0.92, seed=303) for _ in b], axis=0),
    )
    assert out2[0]["track_id"] == 1
    assert out2[0]["reacquired"] is True


def test_resumed_raw_track_jumping_onto_existing_person() -> None:
    # Raw track 10 jumps onto existing missing person 2 -> person 2 keeps ID 2, person 1 returns as ID 1
    reg = TrackIdentityRegistry()
    emb_a = _unit_vec(310)
    emb_b = _mix_cos(emb_a, 0.15, seed=311)
    box_a = [180.0, 150.0, 240.0, 290.0]
    box_b = [260.0, 150.0, 320.0, 290.0]
    reg.assign([_det(10, box_a), _det(20, box_b)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    reg.observe_embedding(1, emb_a)
    reg.observe_embedding(2, emb_b)

    out_jump = reg.assign(
        [_det(10, box_b)],
        ts_sec=1.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda b: np.stack([_mix_cos(emb_b, 0.94, seed=312) for _ in b], axis=0),
    )
    assert out_jump[0]["track_id"] == 2
    assert out_jump[0]["reacquired"] is True

    out_back = reg.assign(
        [_det(30, box_a)],
        ts_sec=1.5,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda b: np.stack([_mix_cos(emb_a, 0.94, seed=313) for _ in b], axis=0),
    )
    assert out_back[0]["track_id"] == 1
    assert out_back[0]["reacquired"] is True


def test_resumed_raw_track_matching_look_or_missing_emb_keeps_id() -> None:
    reg = TrackIdentityRegistry()
    emb = _unit_vec(320)
    box = [220.0, 150.0, 280.0, 290.0]
    reg.assign([_det(10, box)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    reg.observe_embedding(1, emb)

    out = reg.assign(
        [_det(10, box)],
        ts_sec=1.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda b: np.stack([_mix_cos(emb, 0.85, seed=321) for _ in b], axis=0),
    )
    assert out[0]["track_id"] == 1
    assert out[0]["reacquired"] is False

    # No embed_fn -> keep binding
    out_no_fn = reg.assign([_det(10, box)], ts_sec=2.0, img_w=IMG_W, img_h=IMG_H, embed_fn=None)
    assert out_no_fn[0]["track_id"] == 1
    assert out_no_fn[0]["reacquired"] is False


def test_walking_person_hidden_1_5s_keeps_id_via_motion_extrapolation() -> None:
    emb = _unit_vec(330)
    # Height = 100 px, walking right at 200 px/s = 2.0 box heights/s
    walk_steps = [
        (0.0, [50.0, 150.0, 100.0, 250.0]),
        (0.5, [150.0, 150.0, 200.0, 250.0]),
        (1.0, [250.0, 150.0, 300.0, 250.0]),
    ]
    # Reappears after 1.5 s further along path: +280 px = 2.8 box heights (> allowed_reach 1.8 without motion)
    reappear_box = [530.0, 150.0, 580.0, 250.0]

    def _run(cfg: IdentityConfig) -> dict[str, Any]:
        reg = TrackIdentityRegistry(cfg)
        for ts, box in walk_steps:
            reg.assign([_det(1, box)], ts_sec=ts, img_w=IMG_W, img_h=IMG_H)
            reg.observe_embedding(1, emb)
        reg.assign([], ts_sec=1.5, img_w=IMG_W, img_h=IMG_H)
        return reg.assign(
            [_det(2, reappear_box)],
            ts_sec=2.5,
            img_w=IMG_W,
            img_h=IMG_H,
            embed_fn=lambda b: np.stack([_mix_cos(emb, 0.92, seed=331) for _ in b], axis=0),
        )[0]

    out_with_motion = _run(IdentityConfig())
    assert out_with_motion["track_id"] == 1
    assert out_with_motion["reacquired"] is True

    out_no_motion = _run(IdentityConfig(motion_horizon_sec=0.0))
    assert out_no_motion["track_id"] == 2
    assert out_no_motion["reacquired"] is False


def test_long_gap_20s_reach_capped_at_reach_long() -> None:
    emb = _unit_vec(340)
    box0 = [100.0, 150.0, 150.0, 250.0]  # height = 100 px

    # 20 s gap, 2.0 box heights away (200 px > reach_long 1.0) -> new ID
    reg_far = TrackIdentityRegistry()
    reg_far.assign([_det(1, box0)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    reg_far.observe_embedding(1, emb)
    out_far = reg_far.assign(
        [_det(2, [300.0, 150.0, 350.0, 250.0])],
        ts_sec=20.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda b: np.stack([emb for _ in b], axis=0),
    )
    assert out_far[0]["track_id"] == 2
    assert out_far[0]["reacquired"] is False

    # 20 s gap, 0.5 box heights away (50 px <= reach_long 1.0) -> same ID
    reg_near = TrackIdentityRegistry()
    reg_near.assign([_det(1, box0)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    reg_near.observe_embedding(1, emb)
    out_near = reg_near.assign(
        [_det(2, [150.0, 150.0, 200.0, 250.0])],
        ts_sec=20.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda b: np.stack([_mix_cos(emb, 0.90, seed=341) for _ in b], axis=0),
    )
    assert out_near[0]["track_id"] == 1
    assert out_near[0]["reacquired"] is True


def test_one_missed_detection_keeps_visible_without_affecting_matching() -> None:
    reg = TrackIdentityRegistry()
    emb = _unit_vec(350)
    box = [220.0, 150.0, 280.0, 290.0]
    reg.assign([_det(1, box)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    reg.assign([_det(1, box)], ts_sec=3.0, img_w=IMG_W, img_h=IMG_H)
    reg.observe_embedding(1, emb)

    # Missed for 0.25 s (< occluded_after_sec 1.0 s) -> still "visible" in roster
    reg.assign([], ts_sec=3.25, img_w=IMG_W, img_h=IMG_H)
    assert reg.roster(3.25)[0]["status"] == "visible"

    # Still matches a new raw track while display status is "visible"
    out = reg.assign(
        [_det(2, [225.0, 150.0, 285.0, 290.0])],
        ts_sec=3.5,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda b: np.stack([emb for _ in b], axis=0),
    )
    assert out[0]["track_id"] == 1 and out[0]["reacquired"] is True

    # Missed for >= 1.0 s -> flips to "occluded"
    reg.assign([], ts_sec=4.6, img_w=IMG_W, img_h=IMG_H)
    assert reg.roster(4.6)[0]["status"] == "occluded"


def test_embed_fn_call_and_box_counts_for_resumed_and_new_entries() -> None:
    reg = TrackIdentityRegistry()
    emb_p1 = _unit_vec(360)
    emb_stranger = _mix_cos(emb_p1, 0.20, seed=361)
    box_resumed = [200.0, 150.0, 260.0, 290.0]
    box_new = [215.0, 150.0, 275.0, 290.0]
    reg.assign([_det(10, box_resumed)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    reg.observe_embedding(1, emb_p1)

    # Scenario A: only resumed raw track fails verification -> demoted box is NOT re-encoded (1 call, 1 box)
    calls_a: list[int] = []

    def _embed_a(boxes: list[np.ndarray]) -> np.ndarray:
        calls_a.append(len(boxes))
        return np.stack([emb_stranger for _ in boxes], axis=0)

    out_a = reg.assign([_det(10, box_resumed)], ts_sec=1.0, img_w=IMG_W, img_h=IMG_H, embed_fn=_embed_a)
    assert calls_a == [1]
    assert out_a[0]["track_id"] == 2

    # Scenario B: resumed raw track fails verification AND a brand-new gated raw track appears in same assign
    # -> at most 2 calls (1 for resumed, 1 for brand-new); each box encoded once (total 2 boxes)
    reg2 = TrackIdentityRegistry()
    reg2.assign([_det(10, box_resumed)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    reg2.observe_embedding(1, emb_p1)

    calls_b: list[list[tuple[float, ...]]] = []

    def _embed_b(boxes: list[np.ndarray]) -> np.ndarray:
        calls_b.append([tuple(float(v) for v in b) for b in boxes])
        return np.stack(
            [emb_stranger if abs(float(b[0]) - 200.0) < 1.0 else emb_p1 for b in boxes],
            axis=0,
        )

    out_b = reg2.assign(
        [_det(10, box_resumed), _det(20, box_new)],
        ts_sec=1.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=_embed_b,
    )
    assert len(calls_b) == 2
    encoded_boxes = [b for batch in calls_b for b in batch]
    assert len(encoded_boxes) == 2
    assert len(set(encoded_boxes)) == 2
    by_raw = {r["raw_track_id"]: r["track_id"] for r in out_b}
    assert by_raw[20] == 1 and by_raw[10] == 2


def test_roster_order_cap_and_left_pruning() -> None:
    cfg = IdentityConfig(max_gap_sec=10.0, max_roster=50)
    reg = TrackIdentityRegistry(cfg)
    # Create 60 people (present >= 3.0 s) who eventually expire to "left"
    for i in range(60):
        t0 = float(i) * 20.0
        reg.assign([_det(i + 1, [200.0, 150.0, 250.0, 250.0])], ts_sec=t0, img_w=IMG_W, img_h=IMG_H)
        reg.assign([_det(i + 1, [200.0, 150.0, 250.0, 250.0])], ts_sec=t0 + 3.0, img_w=IMG_W, img_h=IMG_H)
        reg.observe_embedding(i + 1, _unit_vec(200 + i))

    # Add an occluded person (present >= 3.0 s) and a visible person at the end
    t_occ = 2000.0
    reg.assign([_det(1000, [100.0, 150.0, 150.0, 250.0])], ts_sec=t_occ - 3.0, img_w=IMG_W, img_h=IMG_H)
    reg.assign([_det(1000, [100.0, 150.0, 150.0, 250.0])], ts_sec=t_occ, img_w=IMG_W, img_h=IMG_H)
    t_vis = 2002.0
    reg.assign([_det(1001, [400.0, 150.0, 450.0, 250.0])], ts_sec=t_vis, img_w=IMG_W, img_h=IMG_H)

    roster = reg.roster(t_vis)
    assert len(roster) == 50
    assert roster[0]["status"] == "visible" and roster[0]["last_seen_sec"] == t_vis
    assert roster[1]["status"] == "occluded" and roster[1]["last_seen_sec"] == t_occ
    left_rows = roster[2:]
    assert all(r["status"] == "left" for r in left_rows)
    assert [r["last_seen_sec"] for r in left_rows] == sorted([r["last_seen_sec"] for r in left_rows], reverse=True)
    # Verify memory stayed bounded for left identities
    assert len(reg._identities) <= 52


def test_roster_filters_short_passerby_after_hidden_keeps_5s_person_and_caps_after_filter() -> None:
    reg = TrackIdentityRegistry()
    box_passer = [120.0, 150.0, 170.0, 270.0]
    box_stay = [380.0, 150.0, 430.0, 270.0]
    emb_passer = _unit_vec(401)

    # Passer-by present for 2.0 s; stayer present for 5.0 s
    reg.assign([_det(1, box_passer), _det(2, box_stay)], ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    reg.observe_embedding(1, emb_passer)
    reg.assign([_det(1, box_passer), _det(2, box_stay)], ts_sec=2.0, img_w=IMG_W, img_h=IMG_H)
    # Listed while displayed as "visible" (at t=2.0 and briefly at t=2.5 < occluded_after_sec)
    assert {r["track_id"]: r["status"] for r in reg.roster(2.0)} == {1: "visible", 2: "visible"}
    assert {r["track_id"]: r["status"] for r in reg.roster(2.5)} == {1: "visible", 2: "visible"}

    # At t=5.0 passer-by is occluded (presence 2.0 s < 3.0 s -> dropped from roster); stayer stays visible
    reg.assign([_det(2, box_stay)], ts_sec=5.0, img_w=IMG_W, img_h=IMG_H)
    assert {r["track_id"]: r["status"] for r in reg.roster(5.0)} == {2: "visible"}

    # At t=6.5 both are hidden: 5 s stayer remains listed as occluded; 2 s passer-by stays filtered out
    reg.assign([], ts_sec=6.5, img_w=IMG_W, img_h=IMG_H)
    assert {r["track_id"]: r["status"] for r in reg.roster(6.5)} == {2: "occluded"}

    # Matching & retention are unchanged: passer-by can still reacquire ID 1 before becoming "left"
    out_back = reg.assign(
        [_det(99, box_passer)],
        ts_sec=7.0,
        img_w=IMG_W,
        img_h=IMG_H,
        embed_fn=lambda b: np.stack([emb_passer for _ in b], axis=0),
    )
    assert out_back[0]["track_id"] == 1 and out_back[0]["reacquired"] is True

    # 50 cap applies AFTER the presence filter: 10 newer occluded 1 s passers-by do not evict 50 >= 3 s people
    reg_cap = TrackIdentityRegistry()
    stayers = [_det(i + 1, [200.0, 150.0, 250.0, 270.0]) for i in range(50)]
    reg_cap.assign(stayers, ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
    reg_cap.assign(stayers, ts_sec=3.0, img_w=IMG_W, img_h=IMG_H)
    passers = [_det(1000 + j, [200.0, 150.0, 250.0, 270.0]) for j in range(10)]
    reg_cap.assign(passers, ts_sec=10.0, img_w=IMG_W, img_h=IMG_H)
    reg_cap.assign(passers, ts_sec=11.0, img_w=IMG_W, img_h=IMG_H)
    roster_cap = reg_cap.roster(15.0)
    assert len(roster_cap) == 50
    assert {r["track_id"] for r in roster_cap} == set(range(1, 51))


def test_side_edge_without_outward_velocity_becomes_left_at_15s_and_spawns_new_id() -> None:
    emb = _unit_vec(410)
    # Left edge (x1 <= 0.02 * 640 = 12.8) and right edge (x2 >= 627.2), stationary (zero velocity)
    for box in ([4.0, 160.0, 64.0, 300.0], [576.0, 160.0, 636.0, 300.0]):
        reg = TrackIdentityRegistry()
        for t in (0.0, 1.5, 3.0):
            reg.assign([_det(1, box)], ts_sec=t, img_w=IMG_W, img_h=IMG_H)
            reg.observe_embedding(1, emb)

        # Missing 10 s (t=13.0) -> still occluded
        reg.assign([], ts_sec=13.0, img_w=IMG_W, img_h=IMG_H)
        assert {r["track_id"]: r["status"] for r in reg.roster(13.0)} == {1: "occluded"}

        # Missing 16 s (t=19.0 >= side_edge_left_sec 15.0) -> "left" via roster()
        assert {r["track_id"]: r["status"] for r in reg.roster(19.0)} == {1: "left"}

        # Return after becoming "left" -> new person ID
        out = reg.assign(
            [_det(2, box)],
            ts_sec=19.5,
            img_w=IMG_W,
            img_h=IMG_H,
            embed_fn=lambda b: np.stack([emb for _ in b], axis=0),
        )
        assert out[0]["track_id"] == 2 and out[0]["reacquired"] is False

        # Also verify assign() marks "left" directly at 16 s without any prior roster() call
        reg_direct = TrackIdentityRegistry()
        for t in (0.0, 1.5, 3.0):
            reg_direct.assign([_det(1, box)], ts_sec=t, img_w=IMG_W, img_h=IMG_H)
            reg_direct.observe_embedding(1, emb)
        out_direct = reg_direct.assign(
            [_det(2, box)],
            ts_sec=19.0,
            img_w=IMG_W,
            img_h=IMG_H,
            embed_fn=lambda b: np.stack([emb for _ in b], axis=0),
        )
        assert out_direct[0]["track_id"] == 2 and out_direct[0]["reacquired"] is False
        assert {r["track_id"]: r["status"] for r in reg_direct.roster(19.0)}[1] == "left"


def test_bottom_and_top_edge_without_outward_velocity_stay_occluded_at_16s() -> None:
    emb = _unit_vec(420)
    # Bottom edge (y2 == 480) and top edge (y1 == 0), centered horizontally, stationary
    for box in ([260.0, 260.0, 380.0, 480.0], [260.0, 0.0, 380.0, 220.0]):
        reg = TrackIdentityRegistry()
        for t in (0.0, 1.5, 3.0):
            reg.assign([_det(1, box)], ts_sec=t, img_w=IMG_W, img_h=IMG_H)
            reg.observe_embedding(1, emb)

        # Missing 16 s (t=19.0) -> still occluded (not "left")
        reg.assign([], ts_sec=19.0, img_w=IMG_W, img_h=IMG_H)
        assert {r["track_id"]: r["status"] for r in reg.roster(19.0)} == {1: "occluded"}

        # Returning at 16.5 s with matching appearance reacquires the same ID
        out = reg.assign(
            [_det(2, box)],
            ts_sec=19.5,
            img_w=IMG_W,
            img_h=IMG_H,
            embed_fn=lambda b: np.stack([_mix_cos(emb, 0.90, seed=421) for _ in b], axis=0),
        )
        assert out[0]["track_id"] == 1 and out[0]["reacquired"] is True


def test_inputs_not_mutated_and_determinism() -> None:
    def _run_once() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        reg = TrackIdentityRegistry()
        raw_in = [_det(1, [200.0, 150.0, 260.0, 290.0])]
        snap_keys = set(raw_in[0].keys())
        snap_box = raw_in[0]["box_xyxy"].copy()
        out0 = reg.assign(raw_in, ts_sec=0.0, img_w=IMG_W, img_h=IMG_H)
        assert set(raw_in[0].keys()) == snap_keys
        assert np.array_equal(raw_in[0]["box_xyxy"], snap_box)
        reg.observe_embedding(1, _unit_vec(7))

        raw_in2 = [_det(2, [210.0, 150.0, 270.0, 290.0])]
        out1 = reg.assign(
            raw_in2,
            ts_sec=2.0,
            img_w=IMG_W,
            img_h=IMG_H,
            embed_fn=lambda b: np.stack([_unit_vec(7) for _ in b], axis=0),
        )
        return out0, out1

    a0, a1 = _run_once()
    b0, b1 = _run_once()
    assert a0[0]["track_id"] == b0[0]["track_id"]
    assert a1[0]["track_id"] == b1[0]["track_id"]
    assert a1[0]["reacquired"] == b1[0]["reacquired"]
    assert a1[0]["first_seen_sec"] == b1[0]["first_seen_sec"]


# ── LivePerPersonPipeline gap & chunking tests (synthetic, no checkpoints, no GPU) ──


class _CapturingR1Model(torch.nn.Module):
    def __init__(self, num_actions: int = 4) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.captured_c: torch.Tensor | None = None
        self.captured_t: torch.Tensor | None = None
        self.captured_v: torch.Tensor | None = None

    def forward_sequence(
        self,
        c_seq: torch.Tensor,
        t_seq: torch.Tensor,
        p_seq: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        scene_seq: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        self.captured_c = c_seq.detach().clone()
        self.captured_t = t_seq.detach().clone()
        self.captured_v = valid_mask.detach().clone() if valid_mask is not None else None
        bsz, seq_len = c_seq.shape[:2]
        return {"logits": torch.zeros((bsz, seq_len, self.num_actions), dtype=torch.float32)}


class _DummyR2Model(torch.nn.Module):
    def forward_sequence(
        self, c_seq: torch.Tensor, t_seq: torch.Tensor, valid_mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        bsz, seq_len = c_seq.shape[:2]
        return {"logits": torch.zeros((bsz, seq_len, len(R2_INTERACTION_CLASSES)), dtype=torch.float32)}


class _DummyR3Model(torch.nn.Module):
    def forward_sequence(self, c_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        bsz, seq_len = c_seq.shape[:2]
        return {"logits": torch.zeros((bsz, seq_len, len(R3_CARRY_ATTRS)), dtype=torch.float32)}


class _CapturingC1Model:
    def __init__(self) -> None:
        self.captured_tight: torch.Tensor | None = None

    def encode_prefix(
        self,
        tight_t: torch.Tensor,
        ctx_t: torch.Tensor,
        traj_t: torch.Tensor,
        coco_t: torch.Tensor,
        pose_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.captured_tight = tight_t.detach().clone()
        bsz = tight_t.shape[0]
        return torch.zeros((bsz, 4, 8)), torch.zeros((bsz, 3))

    def generate_captions(self, pref: torch.Tensor, tok: Any, num_beams: int = 2) -> list[str]:
        return ["A person stands." for _ in range(pref.shape[0])]


class _LengthCheckedR4(torch.nn.Module):
    def __init__(self, max_seq_len: int, num_actions: int) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.num_actions = num_actions
        self.seen_lengths: list[int] = []

    def forward(self, obs_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        seq_len = int(obs_seq.shape[1])
        assert seq_len <= self.max_seq_len, f"Chunk length {seq_len} exceeds max_seq_len={self.max_seq_len}"
        assert seq_len >= 2, f"Chunk length {seq_len} must never be 1"
        self.seen_lengths.append(seq_len)
        bsz = obs_seq.shape[0]
        logits = torch.zeros((bsz, seq_len, self.num_actions), dtype=torch.float32)
        logits[:, :, 0] = 3.0
        b_logits = torch.full((bsz, seq_len), -5.0, dtype=torch.float32)
        return {"state_logits": logits, "boundary_logits": b_logits}


def _make_fake_pipe(max_seq_len: int = 256) -> tuple[LivePerPersonPipeline, _CapturingR1Model, _CapturingC1Model, _LengthCheckedR4]:
    pipe = LivePerPersonPipeline.__new__(LivePerPersonPipeline)
    pipe.device = "cpu"
    pipe.heads_device = "cpu"
    pipe.dtype = torch.float32
    pipe.r1_mode = "r1_v2_sahi_pose"
    pipe.r1_pose_dim = 0
    pipe.r1_scene_dim = 0
    pipe.r1_v2_temp = 1.0
    pipe.action_names = ["person_sits_down", "person_stands_up", "person_talks_on_phone", "person_reads_document"]
    pipe.r1_unknown_thresh = 0.45
    r1_m = _CapturingR1Model(len(pipe.action_names))
    pipe.r1_v2_folds = [{"model": r1_m, "mean": torch.zeros(1, 1, 1024), "std": torch.ones(1, 1, 1024)}]
    pipe.r2_temp = 1.0
    pipe.r2_unknown_thresh = 0.55
    pipe.r2_folds = [{"model": _DummyR2Model(), "mean": torch.zeros(1, 1, 1024), "std": torch.ones(1, 1, 1024)}]
    pipe.r3_thresholds = [0.5] * len(R3_CARRY_ATTRS)
    pipe.r3_folds = [{"model": _DummyR3Model(), "mean": torch.zeros(1, 1, 1024), "std": torch.ones(1, 1, 1024)}]
    c1_m = _CapturingC1Model()
    pipe.c1_person_model = c1_m  # type: ignore[assignment]
    pipe.c1_person_tok = None
    pipe.c1_decoder = "hf"
    pipe.c1_person_beams = 2
    pipe.c1_no_repeat_ngram = 3
    pipe._c1_fast_decoders = {}
    pipe.c1_pose_dim = 0
    pipe.c1_coco_dim = 15
    pipe.c1_person_stats = {
        "tight_mean": torch.zeros(1, 1, 1024),
        "tight_std": torch.ones(1, 1, 1024),
        "ctx_mean": torch.zeros(1, 1, 1024),
        "ctx_std": torch.ones(1, 1, 1024),
    }
    pipe.r4_cfg = R4Config(num_actions=len(pipe.action_names), max_seq_len=max_seq_len)
    r4_m = _LengthCheckedR4(max_seq_len=max_seq_len, num_actions=len(pipe.action_names))
    pipe.r4_models = [r4_m]
    pipe.r4_boundary_thresh = 0.45
    pipe.r4_min_dwell = 4
    return pipe, r1_m, c1_m, r4_m


def _make_hist(timestamps: list[float], fill_offset: float = 0.0) -> _TrackHistory:
    h = _TrackHistory(track_id=1)
    for i, ts in enumerate(timestamps):
        h.timestamps.append(ts)
        h.boxes.append([100.0 + i, 100.0, 160.0 + i, 220.0])
        h.clip_cls.append(np.full((1024,), fill_offset + float(i + 1), dtype=np.float32))
        h.ctx_cls.append(np.full((1024,), fill_offset + float(i + 1), dtype=np.float32))
        h.pose_raw.append(np.zeros((POSE_RAW_DIM,), dtype=np.float32))
        h.det_valid.append(1.0)
        h.zones.append("center_midground")
        h.r1_probs.append(np.array([0.85, 0.05, 0.05, 0.05], dtype=np.float32))
        h.r2_probs.append(np.full((len(R2_INTERACTION_CLASSES),), 1.0 / len(R2_INTERACTION_CLASSES), dtype=np.float32))
        h.r3_probs.append(np.zeros((len(R3_CARRY_ATTRS),), dtype=np.float32))
    return h


def test_r1_and_c1_window_tensors_identical_without_gap_and_reset_after_gap() -> None:
    pipe, r1_m, c1_m, _ = _make_fake_pipe()

    # Contiguous run of 5 ticks (no gap)
    h_nogap = _make_hist([0.0, 1.0, 2.0, 3.0, 4.0])
    pipe._infer_r1_r2_r3_batch([h_nogap], IMG_W, IMG_H)
    assert r1_m.captured_c is not None and r1_m.captured_v is not None
    assert torch.allclose(r1_m.captured_v[0, :5], torch.ones(5))
    assert torch.allclose(r1_m.captured_v[0, 5:], torch.zeros(3))
    assert float(r1_m.captured_c[0, 0, 0].item()) == 1.0
    assert float(r1_m.captured_c[0, 4, 0].item()) == 5.0

    # Gap > MAX_CONTIGUOUS_TICK_GAP_SEC after tick 2 -> only ticks [3, 4] (values 4.0, 5.0) enter R1 & C1
    h_gap = _make_hist([0.0, 1.0, 2.0, 2.0 + MAX_CONTIGUOUS_TICK_GAP_SEC + 1.0, 2.0 + MAX_CONTIGUOUS_TICK_GAP_SEC + 2.0])
    pipe._infer_r1_r2_r3_batch([h_gap], IMG_W, IMG_H)
    assert r1_m.captured_c is not None and r1_m.captured_v is not None
    assert torch.allclose(r1_m.captured_v[0, :2], torch.ones(2))
    assert torch.allclose(r1_m.captured_v[0, 2:], torch.zeros(6))
    assert float(r1_m.captured_c[0, 0, 0].item()) == 4.0
    assert float(r1_m.captured_c[0, 1, 0].item()) == 5.0

    pipe._infer_c1_person_batch([h_gap], IMG_W, IMG_H)
    assert c1_m.captured_tight is not None
    # Left-padded within the 2-tick post-gap run: 7 copies of 4.0 followed by 5.0
    assert torch.allclose(c1_m.captured_tight[0, :7, 0], torch.full((7,), 4.0))
    assert float(c1_m.captured_tight[0, 7, 0].item()) == 5.0


def test_finalize_track_rows_chunks_600_ticks_and_avoids_1_tick_tail() -> None:
    pipe, _, _, r4_m = _make_fake_pipe(max_seq_len=256)
    h600 = _make_hist([float(t) for t in range(600)])
    rows = pipe._finalize_track_rows(h600)
    assert len(rows) >= 3
    # `_recognition_segment` invokes each R4 model twice per chunk (state + boundary)
    assert r4_m.seen_lengths[::2] == [256, 256, 88]
    assert sum(r.n_ticks for r in rows) == 600

    # Edge case: 257 ticks must split into (255, 2), never (256, 1)
    r4_m.seen_lengths.clear()
    h257 = _make_hist([float(t) for t in range(257)])
    rows257 = pipe._finalize_track_rows(h257)
    assert r4_m.seen_lengths[::2] == [255, 2]
    assert sum(r.n_ticks for r in rows257) == 257


def test_live_stream_state_has_identities_registry() -> None:
    state = LiveStreamState()
    assert isinstance(state.identities, TrackIdentityRegistry)


def _configure_step_frame_pipe(det_boxes: list[list[list[float]]], fixed_emb: np.ndarray) -> LivePerPersonPipeline:
    pipe, _, _, _ = _make_fake_pipe()
    pipe.use_sahi, pipe.use_scene_memory, pipe.use_vitpose = False, False, False
    pipe.pose_est, pipe.pose_mean_t, pipe.pose_std_t = None, None, None
    pipe.c1_person_model, pipe.c1_needs_ctx, pipe.max_active_tracks = None, False, 8
    pipe.mean_t, pipe.std_t = torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
    call_idx = {"i": 0}

    class _FakeDet:
        def detect_persons_and_objects(self, frames: Any, **kwargs: Any) -> list[dict[str, Any]]:
            boxes = det_boxes[call_idx["i"]]
            call_idx["i"] += 1
            return [{
                "person_boxes": np.array(boxes, dtype=np.float32).reshape(-1, 4),
                "person_scores": np.array([0.9] * len(boxes), dtype=np.float32),
                "object_boxes": np.zeros((0, 4), dtype=np.float32),
                "object_scores": np.zeros((0,), dtype=np.float32),
                "object_labels": [],
                "object_groups": [],
            }]

    class _FakeClip:
        def encode(self, pix: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"cls": torch.from_numpy(np.tile(fixed_emb[None], (int(pix.shape[0]), 1)))}

    pipe.detector = _FakeDet()  # type: ignore[assignment]
    pipe.clip_enc = _FakeClip()  # type: ignore[assignment]
    return pipe


def test_step_frame_keeps_stable_id_and_populates_roster_and_reacquired() -> None:
    det_boxes = [
        [[200.0, 120.0, 260.0, 260.0]],  # t=0.0 -> person 1
        *[[] for _ in range(14)],  # 14 empty frames -> CausalByteTracker drops raw track 1
        [[205.0, 120.0, 265.0, 260.0]],  # t=4.0 -> tracker spawns raw track 2; registry reacquires person 1
    ]
    pipe = _configure_step_frame_pipe(det_boxes, _unit_vec(777, dim=1024))
    state = pipe.create_stream_state()
    rgb = np.full((IMG_H, IMG_W, 3), 128, dtype=np.uint8)

    snap0 = pipe.step_frame(state, rgb, ts_sec=0.0, run_recognition=True)
    assert snap0["persons"][0]["track_id"] == 1
    assert snap0["persons"][0]["first_seen_sec"] == 0.0
    assert snap0["persons"][0]["reacquired"] is False
    assert snap0["roster"] == [{"track_id": 1, "status": "visible", "first_seen_sec": 0.0, "last_seen_sec": 0.0}]

    for step in range(1, 15):
        pipe.step_frame(state, rgb, ts_sec=0.25 * step, run_recognition=False)

    snap_re = pipe.step_frame(state, rgb, ts_sec=4.0, run_recognition=True)
    assert snap_re["persons"][0]["track_id"] == 1
    assert snap_re["persons"][0]["first_seen_sec"] == 0.0
    assert snap_re["persons"][0]["reacquired"] is True
    assert snap_re["roster"][0]["track_id"] == 1 and snap_re["roster"][0]["status"] == "visible"

