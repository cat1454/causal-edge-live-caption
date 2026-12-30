"""Unit tests for the parallel review lane (`online_lvc_pt.review_lane`)."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pytest
import torch

from online_lvc_pt.c2_event_captioner import (
    audit_caption_faithfulness,
    render_event_caption_template,
)
from online_lvc_pt.live_pipeline import (
    LivePerPersonPipeline,
    LiveStreamState,
    _TrackHistory,
)
from online_lvc_pt.r2_interaction import R2_INTERACTION_CLASSES
from online_lvc_pt.r3_attributes import R3_CARRY_ATTRS
from online_lvc_pt.r4_state_model import EventTableRow, R4Config
from online_lvc_pt.review_lane import (
    ReviewSnapshot,
    review_window,
    take_review_snapshot,
)

ACTIONS = ["person_sits_down", "person_stands_up", "person_talks_on_phone", "person_reads_document"]


class _PassThroughR4(torch.nn.Module):
    """Deterministic fake R4 whose state probs match input R1 probs and never emits spurious boundaries."""

    def __init__(self, num_actions: int, boundary_idx: set[int] | None = None) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.boundary_idx = boundary_idx or set()

    def forward(self, obs_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        bsz, seq_len = obs_seq.shape[:2]
        r1_p = obs_seq[..., : self.num_actions].clamp(min=1e-6)
        state_logits = torch.log(r1_p)
        b_logits = torch.full((bsz, seq_len), -10.0, dtype=torch.float32)
        for idx in self.boundary_idx:
            if 0 <= idx < seq_len:
                b_logits[:, idx] = 10.0
        return {"state_logits": state_logits, "boundary_logits": b_logits}


class _FakeC2Model:
    def generate_caption(self, row: EventTableRow, tok: Any, verify: bool = True) -> tuple[str, dict[str, Any]]:
        txt = render_event_caption_template(row)
        return txt, {"faithful": True, "unsupported_details": [], "privacy_violations": []}


def _make_review_pipe(boundary_idx: set[int] | None = None, r1_thresh: float = 0.45) -> LivePerPersonPipeline:
    pipe = LivePerPersonPipeline.__new__(LivePerPersonPipeline)
    pipe.device = "cpu"
    pipe.heads_device = "cpu"
    pipe.action_names = list(ACTIONS)
    pipe.r1_unknown_thresh = r1_thresh
    pipe.r2_unknown_thresh = 0.50
    pipe.r3_thresholds = [0.5] * len(R3_CARRY_ATTRS)
    pipe.r4_cfg = R4Config(num_actions=len(ACTIONS), max_seq_len=256)
    pipe.r4_models = [_PassThroughR4(len(ACTIONS), boundary_idx=boundary_idx)]
    pipe.r4_boundary_thresh = 0.5
    pipe.r4_min_dwell = 2
    pipe.c2_model = _FakeC2Model()  # type: ignore[assignment]
    pipe.c2_tok = None
    return pipe


def _prob_vec(idx: int, conf: float, n: int = len(ACTIONS)) -> np.ndarray:
    rest = (1.0 - conf) / max(1, n - 1)
    v = np.full((n,), rest, dtype=np.float32)
    v[idx] = conf
    return v


def _add_track(
    state: LiveStreamState,
    tid: int,
    timestamps: list[float],
    r1_list: list[np.ndarray],
    r2_idx: int = 0,
    r3_vals: list[float] | None = None,
    zone: str = "center_midground",
    clothing: str = "dark",
) -> _TrackHistory:
    h = _TrackHistory(track_id=tid)
    r2_v = _prob_vec(r2_idx, 0.85, len(R2_INTERACTION_CLASSES))
    r3_v = np.array(r3_vals if r3_vals is not None else [0.0] * len(R3_CARRY_ATTRS), dtype=np.float32)
    for ts, p1 in zip(timestamps, r1_list, strict=True):
        h.timestamps.append(float(ts))
        h.r1_probs.append(p1.astype(np.float32))
        h.r2_probs.append(r2_v.copy())
        h.r3_probs.append(r3_v.copy())
        h.det_valid.append(1.0)
        h.zones.append(zone)
    h.clothing_votes = Counter({clothing: len(timestamps)})
    state.histories[tid] = h
    return h


def test_future_ticks_within_lookahead_change_window_label_and_beyond_do_not() -> None:
    pipe = _make_review_pipe()
    state = LiveStreamState()
    # Inside [0, 5): ticks 0..4 weakly favour action 0 (0.55)
    # Inside lookahead [5, 11): ticks 5..10 strongly favour action 1 (0.95) -> pooled segment flips to action 1
    # Beyond lookahead [11, 20): ticks 11..19 strongly favour action 2 (0.99) -> must NOT affect [0, 5)
    ts = [float(t) for t in range(20)]
    r1 = (
        [_prob_vec(0, 0.55) for _ in range(5)]
        + [_prob_vec(1, 0.95) for _ in range(6)]
        + [_prob_vec(2, 0.99) for _ in range(9)]
    )
    _add_track(state, 1, ts, r1)

    snap_no_look = take_review_snapshot(state, start_sec=0.0, end_sec=5.0, lookahead_sec=0.0)
    res_no_look = review_window(pipe, snap_no_look)
    assert res_no_look["actions"][0]["row"]["action"] == ACTIONS[0]
    assert res_no_look["actions"][0]["changed"] is False

    snap_look = take_review_snapshot(state, start_sec=0.0, end_sec=5.0, lookahead_sec=6.0)
    res_look = review_window(pipe, snap_look)
    assert res_look["actions"][0]["row"]["action"] == ACTIONS[1]
    assert res_look["actions"][0]["live_action"] == ACTIONS[0]
    assert res_look["actions"][0]["changed"] is True

    # Mutate ticks beyond lookahead (t >= 12) in state and re-snapshot with same lookahead=6.0 (hi=11.0)
    for idx in range(12, 20):
        state.histories[1].r1_probs[idx] = _prob_vec(3, 0.99)
    snap_look2 = take_review_snapshot(state, start_sec=0.0, end_sec=5.0, lookahead_sec=6.0)
    res_look2 = review_window(pipe, snap_look2)
    assert res_look2 == res_look


def test_appending_to_live_state_after_snapshot_does_not_change_result() -> None:
    pipe = _make_review_pipe()
    state = LiveStreamState()
    _add_track(state, 1, [0.0, 1.0, 2.0, 3.0], [_prob_vec(0, 0.90) for _ in range(4)])

    snap = take_review_snapshot(state, start_sec=0.0, end_sec=5.0, lookahead_sec=5.0)
    baseline = review_window(pipe, snap)

    # Live thread keeps appending strong contradictory ticks & clothing votes & a new track
    h = state.histories[1]
    for t in range(4, 25):
        h.timestamps.append(float(t))
        h.r1_probs.append(_prob_vec(2, 0.99))
        h.r2_probs.append(_prob_vec(1, 0.99, len(R2_INTERACTION_CLASSES)))
        h.r3_probs.append(np.ones((len(R3_CARRY_ATTRS),), dtype=np.float32))
        h.det_valid.append(1.0)
        h.zones.append("scene_edge")
    h.clothing_votes["red"] += 100
    _add_track(state, 2, [1.0, 2.0, 3.0], [_prob_vec(3, 0.95) for _ in range(3)])

    after = review_window(pipe, snap)
    assert after == baseline


class _StaticRowsPipe:
    def __init__(self, rows: list[EventTableRow]) -> None:
        self._rows = rows
        self.action_names = list(ACTIONS)
        self.r1_unknown_thresh = 0.45
        self.c2_model = _FakeC2Model()
        self.c2_tok = None

    def _finalize_track_rows(self, hist: _TrackHistory) -> list[EventTableRow]:
        return list(self._rows)


def test_merge_touching_rows_and_clip_preserves_complete_confidence() -> None:
    rows = [
        EventTableRow(1, 0.0, 4.0, ACTIONS[0], 0.60, "phone", 0.70, "dark", ["holding_phone"], "center_midground", 4),
        EventTableRow(
            1, 4.0, 10.0, ACTIONS[0], 0.90, "phone", 0.80, "dark", ["carrying_or_holding_object"], "center_midground", 6
        ),
        EventTableRow(1, 12.0, 15.0, ACTIONS[1], 0.85, "none", 0.80, "dark", [], "center_midground", 3),
    ]
    state = LiveStreamState()
    ts = [float(t) for t in range(15)]
    _add_track(state, 1, ts, [_prob_vec(0, 0.85) for _ in ts])
    snap = take_review_snapshot(state, start_sec=2.0, end_sec=8.0, lookahead_sec=10.0)
    res = review_window(_StaticRowsPipe(rows), snap)  # type: ignore[arg-type]

    assert len(res["actions"]) == 1
    act = res["actions"][0]
    row = act["row"]
    assert row["start_sec"] == 2.0 and row["end_sec"] == 8.0
    assert row["n_ticks"] == 6
    assert act["ticks_sec"] == [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    # Tick-weighted average of the complete merged row: (0.60*4 + 0.90*6)/10 = 0.78
    assert row["action_conf"] == pytest.approx(0.78, abs=1e-4)
    assert row["object_conf"] == pytest.approx(0.76, abs=1e-4)
    assert set(row["carry_items"]) == {"holding_phone", "carrying_or_holding_object"}


def test_live_action_tie_goes_to_latest_and_n_unclear_counted() -> None:
    pipe = _make_review_pipe(r1_thresh=0.50)
    state = LiveStreamState()
    # Track 1: 2 ticks action 0 (0.90), 2 ticks action 1 (0.55, latest) -> tie goes to action 1;
    # mean prob for action 0 is (0.90+0.90+0.15+0.15)/4 = 0.525 >= 0.50, so reviewed action is action 0 != live_action
    _add_track(
        state,
        1,
        [0.0, 1.0, 2.0, 3.0],
        [_prob_vec(0, 0.90), _prob_vec(0, 0.90), _prob_vec(1, 0.55), _prob_vec(1, 0.55)],
    )
    # Track 2: all low confidence -> both live_action and reviewed action are "unknown"
    _add_track(
        state,
        2,
        [0.0, 1.0, 2.0, 3.0],
        [np.full((len(ACTIONS),), 0.25, dtype=np.float32) for _ in range(4)],
    )

    snap = take_review_snapshot(state, start_sec=0.0, end_sec=15.0, lookahead_sec=0.0)
    res = review_window(pipe, snap)
    by_tid = {a["row"]["track_id"]: a for a in res["actions"]}
    assert by_tid[1]["live_action"] == ACTIONS[1]
    assert by_tid[1]["row"]["action"] == ACTIONS[0]
    assert by_tid[1]["changed"] is True

    assert by_tid[2]["live_action"] == "unknown"
    assert by_tid[2]["row"]["action"] == "unknown"
    assert by_tid[2]["changed"] is False

    assert len(res["windows"]) == 1
    win = res["windows"][0]
    assert win["n_people"] == 2
    assert win["n_changed"] == 1
    assert win["n_unclear"] == 1
    assert isinstance(win["summary"], str) and len(win["summary"]) > 0


def test_window_alignment_including_short_last_window() -> None:
    pipe = _make_review_pipe()
    state = LiveStreamState()
    _add_track(state, 1, [float(t) for t in range(37)], [_prob_vec(0, 0.85) for _ in range(37)])

    snap = take_review_snapshot(state, start_sec=0.0, end_sec=37.0, lookahead_sec=0.0)
    res = review_window(pipe, snap)
    bounds = [(w["start_sec"], w["end_sec"]) for w in res["windows"]]
    assert bounds == [(0.0, 15.0), (15.0, 30.0), (30.0, 37.0)]

    # Non-zero start_sec aligns to multiples of 15s from start_sec
    snap2 = take_review_snapshot(state, start_sec=10.0, end_sec=32.0, lookahead_sec=0.0)
    res2 = review_window(pipe, snap2)
    assert [(w["start_sec"], w["end_sec"]) for w in res2["windows"]] == [(10.0, 25.0), (25.0, 32.0)]


def test_empty_snapshot_returns_empty_actions_and_windows() -> None:
    pipe = _make_review_pipe()
    state = LiveStreamState()
    snap = take_review_snapshot(state, start_sec=0.0, end_sec=20.0, lookahead_sec=5.0)
    assert isinstance(snap, ReviewSnapshot) and snap.histories == {}
    res = review_window(pipe, snap)
    assert res["start_sec"] == 0.0 and res["end_sec"] == 20.0
    assert res["actions"] == []
    assert [(w["start_sec"], w["end_sec"]) for w in res["windows"]] == [(0.0, 15.0), (15.0, 20.0)]
    for w in res["windows"]:
        assert w["n_people"] == 0 and w["n_changed"] == 0 and w["n_unclear"] == 0


def test_review_window_does_not_swallow_exceptions() -> None:
    class _BrokenPipe:
        def _finalize_track_rows(self, hist: _TrackHistory) -> list[EventTableRow]:
            raise RuntimeError("r4 boom")

    state = LiveStreamState()
    _add_track(state, 1, [0.0, 1.0, 2.0], [_prob_vec(0, 0.9) for _ in range(3)])
    snap = take_review_snapshot(state, start_sec=0.0, end_sec=5.0, lookahead_sec=0.0)
    with pytest.raises(RuntimeError, match="r4 boom"):
        review_window(_BrokenPipe(), snap)  # type: ignore[arg-type]


def _unknown_probs(n_ticks: int) -> list[np.ndarray]:
    return [np.full((len(ACTIONS),), 0.25, dtype=np.float32) for _ in range(n_ticks)]


def test_window_text_confirmed_plus_unconfirmed_and_overflow() -> None:
    pipe = _make_review_pipe(r1_thresh=0.50)
    state = LiveStreamState()
    state.place = "cafe"
    state.object_seen = {"table": [(2.0, 2), (20.0, 5)], "chair": [(10.0, 3)]}

    # Track 1: confirmed action
    _add_track(state, 1, [0.0, 1.0, 2.0, 3.0], [_prob_vec(0, 0.90) for _ in range(4)])
    # Track 2: unconfirmed, live C1 names standing near a counter
    h2 = _add_track(state, 2, [0.0, 1.0, 2.0, 3.0], _unknown_probs(4))
    h2.c1_history = [
        {"t_sec": 1.0, "caption": "A person stands near a counter.", "clarity": "clear"},
        {"t_sec": 3.0, "caption": "A person stands near a counter.", "clarity": "clear"},
    ]
    # Track 3: unconfirmed, live C1 names no action
    h3 = _add_track(state, 3, [0.0, 1.0, 2.0, 3.0], _unknown_probs(4))
    h3.c1_history = [{"t_sec": 2.0, "caption": "A person is visible.", "clarity": "unclear"}]

    snap = take_review_snapshot(state, start_sec=0.0, end_sec=15.0, lookahead_sec=10.0)
    assert snap.place == "cafe"
    assert snap.objects == {"table": 2, "chair": 3}

    res = review_window(pipe, snap)
    win = res["windows"][0]
    assert win["n_people"] == 3
    assert win["n_unclear"] == 2
    assert not win["summary"].startswith("[")
    assert "In the cafe, three people were in view, with chairs and tables around." in win["summary"]
    assert "Person #1 in a dark top is sitting down in the center." in win["summary"]
    assert "Seen live, not confirmed by the review: One person stood near a counter." in win["summary"]
    assert "The activity of one person was unclear." in win["summary"]

    # Overflow > 4 confirmed persons -> max 4 C2 captions + overflow note
    state_many = LiveStreamState()
    for tid in range(1, 7):
        _add_track(state_many, tid, [0.0, 1.0, 2.0, 3.0], [_prob_vec(0, 0.90) for _ in range(4)])
    res_many = review_window(pipe, take_review_snapshot(state_many, 0.0, 15.0, 0.0))
    summ_many = res_many["windows"][0]["summary"]
    assert "Person #4" in summ_many
    assert "Person #5" not in summ_many
    assert "2 more people with a confirmed action" in summ_many


def test_window_text_only_unconfirmed_keeps_live_c1_sentence() -> None:
    pipe = _make_review_pipe(r1_thresh=0.50)
    state = LiveStreamState()
    h = _add_track(state, 1, [0.0, 1.0, 2.0, 3.0], _unknown_probs(4))
    h.c1_history = [
        {"t_sec": 1.0, "caption": "A person stands near a counter.", "clarity": "clear"},
        {"t_sec": 3.0, "caption": "A person stands near a counter.", "clarity": "clear"},
    ]

    snap = take_review_snapshot(state, start_sec=0.0, end_sec=15.0, lookahead_sec=0.0)
    res = review_window(pipe, snap)
    win = res["windows"][0]
    assert win["n_people"] == 1
    assert win["n_unclear"] == 1
    assert not win["summary"].startswith("[")
    assert win["summary"] == "One person was in view. Seen live, not confirmed by the review: One person stood near a counter."


def test_window_text_ignores_short_1_2_tick_noise_tracks_unless_confirmed() -> None:
    pipe = _make_review_pipe(r1_thresh=0.50)
    state = LiveStreamState()
    h1 = _add_track(state, 1, [1.0, 2.0], _unknown_probs(2))
    h1.c1_history = [{"t_sec": 1.0, "caption": "A person runs.", "clarity": "clear"}]
    _add_track(state, 2, [5.0], _unknown_probs(1))

    res = review_window(pipe, take_review_snapshot(state, 0.0, 15.0, 0.0))
    win = res["windows"][0]
    assert win["n_people"] == 0
    assert win["n_unclear"] == 0
    assert win["summary"] == "Someone was seen only briefly."

    # A 2-tick track WITH a confirmed reviewed action still counts
    state2 = LiveStreamState()
    _add_track(state2, 1, [1.0, 2.0], [_prob_vec(0, 0.90), _prob_vec(0, 0.90)])
    res2 = review_window(pipe, take_review_snapshot(state2, 0.0, 15.0, 0.0))
    win2 = res2["windows"][0]
    assert win2["n_people"] == 1
    assert win2["n_unclear"] == 0
    assert "Person #1" in win2["summary"]


def test_window_text_nobody_and_missing_state_attrs() -> None:
    pipe = _make_review_pipe()
    state_plain = LiveStreamState()
    res_plain = review_window(pipe, take_review_snapshot(state_plain, 0.0, 15.0, 0.0))
    assert res_plain["windows"][0]["summary"] == "No one was seen."

    state_place = LiveStreamState()
    state_place.place = "cafe"
    res_place = review_window(pipe, take_review_snapshot(state_place, 0.0, 15.0, 0.0))
    assert res_place["windows"][0]["summary"] == "In the cafe, no one was seen."

    # Old/fake state without `place`, `object_seen`, or `c1_history`
    class _MinimalHist:
        def __init__(self) -> None:
            self.track_id = 1
            self.timestamps = [0.0, 1.0, 2.0]
            self.r1_probs = _unknown_probs(3)
            self.r2_probs = [_prob_vec(0, 0.85, len(R2_INTERACTION_CLASSES)) for _ in range(3)]
            self.r3_probs = [np.zeros((len(R3_CARRY_ATTRS),), dtype=np.float32) for _ in range(3)]
            self.det_valid = [1.0, 1.0, 1.0]
            self.zones = ["center_midground"] * 3
            self.clothing_votes: Counter[str] = Counter()

    class _MinimalState:
        def __init__(self) -> None:
            self.histories = {1: _MinimalHist()}

    snap_min = take_review_snapshot(_MinimalState(), 0.0, 15.0, 0.0)  # type: ignore[arg-type]
    assert snap_min.place == "" and snap_min.objects == {}
    assert snap_min.histories[1].c1_history == []
    res_min = review_window(pipe, snap_min)
    assert res_min["windows"][0]["n_people"] == 1
    assert res_min["windows"][0]["n_unclear"] == 1
    assert res_min["windows"][0]["summary"] == "One person was in view. The activity of one person was unclear."


def test_snapshot_c1_history_copy_independent_of_later_live_appends() -> None:
    pipe = _make_review_pipe(r1_thresh=0.50)
    state = LiveStreamState()
    h = _add_track(state, 1, [0.0, 1.0, 2.0, 3.0], _unknown_probs(4))
    h.c1_history = [
        {"t_sec": 1.0, "caption": "A person stands near a counter.", "clarity": "clear"},
        {"t_sec": 3.0, "caption": "A person stands near a counter.", "clarity": "clear"},
    ]

    snap = take_review_snapshot(state, start_sec=0.0, end_sec=15.0, lookahead_sec=5.0)
    before = review_window(pipe, snap)

    # Mutate live c1_history in place and append more captions after taking snapshot
    h.c1_history[0]["caption"] = "A person falls down."
    h.c1_history.append({"t_sec": 4.0, "caption": "A person runs away.", "clarity": "clear"})
    h.c1_history.append({"t_sec": 5.0, "caption": "A person runs away.", "clarity": "clear"})

    after = review_window(pipe, snap)
    assert after == before
    assert "stood near a counter" in after["windows"][0]["summary"]
    assert "fell" not in after["windows"][0]["summary"]
    assert "ran" not in after["windows"][0]["summary"]


def test_captions_after_window_end_are_not_used_in_window_text() -> None:
    pipe = _make_review_pipe(r1_thresh=0.50)
    state = LiveStreamState()
    h = _add_track(state, 1, [0.0, 1.0, 2.0, 3.0, 16.0, 17.0, 18.0], _unknown_probs(7))
    h.c1_history = [
        {"t_sec": 2.0, "caption": "A person stands near a counter.", "clarity": "clear"},
        {"t_sec": 15.0, "caption": "A person runs.", "clarity": "clear"},
        {"t_sec": 18.0, "caption": "A person falls.", "clarity": "clear"},
        {"t_sec": 30.0, "caption": "A person waves.", "clarity": "clear"},
    ]

    snap = take_review_snapshot(state, start_sec=0.0, end_sec=15.0, lookahead_sec=10.0)
    kept_times = [c["t_sec"] for c in snap.histories[1].c1_history]
    assert kept_times == [2.0, 15.0, 18.0]

    res = review_window(pipe, snap)
    summ = res["windows"][0]["summary"]
    assert "stood near a counter" in summ
    # Under live convention (w_start, w_end], t = 15.0 belongs to 0-15 while t > 15.0 is excluded.
    assert "ran" in summ
    assert "fell" not in summ
    assert "waved" not in summ


def test_boundary_ticks_43_44_45_counted_in_30_45_and_not_45_60() -> None:
    pipe = _make_review_pipe(r1_thresh=0.50)
    state = LiveStreamState()
    h = _add_track(state, 1, [43.0, 44.0, 45.0], _unknown_probs(3))
    h.c1_history = [
        {"t_sec": 43.0, "caption": "A person stands near a counter.", "clarity": "clear"},
        {"t_sec": 44.0, "caption": "A person stands near a counter.", "clarity": "clear"},
        {"t_sec": 45.0, "caption": "A person stands near a counter.", "clarity": "clear"},
    ]

    res = review_window(pipe, take_review_snapshot(state, 30.0, 60.0, 0.0))
    win_30_45, win_45_60 = res["windows"]
    assert (win_30_45["start_sec"], win_30_45["end_sec"]) == (30.0, 45.0)
    assert win_30_45["n_people"] == 1
    assert win_30_45["n_unclear"] == 1
    assert "One person stood near a counter." in win_30_45["summary"]

    assert (win_45_60["start_sec"], win_45_60["end_sec"]) == (45.0, 60.0)
    assert win_45_60["n_people"] == 0
    assert win_45_60["n_unclear"] == 0
    assert win_45_60["summary"] == "No one was seen."

    # Same boundary hold for a confirmed-action track (action row clipping stays [start, end)).
    state_conf = LiveStreamState()
    _add_track(state_conf, 1, [43.0, 44.0, 45.0], [_prob_vec(0, 0.90) for _ in range(3)])
    res_conf = review_window(pipe, take_review_snapshot(state_conf, 30.0, 60.0, 0.0))
    assert res_conf["windows"][0]["n_people"] == 1
    assert res_conf["windows"][1]["n_people"] == 0
    assert res_conf["windows"][1]["summary"] == "No one was seen."
    res_only_45_60 = review_window(pipe, take_review_snapshot(state_conf, 45.0, 60.0, 0.0))
    assert res_only_45_60["windows"][0]["n_people"] == 0
    assert res_only_45_60["windows"][0]["summary"] == "No one was seen."


def test_boundary_ticks_0_1_2_counted_in_0_15() -> None:
    pipe = _make_review_pipe(r1_thresh=0.50)
    state = LiveStreamState()
    h = _add_track(state, 1, [0.0, 1.0, 2.0], _unknown_probs(3))
    h.c1_history = [
        {"t_sec": 0.0, "caption": "A person stands near a counter.", "clarity": "clear"},
        {"t_sec": 1.0, "caption": "A person stands near a counter.", "clarity": "clear"},
        {"t_sec": 2.0, "caption": "A person stands near a counter.", "clarity": "clear"},
    ]

    res = review_window(pipe, take_review_snapshot(state, 0.0, 15.0, 0.0))
    win = res["windows"][0]
    assert win["n_people"] == 1
    assert win["n_unclear"] == 1
    assert "One person stood near a counter." in win["summary"]


def test_brief_two_tick_person_vs_nobody_with_and_without_place() -> None:
    pipe = _make_review_pipe(r1_thresh=0.50)
    state_brief = LiveStreamState()
    _add_track(state_brief, 1, [4.0, 5.0], _unknown_probs(2))
    res_brief = review_window(pipe, take_review_snapshot(state_brief, 0.0, 15.0, 0.0))
    assert res_brief["windows"][0]["n_people"] == 0
    assert res_brief["windows"][0]["summary"] == "Someone was seen only briefly."

    state_brief.place = "cafe"
    res_brief_place = review_window(pipe, take_review_snapshot(state_brief, 0.0, 15.0, 0.0))
    assert res_brief_place["windows"][0]["n_people"] == 0
    assert res_brief_place["windows"][0]["summary"] == "In the cafe, someone was seen only briefly."

    state_empty = LiveStreamState()
    res_empty = review_window(pipe, take_review_snapshot(state_empty, 0.0, 15.0, 0.0))
    assert res_empty["windows"][0]["n_people"] == 0
    assert res_empty["windows"][0]["summary"] == "No one was seen."


class _StubC2Model:
    def __init__(self, responses: dict[int, tuple[str, bool]]) -> None:
        self._responses = responses

    def generate_caption(self, row: EventTableRow, tok: Any, verify: bool = True) -> tuple[str, dict[str, Any]]:
        txt, faithful = self._responses[row.track_id]
        return txt, {"faithful": faithful, "unsupported_details": [], "privacy_violations": []}


class _PerTrackStaticRowsPipe:
    def __init__(self, rows_by_tid: dict[int, list[EventTableRow]], c2: Any) -> None:
        self._rows_by_tid = rows_by_tid
        self.action_names = list(ACTIONS)
        self.r1_unknown_thresh = 0.45
        self.c2_model = c2
        self.c2_tok = None

    def _finalize_track_rows(self, hist: _TrackHistory) -> list[EventTableRow]:
        return list(self._rows_by_tid[hist.track_id])


def test_unclear_c2_caption_replaced_by_template_only_for_known_actions() -> None:
    row_bike = EventTableRow(
        19, 0.0, 5.0, "person_rides_bicycle", 0.86, "none", 0.50, "blue", [], "center_background", 5
    )
    row_sit = EventTableRow(20, 0.0, 5.0, "person_sits_down", 0.82, "none", 0.50, "dark", [], "center_midground", 5)
    row_unknown = EventTableRow(21, 0.0, 5.0, "unknown", 0.30, "none", 0.50, "blue", [], "center_background", 5)
    row_normal = EventTableRow(22, 0.0, 5.0, "person_stands_up", 0.88, "none", 0.50, "red", [], "center_midground", 5)

    c2_unknown_txt = "Person #21 in a blue top is observed in the background, activity unclear."
    c2_normal_txt = "Person #22 in a red top stands up near the center."
    c2 = _StubC2Model(
        {
            19: ("Person #19 in a blue top is observed in the background, activity unclear.", False),
            20: ("Person #20 in a dark top is visible, Activity Unclear.", False),
            21: (c2_unknown_txt, True),
            22: (c2_normal_txt, True),
        }
    )
    state = LiveStreamState()
    for tid in (19, 20, 21, 22):
        _add_track(state, tid, [0.0, 1.0, 2.0, 3.0, 4.0], [_prob_vec(0, 0.85) for _ in range(5)])

    pipe = _PerTrackStaticRowsPipe({19: [row_bike], 20: [row_sit], 21: [row_unknown], 22: [row_normal]}, c2)
    res = review_window(pipe, take_review_snapshot(state, 0.0, 15.0, 0.0))  # type: ignore[arg-type]
    by_tid = {a["row"]["track_id"]: a for a in res["actions"]}

    expected_bike = render_event_caption_template(row_bike)
    assert by_tid[19]["caption"] == expected_bike
    assert "riding a bicycle" in by_tid[19]["caption"]
    assert by_tid[19]["faithful"] is bool(audit_caption_faithfulness(expected_bike, row_bike)["faithful"])
    assert by_tid[19]["faithful"] is True

    assert by_tid[20]["caption"] == render_event_caption_template(row_sit)
    assert by_tid[20]["faithful"] is True

    # Unknown action keeps C2's "activity unclear" text untouched
    assert by_tid[21]["caption"] == c2_unknown_txt
    assert by_tid[21]["faithful"] is True

    # Known action without "activity unclear" keeps C2's text untouched
    assert by_tid[22]["caption"] == c2_normal_txt
    assert by_tid[22]["faithful"] is True
