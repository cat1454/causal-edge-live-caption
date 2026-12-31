"""Tests for the WiMANS multi-person benchmark: selection, matching and caption scoring."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from online_lvc_pt.wimans_bench import (
    ENVIRONMENTS,
    SCORED_ACTIONS,
    box_key,
    describes,
    merge_duplicates,
    neighbour_leak,
    score_captions,
    select_clips,
    track_people,
)
from scripts.eval_pt_wimans_bench import ORACLE, control_captions


def _row(label: str, env: str, acts: list[str]) -> dict[str, str]:
    row = {"label": label, "environment": env}
    for i in range(1, 7):
        present = i <= len(acts)
        row[f"user_{i}_location"] = "abcde"[i - 1] if present else ""
        row[f"user_{i}_activity"] = acts[i - 1] if present else ""
    return row


def _box(cx: float, top: float = 100.0) -> list[float]:
    return [cx - 50, top, cx + 50, top + 300]


def test_select_clips_fills_every_cell_and_skips_excluded_and_useless_clips() -> None:
    # Arrange
    rows = []
    for env in ENVIRONMENTS:
        for n in (2, 3, 4, 5):
            rows += [_row(f"{env}_{n}_{k}", env, [SCORED_ACTIONS[(k + j) % 6] for j in range(n)]) for k in range(6)]
            rows.append(_row(f"{env}_{n}_same", env, ["walk"] * n))
    excluded = {"classroom_2_0"}
    # Act
    picked = select_clips(rows, per_cell=2, exclude=excluded, seed=1)
    # Assert
    cells = Counter((c["env"], len(c["people"])) for c in picked)
    assert len(picked) == 24 and set(cells.values()) == {2}
    labels = {c["label"] for c in picked}
    assert not labels & excluded and not any(x.endswith("same") for x in labels)


def test_merge_duplicates_keeps_one_box_per_person() -> None:
    # Arrange: person, its upper half (table split), a neighbour behind, and a tiny false positive
    boxes = [[100, 100, 200, 500], [102, 100, 198, 300], [260, 150, 330, 400], [600, 100, 610, 120]]
    # Act
    kept = merge_duplicates(boxes, [0.9, 0.8, 0.7, 0.9])
    # Assert
    assert kept == [[100, 100, 200, 500], [260, 150, 330, 400]]


def test_track_people_assigns_labels_by_floor_mark_and_marks_lost_people() -> None:
    # Arrange
    anchors = {"a": box_key(_box(900)), "b": box_key(_box(300))}
    people = [{"loc": "a", "act": "walk"}, {"loc": "b", "act": "wave"}]
    frames = [[_box(310), _box(880)], [_box(800), _box(305)], [_box(700)]]
    # Act
    tracks = track_people(people, anchors, frames)
    # Assert
    assert tracks is not None
    assert tracks[0] == [_box(880), _box(800), _box(700)]
    assert tracks[1] is None


def test_track_people_rejects_clip_when_people_count_differs() -> None:
    # Arrange
    anchors = {"a": box_key(_box(900))}
    # Act
    tracks = track_people([{"loc": "a", "act": "walk"}], anchors, [[_box(900), _box(300)]])
    # Assert
    assert tracks is None


@pytest.mark.parametrize(
    ("caption", "action", "expected"),
    [
        ("A person stands upright, hands empty.", "nothing", True),
        ("A person stands and then walks away.", "nothing", False),
        ("A person with dark, wavy hair stands still.", "wave", False),
        ("A person stands with arms raised.", "wave", True),
        ("A person bends to pick up a blue container.", "pick_up", True),
        ("A person sits at a table, then stands near it.", "stand_up", True),
        ("A person stands upright near a wall.", "stand_up", False),
        ("A person wears a coat and stands near a seated man.", "stand_up", False),
        ("A person sits at a desk.", "sit_down", True),
    ],
)
def test_describes_accepts_equivalent_wording_only(caption: str, action: str, expected: bool) -> None:
    assert describes(caption, action) is expected


def test_oracle_sentences_match_exactly_their_own_action() -> None:
    for action, caption in ORACLE.items():
        assert [a for a in SCORED_ACTIONS if describes(caption, a)] == [action]


def test_score_captions_rewards_oracle_and_flags_swapped_people() -> None:
    # Arrange
    tubes = [
        {"tube_id": "x1", "video_id": "x", "action": "walk"},
        {"tube_id": "x2", "video_id": "x", "action": "sit_down"},
    ]
    caps = control_captions(tubes)
    # Act
    oracle, swapped = score_captions(tubes, caps["oracle"]), score_captions(tubes, caps["neighbour"])
    # Assert
    assert oracle["action_accuracy_macro"] == 100.0 and oracle["pair_win"] == 100.0
    assert swapped["action_accuracy_macro"] == 0.0 and swapped["pair_swap"] == 100.0
    with pytest.raises(KeyError, match="no caption"):
        score_captions(tubes, {"x1": "A person walks."})
    assert np.isclose(sum(oracle[f"pair_{k}"] for k in ("win", "swap", "tie")), 100.0)


def test_neighbour_leak_ignores_general_bias_but_detects_copying() -> None:
    # Arrange: everyone does action 0; half of them have a neighbour doing action 1
    own = np.zeros(20, dtype=int)
    present = np.zeros((20, 2), dtype=bool)
    present[:10, 1] = True
    biased = np.tile([0.0, 0.6], (20, 1))
    copying = np.where(present, 1.0, 0.0)
    # Act / Assert
    assert neighbour_leak(own, present, biased) == pytest.approx(0.0)
    assert neighbour_leak(own, present, copying) == pytest.approx(100.0)
