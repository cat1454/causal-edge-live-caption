"""Window summary that joins the actions of each person with the scene."""

from __future__ import annotations

import pytest

from online_lvc_pt.action_agreement import agrees
from online_lvc_pt.scene_summary import (
    PersonTrack,
    caption_actions,
    clean_place,
    person_actions,
    summarize_scene,
)

SIT = "A person in a dark top sits at a table, leaning forward."
STAND = "A person in a light top stands near a counter."
WALK_IN_SIT = "A person walks into the room, then sits down at a table."
DRINK = "A person in a dark top sits at a table and drinks from a cup."
TALK = "A person in a light top sits at a table, talking."
FALL = "A person walks, then falls to the ground."


def track(tid: int, caps: list[tuple[float, str]], end: int = 15, start: int = 0) -> PersonTrack:
    return PersonTrack(tid, tuple({"t_sec": t, "caption": c} for t, c in caps), tuple(float(t) for t in range(start, end + 1)))


def keys(tr: PersonTrack, a: float = 0.0, b: float = 15.0) -> list[str]:
    return [x["action"] for x in person_actions(tr, a, b)]


@pytest.mark.parametrize(("caption", "expected"), [
    (WALK_IN_SIT, ["enter", "sit_down"]),
    (DRINK, ["sit", "drink"]),
    ("A person sits on a chair, then stands up and walks away.", ["stand_up", "walk_away"]),
    ("A person walks away from the camera.", ["walk_away"]),
    ("A person sits on a couch, holding a phone.", ["sit", "phone"]),
    ("A person holds a red object.", []),
])
def test_caption_actions_follow_the_words(caption, expected):
    assert caption_actions(caption) == expected


def test_actions_are_merged_and_ordered_in_time():
    tr = track(1, [(1, WALK_IN_SIT), (3, WALK_IN_SIT), (5, SIT), (9, DRINK), (11, DRINK)])
    assert keys(tr) == ["enter", "sit_down", "drink"]
    assert [x["t_sec"] for x in person_actions(tr, 0, 15)] == [1.0, 1.0, 9.0]


def test_one_odd_caption_is_ignored():
    assert keys(track(1, [(1, STAND), (3, FALL), (5, STAND), (7, STAND)])) == ["stand"]
    assert keys(track(1, [(1, STAND), (3, STAND), (5, STAND), (7, FALL)])) == ["stand"]


def test_a_change_is_told_once_across_windows():
    tr = track(1, [(10, STAND), (12, STAND), (14, WALK_IN_SIT), (16, WALK_IN_SIT), (18, WALK_IN_SIT), (20, SIT)], end=30)
    assert keys(tr, 0, 15) == ["enter", "sit_down"]
    assert keys(tr, 15, 30) == ["sit"]


def test_a_fall_is_still_told_in_the_next_window():
    tr = track(1, [(10, STAND), (12, STAND), (14, FALL), (16, FALL), (18, FALL)], end=30)
    assert "fall" in keys(tr, 15, 30)


def test_nothing_after_the_window_is_read():
    caps = [(1, STAND), (3, STAND), (5, STAND)]
    early, late = track(1, caps), track(1, [*caps, (16, FALL), (18, FALL)], end=30)
    assert summarize_scene([early], 0, 15) == summarize_scene([late], 0, 15)


def test_paragraph_joins_people_and_scene():
    people = [track(1, [(1, WALK_IN_SIT), (3, WALK_IN_SIT), (9, DRINK), (11, DRINK)]), track(2, [(1, TALK), (5, TALK), (9, TALK)]),
              track(3, [(1, TALK), (5, TALK), (9, TALK)]), track(4, [(1, STAND), (5, STAND), (9, STAND)])]
    out = summarize_scene(people, 0, 15, place="café", objects={"chair": 4, "dining table": 1})
    assert out["text"] == ("In the café, four people were in view, with chairs and a dining table around. "
                           "One person came in, sat down at a table and drank while two people sat at a table and talked. "
                           "One person stood near a counter the whole time.")
    assert out["n_people"] == out["peak_people"] == 4


def test_fall_is_told_first():
    out = summarize_scene([track(1, [(1, STAND), (3, STAND)]), track(2, [(9, FALL), (11, FALL), (13, FALL)])], 0, 15)
    assert out["text"].split(". ")[1].startswith("One person walked and fell")


def test_people_who_left_are_told_but_not_counted_as_present_together():
    out = summarize_scene([track(1, [(1, SIT), (3, SIT)], end=5), track(2, [(9, SIT), (11, SIT)], start=8)], 0, 15)
    assert out["n_people"] == 2 and out["peak_people"] == 1
    assert out["text"].startswith("Up to one person was in view at once.")


def test_lying_agrees_with_the_number_of_people():
    lie = [(1, "A person lies on a couch."), (9, "A person lies on a couch.")]
    assert summarize_scene([track(1, lie)], 0, 15)["text"].endswith("One person was lying down the whole time.")
    assert summarize_scene([track(1, lie), track(2, lie)], 0, 15)["text"].endswith("Two people were lying down the whole time.")


def test_empty_window_and_unknown_activity():
    assert summarize_scene([], 0, 15, place="hallway")["text"] == "In the hallway, no one was seen."
    assert summarize_scene([], 0, 15)["text"] == "No one was seen."
    out = summarize_scene([track(1, [(1, "A person holds a red object.")])], 0, 15)
    assert out["text"] == "One person was in view. The activity of one person was unclear."


def test_every_told_action_has_a_source_caption():
    caps = [(1, WALK_IN_SIT), (3, WALK_IN_SIT), (9, DRINK), (11, DRINK)]
    out = summarize_scene([track(1, caps)], 0, 15)
    for a in out["people"][0]["actions"]:
        assert a["action"] in caption_actions(dict(caps)[a["t_sec"]])
    assert agrees(WALK_IN_SIT, "sit_down")


def test_people_seen_for_a_moment_are_left_out():
    out = summarize_scene([track(1, [(1, SIT), (9, SIT)]), track(2, [(5, "A person walks away from a vehicle.")], start=5, end=6)], 0, 15)
    assert out["text"] == "One person was in view. One person sat at a table the whole time."


def test_leaning_over_a_counter_is_told():
    lean = "A person in dark clothing leans over a counter, hands empty."
    assert summarize_scene([track(1, [(1, lean), (9, lean)])], 0, 15)["text"].endswith("One person leaned over a counter the whole time.")
    assert caption_actions("A person sits at a counter, leaning forward with hands near the surface.") == ["sit"]


def test_place_is_cleaned():
    assert clean_place("  <b>Phòng khách</b> ") == "b Phòng khách b"
    assert len(clean_place("x" * 100)) == 40
