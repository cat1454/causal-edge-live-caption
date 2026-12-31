"""Filter for the CCTV-HAR counter-examples to `fall`."""

from __future__ import annotations

import pytest

from scripts.prepare_pt_cctv_negatives import reject_reason


@pytest.mark.parametrize(("text", "action", "why"), [
    ("A person in dark clothing walks down a hallway.", "walk", None),
    ("A person in dark clothing walks along a platform.", "run", None),
    ("A person bends down near a shelf.", "pick_up", None),
    ("A person walks, then falls to the ground.", "walk", "claims_fall_or_lying"),
    ("A person walks past someone and lies down.", "walk", "claims_fall_or_lying"),
    ("A person stands near a wall.", "walk", "disagrees_with_label"),
    ("A person walks across the frame.", "walk", "layout_word"),
])
def test_reject_reason(text, action, why):
    assert reject_reason({"caption": text, "clarity": "high", "parse_ok": True}, action) == why


def test_unclear_and_unparsed_captions_are_dropped():
    cap = {"caption": "A person walks.", "clarity": "unclear", "parse_ok": True}
    assert reject_reason(cap, "walk") == "unclear"
    assert reject_reason({**cap, "parse_ok": False}, "walk") == "parse"
