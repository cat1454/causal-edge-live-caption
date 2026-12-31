"""Training filter of the full everyday-action labelling."""

from __future__ import annotations

import pytest

from scripts.prepare_pt_daily_action_full import reject_reason


@pytest.mark.parametrize(("change", "expected"), [
    ({}, None),
    ({"parse_ok": False}, "parse"),
    ({"clarity": "unclear"}, "unclear"),
    ({"caption": "A man sits on a couch, then stands up."}, "privacy"),
    ({"caption": "A person sits, then stands up in the last frame."}, "layout_word"),
    ({"caption": "A person stands near a counter."}, "disagrees_with_label"),
])
def test_reject_reason(change, expected):
    cap = {"caption": "A person sits on a couch, then stands up.", "clarity": "high", "parse_ok": True, **change}
    assert reject_reason(cap, "stand_up") == expected
