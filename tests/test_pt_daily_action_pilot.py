"""Agreement rules, pool filters and decision logic of the everyday-action pilot."""

from __future__ import annotations

import random

import numpy as np
import pytest

from online_lvc_pt.action_agreement import FAMILIES, FAMILY_OF, agrees
from scripts import prepare_pt_daily_action_pilot as dp


@pytest.mark.parametrize(("caption", "action", "expected"), [
    ("A person transitions from sitting to standing in an office.", "stand_up", True),
    ("A person lies on a bed, then sits up and stands.", "stand_up", True),
    ("A person stands near a counter, holding an object.", "stand_up", False),
    ("A person stands in front of a couch, then sits down.", "stand_up", False),
    ("A person moves from standing to sitting on a mat.", "sit_down", True),
    ("A person sits on a chair with hands on their lap.", "sit_down", False),
    ("A person leans forward, then sits upright.", "sit_down", False),
    ("A person sits on a couch, then stands up.", "sit_down", False),
    ("A person talks while facing forward.", "talk", True),
    ("A person raises a cup to their mouth.", "drink", True),
    ("A person stands near a table.", "pour", False),
])
def test_agrees(caption, action, expected):
    assert agrees(caption, action) is expected


def test_every_family_action_has_a_rule():
    for action in FAMILY_OF:
        agrees("A person stands.", action)
    with pytest.raises(ValueError, match="no agreement rule"):
        agrees("A person stands.", "juggle")


def test_min_step_cosine_detects_a_cut_only_inside_the_observed_run():
    f = np.zeros((8, 4), dtype=np.float16)
    f[:4, 0] = 1
    f[4:, 1] = 1
    assert dp.min_step_cosine(f, [0, 7]) == pytest.approx(0.0)
    assert dp.min_step_cosine(f, [0, 3]) == pytest.approx(1.0)


def _row(i, action="talk", **kw):
    return {"tube_id": f"t{i:03d}", "split": "train", "dataset": "hmdb51", "action": action, "meta": {"body": "u"}, **kw}


@pytest.mark.parametrize(("change", "cos", "expected"), [
    ({}, 0.9, True), ({"split": "holdout"}, 0.9, False), ({"meta": {"body": "h"}}, 0.9, False), ({}, 0.6, False),
    ({"action": "stand_up", "pose_verified": False}, 0.9, False), ({"action": "stand_up", "pose_verified": None}, 0.9, True),
    ({"action": "sit_still"}, 0.9, False), ({"dataset": "cctv_har", "meta": {}}, 0.6, True),
])
def test_is_clean(change, cos, expected):
    assert dp.is_clean({**_row(0), **change}, cos) is expected


def test_select_skips_used_tubes_and_small_families():
    rows = [_row(i) for i in range(30)] + [_row(100 + i, "smoke") for i in range(dp.MIN_POOL - 1)]
    used = {f"t{i:03d}" for i in range(10)}
    picked = dp.select(rows, used, random.Random(0))
    assert len(picked) == dp.QUOTA_DEFAULT
    assert {r["action"] for r in picked} == {"talk"}
    assert not used & {r["tube_id"] for r in picked}


def test_wrong_labels_never_share_the_true_family():
    picked = [_row(i, a) for i, a in enumerate(list(FAMILY_OF) * 3)]
    wrong = dp.wrong_label_rows(picked, random.Random(0))
    assert len(wrong) == dp.WRONG_N
    assert all(FAMILY_OF[r["action"]] != FAMILY_OF[bad] for r, bad in wrong)


def _case(n_copy):
    man, caps = [], []
    for i in range(10):
        man.append({"tube_id": f"t{i}", "action": "talk", "wrong_action": None})
        caps.append({"tube_id": f"t{i}", "caption": "A person talks." if i < 8 else "A person stands.", "parse_ok": True})
        man.append({"tube_id": f"t{i}#wrong", "action": "talk", "wrong_action": "pour"})
        caps.append({"tube_id": f"t{i}#wrong", "caption": "A person pours tea." if i < n_copy else "A person talks.", "parse_ok": True})
    return man, caps


@pytest.mark.parametrize(("n_copy", "pool", "decision"), [(1, 1000, "GO"), (2, 1000, "NO_GO"), (0, 900, "NO_GO")])
def test_score_decision(n_copy, pool, decision):
    man, caps = _case(n_copy)
    rep = dp.score(man, caps, {f: pool for f in FAMILIES})
    assert rep["decision"] == decision
    assert rep["expected_usable"] == round(pool * 0.8)


def test_score_refuses_partial_captions():
    man, caps = _case(0)
    with pytest.raises(ValueError, match="missing"):
        dp.score(man, caps[:-1], {f: 1000 for f in FAMILIES})
