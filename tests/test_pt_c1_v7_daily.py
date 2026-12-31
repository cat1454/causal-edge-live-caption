"""Tube identity filter, data append and decision rule of v7-daily."""

from __future__ import annotations

import numpy as np
import pytest

from online_lvc_pt.tube_identity import end_link, keeps_person
from scripts.build_pt_c1_v7_daily_data import holdout_is_clean, normalise
from scripts.compare_pt_c1_v7_daily import boot_ci, decide, family_groups, macro
from scripts.train_pt_c1_person_v7_daily import TRAIN_KEYS, with_extra


def _tube(wrong: list[int]) -> np.ndarray:
    f = np.zeros((8, 4), dtype=np.float16)
    f[:, 0] = 1
    f[wrong] = [0, 1, 0, 0]
    return f


@pytest.mark.parametrize(("wrong", "run", "expected"), [
    ([], [0, 7], True), ([0], [0, 7], False), ([0, 1], [0, 7], False), ([7], [0, 7], False), ([6, 7], [0, 7], False),
    ([7], [0, 6], True), ([0], [0, 2], True),
])
def test_keeps_person(wrong, run, expected):
    assert keeps_person(_tube(wrong), run) is expected


def test_end_link_of_constant_tube_is_one():
    assert end_link(_tube([]), [0, 7]) == pytest.approx(1.0)


def test_holdout_filter_never_accepts_train_rows():
    row = {"split": "holdout", "action": "pour", "dataset": "hmdb51", "meta": {"body": "u"}}
    assert holdout_is_clean(row, 0.9)
    assert not holdout_is_clean({**row, "split": "train"}, 0.9)
    assert not holdout_is_clean(row, 0.5)


def test_normalise_uses_given_statistics():
    raw = {"tight_cls": np.full((1, 8, 4), 3.0), "ctx_cls": np.full((1, 8, 4), 3.0), "pose_raw": np.zeros((1, 8, 51)), "traj": np.zeros((1, 8, 8))}
    norm = {f"{n}_{s}": np.full((1, 1, 93 if n == "pose" else 4), 1.0 if s == "mean" else 2.0, dtype=np.float32)
            for n in ("tight", "ctx", "pose") for s in ("mean", "std")}
    assert np.allclose(normalise(raw, norm)["t"], 1.0)


def test_with_extra_appends_train_only():
    data = {f"tr_{k}": np.zeros((3, 2), dtype=np.float16) for k in TRAIN_KEYS} | {"tr_caps": ["a"] * 3, "va_t": np.zeros(5)}
    grown = with_extra(data, {k: np.ones((2, 2)) for k in TRAIN_KEYS}, ["b", "c"])
    assert len(grown["tr_t"]) == 5 and grown["tr_caps"][-2:] == ["b", "c"] and grown["va_t"] is data["va_t"]
    assert grown["tr_t"].dtype == np.float16 and len(data["tr_caps"]) == 3
    with pytest.raises(ValueError, match="differ in length"):
        with_extra(data, {k: np.ones((2, 2)) for k in TRAIN_KEYS}, ["b"])


def test_family_groups_split_added_and_other_and_skip_small():
    def tubes(family, dataset, n):
        return [{"family": family, "dataset": dataset}] * n

    rows = [*tubes("pour", "hmdb51", 10), *tubes("walk", "hmdb51", 12), *tubes("talk", "hmdb51", 9),
            *tubes("sit_down", "msr_daily3d", 10), *tubes("pour", "msr_daily3d", 4)]
    assert family_groups(rows, {"pour", "talk", "sit_down"}) == {"added": ["sit_down", "pour"], "other": ["walk"], "added_slow": ["sit_down"]}


def test_macro_weights_families_equally_and_bootstrap_brackets_it():
    hit, fam = np.array([1.0] * 2 + [0.0] * 8), np.array(["a"] * 2 + ["b"] * 8)
    assert macro(hit, fam, ["a", "b"]) == pytest.approx(50.0)
    assert boot_ci(np.ones(10), fam, [str(i) for i in range(10)], ["a", "b"]) == [100.0, 100.0]


GOOD = {"added_delta_per_seed": [1, 2, 3], "added_delta_ci95": [0.5, 4], "added_delta_slow_sources": 1.0, "other_delta": -3.0,
        "meteor_delta": -0.3, "halluc_delta": 1.0}


@pytest.mark.parametrize(("change", "ok"), [
    ({}, True), ({"added_delta_per_seed": [1, 0, 3]}, False), ({"added_delta_ci95": [-0.1, 4]}, False),
    ({"added_delta_slow_sources": 0.0}, False), ({"other_delta": -3.1}, False), ({"meteor_delta": -0.31}, False), ({"halluc_delta": 1.1}, False),
])
def test_decide(change, ok):
    assert all(decide({**GOOD, **change}).values()) is ok
