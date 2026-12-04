"""Unit tests for official CVPR 2024 `pycocoevalcap` + Java `meteor-1.5.jar` evaluator."""

from __future__ import annotations

from online_lvc_pt.eval_pycocoevalcap import (
    OfficialJavaMeteor,
    compute_pycocoevalcap_metrics,
    compute_soda_c_dataset_java,
)


def test_official_java_meteor_and_pycocoevalcap_exact() -> None:
    preds = [
        "A white car passed by.",
        "A man in a black shirt walked into the store.",
    ]
    refs = [
        ["A white car with double flashes slowly appeared on the screen."],
        ["A man wearing a black shirt walks into the convenience store."],
    ]
    with OfficialJavaMeteor() as meteor:
        m = compute_pycocoevalcap_metrics(preds, refs, meteor=meteor)
        # Java METEOR-1.5 should match synonyms/stems ("walked"~"walks") and remain in [0, 100]
        assert 0.0 < m["meteor"] < 100.0
        assert 0.0 < m["rouge_l"] < 100.0
        assert 0.0 <= m["cider"]
        assert 0.0 < m["b1"] <= 100.0

        # Exact identical caption must score 100.0 on Java METEOR-1.5
        ident = compute_pycocoevalcap_metrics(
            ["A man walked into the store."],
            [["A man walked into the store."]],
            meteor=meteor,
        )
        assert ident["meteor"] >= 99.9
        assert ident["rouge_l"] >= 99.9


def test_official_java_soda_c_monotone_dp() -> None:
    pred_by_vid = {
        "v1": [
            {"start": 0.0, "end": 10.0, "caption": "A white car drives down the street."},
            {"start": 10.0, "end": 20.0, "caption": "A man walks out of the shop."},
        ]
    }
    gt_by_vid = {
        "v1": [
            {"start": 0.0, "end": 10.0, "caption": "A white car drives down the road."},
            {"start": 10.0, "end": 20.0, "caption": "A man walks out of the store."},
        ]
    }
    with OfficialJavaMeteor() as meteor:
        out = compute_soda_c_dataset_java(pred_by_vid, gt_by_vid, meteor=meteor)
    assert out["soda_c_fujita"] > 40.0
    assert out["soda_c_iou_weighted"] > 40.0
    assert out["soda_c_fujita"] >= out["soda_c_iou_weighted"]
