"""Unit tests for E7 (YouCook2 conversion, splits, coverage, centroid/kNN baselines, and queue script).

CPU only, synthetic fixtures only, no real YouCook2 files, no GPU calls, no writes under output/.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from online_lvc_pt.c1_data import build_samples
from online_lvc_pt.c1_model import C1Captioner, C1Config
from online_lvc_pt.youcook2 import (
    apply_coverage,
    convert_annotations,
    make_splits,
    prepare_youcook2,
    select_centroid_sentence,
)
from online_lvc_v2.bpe import PureBPETokenizer
from scripts.eval_pt_e7_test import (
    KINETICS_OVERLAP_NOTE,
    evaluate_test,
    train_sentences_only,
)
from scripts.extract_pt_clip_features import load_ids
from scripts.lvc_live_score import load_ground_truth
from scripts.prepare_youcook2_pt import prepare

ROOT = Path(__file__).resolve().parents[1]


def _make_entry(
    subset: str,
    recipe_type: str,
    duration: float = 12.0,
    segments: list[tuple[float, float, str]] | None = None,
) -> dict[str, Any]:
    segs = segments if segments is not None else [(0.0, 5.0, "chop onions"), (6.0, 11.0, "fry onions")]
    return {
        "duration": duration,
        "subset": subset,
        "recipe_type": recipe_type,
        "video_url": "https://example.invalid/watch?v=synthetic",
        "annotations": [
            {"id": i, "segment": [s, e], "sentence": sent} for i, (s, e, sent) in enumerate(segs)
        ],
    }


def _synthetic_db() -> dict[str, Any]:
    db: dict[str, Any] = {}
    for i in range(2):
        db[f"r100_tr_{i:02d}"] = _make_entry("training", "100")
    for i in range(15):
        db[f"r101_tr_{i:02d}"] = _make_entry("training", "101")
    db["r102_tr_00"] = _make_entry("training", "102")
    for i in range(5):
        db[f"r103_tr_{i:02d}"] = _make_entry("training", "103")
    for i in range(4):
        db[f"val_{i:02d}"] = _make_entry("validation", f"{100 + i}")
    return {"database": db}


def test_conversion_keeps_order_clips_duration_and_counts_bad_segments() -> None:
    raw = {
        "database": {
            "vid01": _make_entry(
                "training",
                "100",
                duration=10.0,
                segments=[
                    (-2.0, 4.0, "  first step  "),
                    (5.0, 5.0, "zero length"),
                    (8.0, 6.0, "reversed"),
                    (6.0, 15.0, "second step"),
                    (12.0, 16.0, "past end"),
                    (2.0, 3.0, "third kept out of chrono order"),
                ],
            )
        }
    }
    converted, stats = convert_annotations(raw)
    assert converted["vid01"]["duration"] == 10.0
    assert converted["vid01"]["timestamps"] == [[0.0, 4.0], [6.0, 10.0], [2.0, 3.0]]
    assert converted["vid01"]["sentences"] == ["first step", "second step", "third kept out of chrono order"]
    assert stats == {
        "videos": 1,
        "total_segments": 6,
        "kept_segments": 3,
        "dropped_segments": 3,
        "empty_videos": 0,
    }


def test_splits_are_deterministic_disjoint_stratified_and_use_official_validation() -> None:
    raw = _synthetic_db()
    reversed_raw = {"database": dict(reversed(list(raw["database"].items())))}
    splits_a = make_splits(raw)
    splits_b = make_splits(reversed_raw)
    assert splits_a == splits_b

    train_s, dev_s, test_s = set(splits_a["train"]), set(splits_a["dev"]), set(splits_a["test"])
    assert not (train_s & dev_s)
    assert not (train_s & test_s)
    assert not (dev_s & test_s)
    assert train_s | dev_s | test_s == set(raw["database"])
    assert splits_a["test"] == ["val_00", "val_01", "val_02", "val_03"]

    db = raw["database"]
    by_recipe_dev: dict[str, int] = {}
    for vid in splits_a["dev"]:
        r = db[vid]["recipe_type"]
        by_recipe_dev[r] = by_recipe_dev.get(r, 0) + 1
    assert by_recipe_dev["100"] == 1  # n=2 -> at least 1
    assert by_recipe_dev["101"] == 2  # n=15 -> round(1.5) = 2
    assert by_recipe_dev.get("102", 0) == 0  # n=1 -> 0
    assert by_recipe_dev["103"] == 1  # n=5 -> at least 1


def test_coverage_counts_and_empty_split_raises() -> None:
    raw = _synthetic_db()
    # Mark one training video with only bad segments so `with_video > used` is covered.
    splits = make_splits(raw)
    empty_vid = splits["train"][0]
    raw["database"][empty_vid]["annotations"] = [{"id": 0, "segment": [5.0, 2.0], "sentence": "bad"}]
    converted, _ = convert_annotations(raw)

    avail = set(splits["train"][:10]) | set(splits["dev"][:2]) | set(splits["test"][:3])
    filtered, cov = apply_coverage(splits, converted, avail)
    assert cov["train"] == {
        "annotated": len(splits["train"]),
        "with_video": 10,
        "used": 9,
        "share_used": 9 / len(splits["train"]),
    }
    assert cov["dev"] == {
        "annotated": len(splits["dev"]),
        "with_video": 2,
        "used": 2,
        "share_used": 2 / len(splits["dev"]),
    }
    assert cov["test"] == {"annotated": 4, "with_video": 3, "used": 3, "share_used": 3 / 4}
    assert empty_vid not in filtered["train"]

    for drop_split in ("train", "dev", "test"):
        reduced = avail - set(splits[drop_split])
        with pytest.raises(ValueError, match=drop_split):
            apply_coverage(splits, converted, reduced)


def _brute_unigram_f1(a: str, b: str) -> float:
    ca, cb = Counter(a.lower().split()), Counter(b.lower().split())
    la, lb = sum(ca.values()), sum(cb.values())
    if la + lb == 0:
        return 0.0
    common = sum((ca & cb).values())
    return 2.0 * common / (la + lb)


def test_centroid_sentence_train_only_and_matches_hand_made_optimum() -> None:
    train_sents = [
        "Add oil to pan",
        "add salt to pan",
        "add pepper to pan",
        "add oil to the pan",
        "boil water",
    ]
    chosen, score = select_centroid_sentence(train_sents)
    expected_scores = {s: float(np.mean([_brute_unigram_f1(s, t) for t in train_sents])) for s in train_sents}
    assert chosen == "Add oil to pan"
    assert score == pytest.approx(expected_scores["Add oil to pan"], rel=1e-5)

    # Verify repeated tokens match exact multiset unigram F1.
    rep = ["add the oil to the pan", "add the salt to the pan", "the the the the"]
    c_rep, s_rep = select_centroid_sentence(rep)
    rep_ref = {s: float(np.mean([_brute_unigram_f1(s, t) for t in rep])) for s in rep}
    best_ref = max(sorted(rep_ref), key=lambda s: rep_ref[s])
    assert c_rep == best_ref and s_rep == pytest.approx(rep_ref[best_ref], rel=1e-5)

    # Train-only isolation: a dominant sentence present only in dev/test must never be chosen.
    ann_trainval = {
        "tr1": {"duration": 8.0, "timestamps": [[0.0, 4.0]], "sentences": ["slice carrots"]},
        "tr2": {"duration": 8.0, "timestamps": [[0.0, 4.0]], "sentences": ["slice carrots finely"]},
        "dev1": {"duration": 8.0, "timestamps": [[0.0, 4.0]], "sentences": ["secret dev sentence"] * 50},
    }
    only_train = train_sentences_only(ann_trainval, ["tr1", "tr2"])
    chosen_tr, _ = select_centroid_sentence(only_train)
    assert chosen_tr in {"slice carrots", "slice carrots finely"}
    assert "secret" not in chosen_tr


def test_converted_gt_works_with_load_ground_truth_and_build_samples(tmp_path: Path) -> None:
    raw = {
        "database": {
            "vid_a": _make_entry("training", "100", duration=10.0, segments=[(0.0, 5.0, "cut garlic"), (5.0, 10.0, "fry")]),
            "vid_b": _make_entry("validation", "100", duration=8.0, segments=[(0.0, 8.0, "boil pasta")]),
        }
    }
    converted, _ = convert_annotations(raw)
    ann_path = tmp_path / "youcook2_gt.json"
    ann_path.write_text(json.dumps(converted), encoding="utf-8")

    gt = load_ground_truth([ann_path])
    assert set(gt) == {"vid_a", "vid_b"}
    samples = build_samples(gt, ["vid_a", "vid_b"])
    assert len(samples) == 5  # 3 segments for 10s + 2 segments for 8s
    by_vid = {v: [s for s in samples if s.vid == v] for v in ("vid_a", "vid_b")}
    assert by_vid["vid_a"][0].refs == ("cut garlic",)
    assert by_vid["vid_a"][1].refs == ("cut garlic", "fry")
    assert by_vid["vid_b"][0].refs == ("boil pasta",)


def test_prepare_script_writes_files_and_extractor_loads_all_ids(tmp_path: Path) -> None:
    raw = _synthetic_db()
    ann_file = tmp_path / "youcookii_annotations_trainval.json"
    ann_file.write_text(json.dumps(raw), encoding="utf-8")
    videos_root = tmp_path / "videos"
    (videos_root / "nested" / "sub").mkdir(parents=True)
    for i, vid in enumerate(sorted(raw["database"])):
        ext = (".mp4", ".mkv", ".webm")[i % 3]
        folder = videos_root / "nested" / "sub" if i % 2 else videos_root
        (folder / f"{vid}{ext}").write_bytes(b"fake")

    out_dir = tmp_path / "prep"
    cov = prepare(ann_file, videos_root, out_dir)
    for fname in ("ann_trainval.json", "ann_test.json", "train_ids.txt", "dev_ids.txt", "test_ids.txt", "all_ids.txt", "coverage.json"):
        assert (out_dir / fname).is_file()
    tv = json.loads((out_dir / "ann_trainval.json").read_text(encoding="utf-8"))
    te = json.loads((out_dir / "ann_test.json").read_text(encoding="utf-8"))
    assert not (set(tv) & set(te))
    assert cov["test"]["used"] == 4

    ext_args = argparse.Namespace(ids_file=str(out_dir / "all_ids.txt"), split_json="", lists=[], shard=0, num_shards=1, limit=0)
    assert load_ids(ext_args) == sorted(raw["database"])


def test_eval_pt_e7_test_end_to_end_cpu_with_prefix_and_baselines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = {
        "database": {
            "tr_0": _make_entry("training", "100", duration=8.0, segments=[(0.0, 8.0, "chop onions in bowl")]),
            "tr_1": _make_entry("training", "100", duration=8.0, segments=[(0.0, 8.0, "chop onions on board")]),
            "tr_2": _make_entry("training", "100", duration=8.0, segments=[(0.0, 8.0, "fry onions in pan")]),
            "te_0": _make_entry("validation", "100", duration=8.0, segments=[(0.0, 8.0, "chop onions in bowl")]),
            "te_1": _make_entry("validation", "100", duration=8.0, segments=[(0.0, 8.0, "fry onions in pan")]),
        }
    }
    prep_dir = tmp_path / "prep"
    prep_dir.mkdir()
    res = prepare_youcook2(raw, raw["database"].keys())
    (prep_dir / "ann_trainval.json").write_text(json.dumps(res["ann_trainval"]), encoding="utf-8")
    (prep_dir / "ann_test.json").write_text(json.dumps(res["ann_test"]), encoding="utf-8")
    (prep_dir / "train_ids.txt").write_text("\n".join(res["splits"]["train"]) + "\n", encoding="utf-8")
    (prep_dir / "test_ids.txt").write_text("\n".join(res["splits"]["test"]) + "\n", encoding="utf-8")
    (prep_dir / "coverage.json").write_text(json.dumps(res["coverage"]), encoding="utf-8")

    feats_dir = tmp_path / "feats"
    feats_dir.mkdir()
    rng = np.random.default_rng(7)
    for vid in raw["database"]:
        t = np.arange(9, dtype=np.float32)
        np.savez(
            feats_dir / f"{vid}.npz",
            cls=rng.normal(size=(9, 4)).astype(np.float16),
            proj=rng.normal(size=(9, 4)).astype(np.float16),
            times=t,
            frame_pts=t,
        )

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    bpe = PureBPETokenizer.fit(["chop onions in bowl", "fry onions in pan"], vocab_size=280)
    bpe.save(run_dir / "pure_bpe_vocab.json")
    cfg = C1Config(feat_dim=4, d_model=16, n_heads=2, enc_layers=1, dec_layers=1, vocab_size=len(bpe), max_len=8, prefix_len=4)
    torch.manual_seed(0)
    model = C1Captioner(cfg).eval()
    ckpt = run_dir / "best.pt"
    torch.save({"config": cfg.to_dict(), "model": model.state_dict(), "epoch": 1, "train_args": {"window_sec": 32.0}}, ckpt)

    def _stub_live_score(pred_file: Path, gt_files: list[Path]) -> dict[str, Any]:
        preds = json.loads(pred_file.read_text(encoding="utf-8"))["results"]
        gts = load_ground_truth(gt_files)
        per_video: dict[str, dict[str, list[float]]] = {}
        for vid, segs in preds.items():
            ref = gts[vid]["sentences"][0]
            s = float(np.mean([_brute_unigram_f1(seg["sentence"], ref) for seg in segs]))
            per_video[vid] = {m: [s, s, s] for m in ("LS", "hLS", "wLS", "whLS")}
        mean_v = round(100.0 * float(np.mean([pv["LS"][0] for pv in per_video.values()])), 2)
        summary = {m: {"Bleu_4": mean_v, "METEOR": mean_v, "ROUGE_L": mean_v} for m in ("LS", "hLS", "wLS", "whLS")}
        return {"n_videos": len(per_video), "summary_x100": summary, "per_video": per_video}

    monkeypatch.setattr("scripts.eval_pt_e7_test.live_score", _stub_live_score)
    report = evaluate_test(ckpt=ckpt, features_dir=feats_dir, data_dir=prep_dir, device="cpu")

    report_path = run_dir / "test_youcook2" / "TEST_REPORT.json"
    assert report_path.is_file()
    assert list(report["subsets"]) == ["all"]
    assert report["kinetics_overlap_note"] == KINETICS_OVERLAP_NOTE
    assert "no_prefix" in report
    assert "uniq_ratio" in report and "coverage" in report
    assert report["baselines"]["centroid"]["subsets"]["all"]["gap_LS"]["METEOR"]["gap"] == 0.0
    assert report["baselines"]["knn"]["window_sec"] == 32.0
    assert report["baselines"]["knn"]["n_videos"] == 2


def _find_bash() -> str | None:
    candidates: list[str] = []
    found = shutil.which("bash")
    if found and "system32" not in found.lower():
        candidates.append(found)
    for path in (Path("C:/Program Files/Git/bin/bash.exe"), Path("C:/Program Files/Git/usr/bin/bash.exe")):
        if path.is_file() and str(path) not in candidates:
            candidates.append(str(path))
    for cand in candidates:
        probe = subprocess.run([cand, "-c", "true"], capture_output=True, check=False)
        if probe.returncode == 0:
            return cand
    return None


def test_run_pt_e7_sh_exits_1_when_ann_missing_and_files_have_clean_encoding(tmp_path: Path) -> None:
    created = [
        ROOT / "online_lvc_pt/youcook2.py",
        ROOT / "scripts/prepare_youcook2_pt.py",
        ROOT / "scripts/eval_pt_e7_test.py",
        ROOT / "scripts/run_pt_e7.sh",
        ROOT / "tests/test_pt_e7.py",
    ]
    for path in created:
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM in {path}"
    assert b"\r\n" not in (ROOT / "scripts/run_pt_e7.sh").read_bytes(), "run_pt_e7.sh must use LF line endings"

    bash = _find_bash()
    if bash is None:
        pytest.skip("bash not available")

    missing_ann = tmp_path / "does_not_exist_youcook2.json"
    env = {**os.environ, "ANN": str(missing_ann), "VIDEOS": str(tmp_path)}
    proc = subprocess.run(
        [bash, "scripts/run_pt_e7.sh"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 1
    assert "ANN" in combined and "does_not_exist_youcook2.json" in combined
    assert not (ROOT / "output/pt_e7").exists()
