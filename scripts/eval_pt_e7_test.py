"""E7: score a C1 checkpoint ONCE on the YouCook2 test split alongside train-only centroid and kNN baselines.

Reports Live Score (BLEU-1*/METEOR/ROUGE-L), shuffled Live Score, paired grounding gap with bootstrap CI95
(`all` subset only; no Kinetics overlap list exists for YouCook2), `uniq_ratio`, and coverage. Writes
`TEST_REPORT.json` into `<ckpt_dir>/test_youcook2/` by default.

  python -m scripts.eval_pt_e7_test --ckpt output/pt_c1/e7_youcook2_main/best.pt \
      --features-dir D:/datasets/youcook2_clip_l14_1fps [--data-dir output/pt_e7]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from online_lvc_pt.c1_data import DELTA_SEC, FeatureBank, segment_windows
from online_lvc_pt.c1_infer import live_predictions
from online_lvc_pt.youcook2 import select_centroid_sentence
from scripts.e1_knn_baseline_pt import knn_predictions, train_index, window_key
from scripts.eval_pt_c1_test import load_c1
from scripts.lvc_grounding_gap import paired_gap, shuffle_predictions
from scripts.lvc_live_score import evaluate as live_score
from scripts.train_pt_c1 import _amp_dtype

__all__ = [
    "KINETICS_OVERLAP_NOTE",
    "build_arg_parser",
    "centroid_predictions",
    "evaluate_baselines",
    "evaluate_test",
    "main",
    "score_predictions",
    "select_centroid_sentence",
    "train_sentences_only",
    "window_key",
]

DEFAULT_DATA_DIR = Path("output/pt_e7")
DEFAULT_KNN_WINDOW = 32.0
KINETICS_OVERLAP_NOTE = "No Kinetics overlap list exists for YouCook2; reporting 'all' subset only."


def _read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def train_sentences_only(ann_trainval: dict[str, dict[str, Any]], train_ids: list[str]) -> list[str]:
    """Collect captions strictly from `train_ids`, never dev or test."""
    return [sent for vid in train_ids if vid in ann_trainval for sent in ann_trainval[vid]["sentences"]]


def centroid_predictions(durations: dict[str, float], sentence: str) -> dict[str, list[dict[str, Any]]]:
    """Emit one fixed sentence for every Δt segment on the live evaluation grid."""
    return {
        vid: [{"timestamp": [s, e], "sentence": sentence} for s, e in segment_windows(dur, DELTA_SEC)]
        for vid, dur in sorted(durations.items())
    }


def score_predictions(
    preds: dict[str, list[dict[str, Any]]],
    gt_path: Path,
    out_dir: Path,
    tag: str,
) -> dict[str, Any]:
    """Write predictions + cyclic shuffle, score with Live Score, and compute paired grounding gap."""
    sub = {"version": "VERSION 1.0", "external_data": {"used": False}, "results": preds}
    pred_path = out_dir / f"{tag}_pred.json"
    shuf_path = out_dir / f"{tag}_pred_shuffled.json"
    pred_path.write_text(json.dumps(sub), encoding="utf-8")
    shuf_path.write_text(json.dumps(shuffle_predictions(sub)), encoding="utf-8")
    own = live_score(pred_path, [gt_path])
    shuf = live_score(shuf_path, [gt_path])
    vids = sorted(set(own["per_video"]) & set(shuf["per_video"]))
    sents = [seg["sentence"] for segs in preds.values() for seg in segs]
    return {
        "n_videos": len(vids),
        "LS": own["summary_x100"],
        "LS_shuffled": shuf["summary_x100"]["LS"],
        "subsets": {"all": {"n": len(vids), "gap_LS": paired_gap(own["per_video"], shuf["per_video"])["LS"]}},
        "uniq_ratio": round(len(set(sents)) / max(1, len(sents)), 4),
    }


def evaluate_baselines(
    ann_trainval: dict[str, dict[str, Any]],
    train_ids: list[str],
    eval_durations: dict[str, float],
    features_dir: Path,
    gt_path: Path,
    out_dir: Path,
    device: str,
    knn_window_sec: float = DEFAULT_KNN_WINDOW,
) -> dict[str, Any]:
    """Compute train-only centroid and W=32 kNN baselines on the exact same test videos."""
    train_sents = train_sentences_only(ann_trainval, train_ids)
    chosen, mean_f1 = select_centroid_sentence(train_sents)
    cent_preds = centroid_predictions(eval_durations, chosen)
    cent_scores = score_predictions(cent_preds, gt_path, out_dir, "baseline_centroid")

    train_proj = FeatureBank.from_dir(features_dir, train_ids, key="proj")
    test_proj = FeatureBank.from_dir(features_dir, list(eval_durations), key="proj")
    index, caps = train_index(train_proj, ann_trainval, train_ids, knn_window_sec)
    knn_preds = knn_predictions(test_proj, eval_durations, index, caps, knn_window_sec, device)
    knn_scores = score_predictions(knn_preds, gt_path, out_dir, f"baseline_knn_W{knn_window_sec:g}")
    return {
        "centroid": {
            "sentence": chosen,
            "train_sentences": len(train_sents),
            "train_mean_unigram_f1": round(mean_f1, 6),
            **cent_scores,
        },
        "knn": {
            "window_sec": knn_window_sec,
            "train_index_size": len(caps),
            **knn_scores,
        },
    }


def evaluate_test(
    ckpt: Path,
    features_dir: Path,
    data_dir: Path,
    out_dir: Path | None = None,
    window_sec: float | None = None,
    knn_window_sec: float = DEFAULT_KNN_WINDOW,
    device: str | None = None,
) -> dict[str, Any]:
    """Run one-shot YouCook2 test evaluation for C1 (+ no-prefix if E5) and both baselines."""
    target_dir = out_dir or (ckpt.parent / "test_youcook2")
    target_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    amp = _amp_dtype() if dev == "cuda" else None

    ann_trainval = json.loads((data_dir / "ann_trainval.json").read_text(encoding="utf-8"))
    gt_path = data_dir / "ann_test.json"
    ann_test = json.loads(gt_path.read_text(encoding="utf-8"))
    train_ids = _read_ids(data_dir / "train_ids.txt")
    test_ids = _read_ids(data_dir / "test_ids.txt")
    if set(train_ids) & set(test_ids):
        raise ValueError("train_ids and test_ids must be disjoint")

    model, bpe, payload = load_c1(ckpt, dev)
    win = window_sec or float(payload.get("train_args", {}).get("window_sec", 32.0))
    cls_bank = FeatureBank.from_dir(features_dir, test_ids, key="cls")
    proj_bank = FeatureBank.from_dir(features_dir, test_ids, key="proj")
    eval_durations = {
        v: float(ann_test[v]["duration"]) for v in test_ids if v in ann_test and v in cls_bank and v in proj_bank
    }
    if not eval_durations:
        raise ValueError(f"No test videos with features found in {features_dir}")

    preds = live_predictions(model, cls_bank, eval_durations, bpe, win, dev, amp_dtype=amp)
    c1_scores = score_predictions(preds, gt_path, target_dir, "test")

    cov: dict[str, Any] = {"test_videos": len(test_ids), "with_features": len(eval_durations)}
    cov_file = data_dir / "coverage.json"
    if cov_file.is_file():
        cov["prepare"] = json.loads(cov_file.read_text(encoding="utf-8"))

    report: dict[str, Any] = {
        "benchmark": "youcook2",
        "ckpt": str(ckpt),
        "ckpt_epoch": payload.get("epoch"),
        "dev_row": payload.get("row"),
        "window_sec": win,
        "kinetics_overlap_note": KINETICS_OVERLAP_NOTE,
        "coverage": cov,
        **c1_scores,
    }
    if model.cfg.prefix_len > 0:
        nop_preds = live_predictions(model, cls_bank, eval_durations, bpe, win, dev, amp_dtype=amp, use_prefix=False)
        report["no_prefix"] = score_predictions(nop_preds, gt_path, target_dir, "test_noprefix")

    report["baselines"] = evaluate_baselines(
        ann_trainval, train_ids, eval_durations, features_dir, gt_path, target_dir, dev, knn_window_sec
    )
    (target_dir / "TEST_REPORT.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--features-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: <ckpt_dir>/test_youcook2")
    ap.add_argument("--window-sec", type=float, default=None, help="default: the value used in training")
    ap.add_argument("--knn-window-sec", type=float, default=DEFAULT_KNN_WINDOW)
    ap.add_argument("--device", default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = evaluate_test(
        ckpt=args.ckpt,
        features_dir=args.features_dir,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        window_sec=args.window_sec,
        knn_window_sec=args.knn_window_sec,
        device=args.device,
    )
    print(json.dumps({k: report[k] for k in ("LS", "uniq_ratio")}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
