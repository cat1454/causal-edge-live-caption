"""E1: training-free visual kNN baseline for live captioning (direction A, docs/DE_XUAT_HUONG_A_PRETRAIN.md §3).

Key of an emission point = mean of the frozen CLIP joint-space embeddings (`proj`) of the frames visible at the
segment end within the last W seconds (causal, same window as C1). For every dev/test emission point, the
nearest train emission point (cosine) gives its caption: the sentence of the ground-truth event that overlaps
that train segment most. No parameters are learned; W is chosen on dev; test is scored once.

  python -m scripts.e1_knn_baseline_pt --features-dir <npz dir> --out-dir output/pt_e1 [--test]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from online_lvc_pt.c1_data import (
    DELTA_SEC,
    LS_TIOU,
    FeatureBank,
    segment_windows,
    tiou,
    window_features,
)
from scripts.lvc_grounding_gap import paired_gap, shuffle_predictions
from scripts.lvc_live_score import evaluate as live_score

ROOT = Path(__file__).resolve().parents[1]
ANN_TRAIN = ROOT / "data/stream_activitynet/annotations/train.json"
VAL = ROOT / "third_party/lvc_official/data/validation"
SPLIT = ROOT / "output/split_v4/split_v4.json"


def window_key(bank: FeatureBank, vid: str, emit: float, window_sec: float) -> np.ndarray:
    f, _ = window_features(bank, vid, emit, window_sec)
    v = f.mean(0)
    return v / max(1e-6, float(np.linalg.norm(v)))


def train_index(bank: FeatureBank, ann: dict, vids: list[str], window_sec: float
                ) -> tuple[np.ndarray, list[str]]:
    keys, caps = [], []
    for vid in vids:
        if vid not in bank or vid not in ann:
            continue
        a = ann[vid]
        for s, e in segment_windows(float(a["duration"]), DELTA_SEC):
            ov = [tiou((s, e), ts) for ts in a["timestamps"]]
            if max(ov, default=0.0) < LS_TIOU:
                continue
            keys.append(window_key(bank, vid, e, window_sec))
            caps.append(a["sentences"][int(np.argmax(ov))].strip())
    return np.stack(keys).astype(np.float16), caps


def nearest_captions(index: np.ndarray, caps: list[str], queries: np.ndarray, device: str, chunk: int = 4096
                     ) -> list[str]:
    dtype = torch.float16 if device == "cuda" else torch.float32
    idx = torch.from_numpy(index).to(device=device, dtype=dtype)
    out: list[str] = []
    for i in range(0, len(queries), chunk):
        q = torch.from_numpy(queries[i:i + chunk]).to(device=device, dtype=dtype)
        out += [caps[j] for j in (q @ idx.T).argmax(1).tolist()]
    return out


def knn_predictions(bank: FeatureBank, durations: dict[str, float], index: np.ndarray, caps: list[str],
                    window_sec: float, device: str) -> dict[str, list[dict]]:
    vids = [v for v in sorted(durations) if v in bank]
    grid = {v: segment_windows(durations[v], DELTA_SEC) for v in vids}
    queries = np.stack([window_key(bank, v, e, window_sec) for v in vids for _, e in grid[v]])
    it = iter(nearest_captions(index, caps, queries, device))
    return {v: [{"timestamp": [s, e], "sentence": next(it)} for s, e in grid[v]] for v in vids}


def score(preds: dict[str, list[dict]], gt_files: list[Path], out_dir: Path, tag: str) -> dict:
    sub = {"version": "VERSION 1.0", "external_data": {"used": False}, "results": preds}
    p, ps = out_dir / f"{tag}_pred.json", out_dir / f"{tag}_pred_shuffled.json"
    p.write_text(json.dumps(sub), encoding="utf-8")
    ps.write_text(json.dumps(shuffle_predictions(sub)), encoding="utf-8")
    own, shuf = live_score(p, gt_files), live_score(ps, gt_files)
    gap = paired_gap(own["per_video"], shuf["per_video"])["LS"]
    sents = [s["sentence"] for segs in preds.values() for s in segs]
    res = {"n_videos": own["n_videos"], "LS": own["summary_x100"]["LS"], "gap_LS": gap,
           "uniq_ratio": round(len(set(sents)) / max(1, len(sents)), 4)}
    (out_dir / f"{tag}_scores.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features-dir", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "output/pt_e1"))
    ap.add_argument("--windows", type=float, nargs="+", default=[8.0, 16.0, 32.0])
    ap.add_argument("--test", action="store_true", help="score the dev-selected W once on the test split")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    split = json.loads(SPLIT.read_text(encoding="utf-8"))["activitynet"]
    ann = json.loads(ANN_TRAIN.read_text(encoding="utf-8"))
    bank = FeatureBank.from_dir(Path(args.features_dir), sorted(set(split["train"]) | set(split["dev"])), key="proj")
    dev_gt = out_dir / "dev_gt.json"
    dev_gt.write_text(json.dumps({v: ann[v] for v in split["dev"] if v in ann}), encoding="utf-8")
    dev_dur = {v: float(ann[v]["duration"]) for v in split["dev"] if v in ann}
    results = {}
    for w in args.windows:
        index, caps = train_index(bank, ann, split["train"], w)
        results[w] = score(knn_predictions(bank, dev_dur, index, caps, w, device), [dev_gt], out_dir, f"dev_W{w:g}")
        print(f"[E1] dev W={w}: LS {results[w]['LS']} gap METEOR {results[w]['gap_LS']['METEOR']['gap']}", flush=True)
    best_w = max(results, key=lambda w: results[w]["LS"]["METEOR"])
    summary = {"selected_W": best_w, "dev": {str(k): v for k, v in results.items()}}
    if args.test:
        val = [json.loads((VAL / f).read_text(encoding="utf-8")) for f in ("val_1.json", "val_2.json")]
        test_dur = {v: float((val[0].get(v) or val[1][v])["duration"]) for v in split["test"]}
        test_bank = FeatureBank.from_dir(Path(args.features_dir), split["test"], key="proj")
        index, caps = train_index(bank, ann, split["train"], best_w)
        summary["test"] = score(knn_predictions(test_bank, test_dur, index, caps, best_w, device),
                                [VAL / "val_1.json", VAL / "val_2.json"], out_dir, f"test_W{best_w:g}")
    (out_dir / "SUMMARY.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({"selected_W": best_w, "test": summary.get("test", {}).get("LS")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
