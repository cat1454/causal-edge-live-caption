"""Live Score (LS / hLS / wLS / whLS) for ActivityNet Captions, faithful to the official LVC toolkit.

Port of `third_party/lvc_official/generate_results_lvc.py` + `average_scores.py` (Blanco-Fernandez et al.,
"Live Video Captioning", MTAP 2025, https://github.com/gramuah/lvc). Identical scoring logic; the only change is
that every distinct caption is PTB-tokenised once up front (the official script spawns a Java tokenizer twice per
segment, which takes days on the 4,926 validation videos). Tokenisation is per caption, so results are unchanged.

Faithfulness notes (reproduced on purpose, documented so results are read correctly):
  * the column the toolkit and paper call "Bleu_4" is computed with `Bleu(1)` and `score[0]`, i.e. BLEU-1;
  * a segment overlapping no ground-truth event (tIoU >= 0.001) is scored against a random string (~0) and counts
    as a false positive for the weighted variants;
  * the running score is recursive: LS_t = (sum of the previous LS values + gamma_t) / (t + 1), i.e. a mean of
    means, not the mean of raw segment scores written as Eq. (2) in the paper (same for the history variants);
  * per video the reported number is the mean over time of the running LS series; then the mean over videos.

Validated: identical to the official script to 2e-16 on 15 videos (all 4 variants), and reproduces the paper's
Table 6 at Δt=120 from the authors' released captions (LS 19.45 / 9.41 / 21.30 vs 19.45 / 9.40 / 21.29).

Prediction file format (official): {"version", "external_data", "results": {video_id: [{"timestamp": [s, e],
"sentence": str}, ...]}} with one entry per consecutive Δt segment, in time order.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
TOOLKIT = PROJECT / "third_party" / "lvc_official"
TIOU = 0.001
HISTORY_WINDOW = 5
METRICS = ("Bleu_4", "METEOR", "ROUGE_L")
MODES = {"LS": (False, False), "hLS": (False, True), "wLS": (True, False), "whLS": (True, True)}


def _toolkit():
    if str(TOOLKIT) not in sys.path:
        sys.path.insert(0, str(TOOLKIT))
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    return Bleu, Meteor, Rouge, PTBTokenizer


def remove_nonascii(text: str) -> str:
    return "".join(c if ord(c) < 128 else " " for c in text)


def tiou(a: list[float], b: list[float]) -> float:
    """Exact copy of the toolkit's `ANETcaptions.iou`."""
    inter = max(0.0, min(b[1], a[1]) - max(b[0], a[0]))
    union = min(max(b[1], a[1]) - min(b[0], a[0]), b[1] - b[0] + a[1] - a[0])
    return inter / (union + 1e-8)


def load_ground_truth(paths: list[Path]) -> dict[str, dict]:
    """First file wins, as in the toolkit (`gts[0].get(vid, gts[1].get(vid))`)."""
    merged: dict[str, dict] = {}
    for p in paths:
        for vid, ann in json.loads(p.read_text(encoding="utf-8")).items():
            merged.setdefault(vid, ann)
    return merged


class SegmentScorer:
    """Scores one predicted segment against its overlapping ground-truth sentences (toolkit semantics)."""

    def __init__(self, captions: set[str]):
        bleu, meteor, rouge, ptb = _toolkit()
        self.bleu, self.meteor, self.rouge = bleu(1), meteor(), rouge()
        clean = sorted({remove_nonascii(c) for c in captions})
        with redirect_stdout(io.StringIO()):
            tok = ptb().tokenize({i: [{"caption": c}] for i, c in enumerate(clean)})
        self.tok = {c: tok[i][0] for i, c in enumerate(clean)}

    def score(self, pred: str, refs: list[str]) -> tuple[list[float], bool]:
        if not refs:
            return [0.0, 0.0, 0.0], False
        p = self.tok[remove_nonascii(pred)]
        res = {i: [p] for i in range(len(refs))}
        gts = {i: [self.tok[remove_nonascii(r)]] for i, r in enumerate(refs)}
        with redirect_stdout(io.StringIO()):
            b, _ = self.bleu.compute_score(gts, res)
            m, _ = self.meteor.compute_score(gts, res)
            r, _ = self.rouge.compute_score(gts, res)
        return [float(b[0]), float(m), float(r)], True


def live_series(seg_scores: list[list[float]], hits: list[bool], weighted: bool, history: bool,
                window: int = HISTORY_WINDOW) -> list[list[float]]:
    """Exact port of `ANETcaptions.evaluate_video` given precomputed per-segment scores."""
    live: list[list[float]] = []
    fp_count = 0
    for t, (cur, hit) in enumerate(zip(seg_scores, hits)):
        cur_a = np.array(cur)
        if history:
            delta_window = t + 1 if t < window else window
            win = np.array(live[-(window - 1):] if live else [0] * min(5, len(live)))
            mean = (sum(win) + cur_a) / delta_window
        else:
            mean = (np.sum(live, axis=0) + cur_a) / (t + 1) if t != 0 else cur_a
        if weighted:
            fp_count += 1 if not hit else 0
            if history:
                if fp_count > (window - 1):
                    fp_count = (window - 1) if hit else window
                fpw = fp_count / ((t + 1) if t <= (window - 1) else window)
            else:
                fpw = fp_count / ((t + 1) if t != 0 else 1)
            mean = mean * np.exp(-fpw)
        live.append(mean.tolist())
    return live


def evaluate(pred_file: Path, gt_files: list[Path], max_videos: int = 0) -> dict[str, object]:
    preds = json.loads(pred_file.read_text(encoding="utf-8"))["results"]
    gts = load_ground_truth(gt_files)
    vids = [v for v in preds if v in gts]
    if max_videos:
        vids = vids[:max_videos]
    captions = {s["sentence"] for v in vids for s in preds[v]} | {c for v in vids for c in gts[v]["sentences"]}
    scorer = SegmentScorer(captions)
    per_video: dict[str, dict[str, list[float]]] = {}
    for n, vid in enumerate(vids, 1):
        segs, hits = [], []
        for seg in preds[vid]:
            refs = [gts[vid]["sentences"][i] for i, ts in enumerate(gts[vid]["timestamps"])
                    if tiou(seg["timestamp"], ts) >= TIOU]
            sc, hit = scorer.score(seg["sentence"], refs)
            segs.append(sc)
            hits.append(hit)
        per_video[vid] = {}
        for mode, (weighted, history) in MODES.items():
            series = np.array(live_series(segs, hits, weighted, history))
            per_video[vid][mode] = series.mean(axis=0).tolist() if len(series) else [0.0, 0.0, 0.0]
        per_video[vid]["fp_rate"] = [1.0 - float(np.mean(hits))] if hits else [0.0]
        if n % 250 == 0:
            print(f"[LS] {n}/{len(vids)} videos", flush=True)
    summary = {mode: {m: round(100 * float(np.mean([pv[mode][i] for pv in per_video.values()])), 2)
                      for i, m in enumerate(METRICS)} for mode in MODES}
    summary["fp_rate_pct"] = round(100 * float(np.mean([pv["fp_rate"][0] for pv in per_video.values()])), 2)
    return {"n_videos": len(vids), "summary_x100": summary, "per_video": per_video,
            "note": "Bleu_4 column = BLEU-1 (as in the official LVC toolkit)"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--gt", type=Path, action="append",
                    default=None, help="defaults to the toolkit's val_1.json + val_2.json")
    ap.add_argument("--max-videos", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    gt = args.gt or [TOOLKIT / "data/validation/val_1.json", TOOLKIT / "data/validation/val_2.json"]
    result = evaluate(args.pred, gt, args.max_videos)
    print(json.dumps({"n_videos": result["n_videos"], **result["summary_x100"]}, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
