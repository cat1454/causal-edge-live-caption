"""Python 3 port of the official ActivityNet Captions dense-captioning evaluator.

Source: github.com/ranjaykrishna/densevid_eval @ 9d4045aced3d827834a5d2da3c9f0692e3f33c1c (MIT, Ranjay Krishna),
kept read-only in `third_party/densevid_eval/`. The original is Python 2 only.

Same logic as `evaluate.py`:
  * for each tIoU, every prediction is paired with every ground-truth sentence (all reference files) whose
    tIoU with it is >= the threshold; a prediction overlapping nothing is paired with a random garbage string;
  * scores are computed per video on that video's pairs, then averaged over all ground-truth videos
    (a video without predictions scores 0), then averaged over the tIoUs (default 0.3 / 0.5 / 0.7 / 0.9);
  * detection precision / recall use a strict `>` threshold, best over reference files, as in the original.

Deliberate differences (do not change the numbers beyond noise):
  * garbage strings come from a seeded RNG (the original is unseeded; garbage pairs score ~0 either way);
  * captions are PTB-tokenised once per tIoU instead of once per scorer (identical tokens);
  * CIDEr uses the standard coco-caption wrapper around the toolkit's `CiderScorer` (CIDEr-D). The LVC
    toolkit's own `cider.py` wrapper is modified to score only the first pair, so it is not used here.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import string
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLKIT = ROOT / "third_party" / "lvc_official"
DEFAULT_TIOUS = (0.3, 0.5, 0.7, 0.9)
SOURCE_COMMIT = "9d4045aced3d827834a5d2da3c9f0692e3f33c1c"


def iou(a: list[float], b: list[float]) -> float:
    """Exact copy of `ANETcaptions.iou`."""
    inter = max(0.0, min(b[1], a[1]) - max(b[0], a[0]))
    union = min(max(b[1], a[1]) - min(b[0], a[0]), b[1] - b[0] + a[1] - a[0])
    return inter / (union + 1e-8)


def remove_nonascii(text: str) -> str:
    return "".join(c if ord(c) < 128 else " " for c in text)


def _random_string(rng: random.Random) -> str:
    return "".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(10, 20)))


def gt_video_ids(gts: list[dict[str, Any]]) -> list[str]:
    vids: set[str] = set()
    for gt in gts:
        vids |= set(gt)
    return sorted(vids)


def pair_predictions(preds: dict[str, list[dict]], gts: list[dict[str, Any]], tiou: float, seed: int = 0
                     ) -> tuple[dict[int, list[dict]], dict[int, list[dict]], dict[str, list[int]]]:
    """(res, gts, video -> pair ids) exactly as `evaluate_tiou` builds them."""
    rng = random.Random(seed)
    res: dict[int, list[dict]] = {}
    ref: dict[int, list[dict]] = {}
    vid2ids: dict[str, list[int]] = {}
    uid = 0
    for vid in gt_video_ids(gts):
        vid2ids[vid] = []
        for pred in preds.get(vid, []):
            added = False
            for gt in gts:
                if vid not in gt:
                    continue
                for idx, ts in enumerate(gt[vid]["timestamps"]):
                    if iou(pred["timestamp"], ts) >= tiou:
                        res[uid] = [{"caption": remove_nonascii(pred["sentence"])}]
                        ref[uid] = [{"caption": remove_nonascii(gt[vid]["sentences"][idx])}]
                        vid2ids[vid].append(uid)
                        uid += 1
                        added = True
            if not added:
                res[uid] = [{"caption": remove_nonascii(pred["sentence"])}]
                ref[uid] = [{"caption": _random_string(rng)}]
                vid2ids[vid].append(uid)
                uid += 1
    return res, ref, vid2ids


def detection_precision_recall(preds: dict[str, list[dict]], gts: list[dict[str, Any]], tiou: float
                               ) -> tuple[float, float]:
    """Port of `evaluate_detection` (strict `>`; best over reference files; empty prediction list -> 0)."""
    vids = gt_video_ids(gts)
    precision, recall = [0.0] * len(vids), [0.0] * len(vids)
    for i, vid in enumerate(vids):
        best_p = best_r = 0.0
        for gt in gts:
            if vid not in gt:
                continue
            refs = gt[vid]["timestamps"]
            ref_cov: set[int] = set()
            pred_cov: set[int] = set()
            vid_preds = preds.get(vid)
            if vid_preds is not None:
                for pi, pred in enumerate(vid_preds):
                    for ri, ts in enumerate(refs):
                        if iou(pred["timestamp"], ts) > tiou:
                            ref_cov.add(ri)
                            pred_cov.add(pi)
                if vid_preds:
                    best_p = max(best_p, len(pred_cov) / len(vid_preds))
            best_r = max(best_r, len(ref_cov) / len(refs))
        precision[i], recall[i] = best_p, best_r
    return float(np.mean(precision)), float(np.mean(recall))


class StandardCider:
    """coco-caption `Cider.compute_score` (loops over all ids) on the toolkit's standard `CiderScorer`."""

    def __init__(self, n: int = 4, sigma: float = 6.0):
        self.n, self.sigma = n, sigma

    def compute_score(self, gts: dict, res: dict) -> tuple[float, np.ndarray]:
        from pycocoevalcap.cider.cider_scorer import CiderScorer

        scorer = CiderScorer(n=self.n, sigma=self.sigma)
        for key, refs in gts.items():
            hypo = res[key]
            assert isinstance(hypo, list) and len(hypo) == 1 and isinstance(refs, list) and refs
            scorer += (hypo[0], refs)
        return scorer.compute_score()


def _scorers() -> list[tuple[Any, Any]]:
    if str(TOOLKIT) not in sys.path:
        sys.path.insert(0, str(TOOLKIT))
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge

    return [(Bleu(4), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]), (Meteor(), "METEOR"), (Rouge(), "ROUGE_L"),
            (StandardCider(), "CIDEr")]


def _tokenize(captions: dict[int, list[dict]]) -> dict[int, list[str]]:
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    if not captions:
        return {}
    with redirect_stdout(io.StringIO()):
        return PTBTokenizer().tokenize(captions)


def evaluate_tiou(preds: dict[str, list[dict]], gts: list[dict[str, Any]], tiou: float, scorers: list,
                  seed: int = 0) -> dict[str, float]:
    res, ref, vid2ids = pair_predictions(preds, gts, tiou, seed)
    tok_res, tok_ref = _tokenize(res), _tokenize(ref)
    out: dict[str, float] = {}
    for scorer, method in scorers:
        per_video = []
        for ids in vid2ids.values():
            if not ids:
                per_video.append([0.0] * len(method) if isinstance(method, list) else 0.0)
                continue
            with redirect_stdout(io.StringIO()):
                score, _ = scorer.compute_score({i: tok_ref[i] for i in ids}, {i: tok_res[i] for i in ids})
            per_video.append(score)
        mean = np.mean(np.array(per_video, dtype=float), axis=0)
        if isinstance(method, list):
            out.update({m: float(mean[k]) for k, m in enumerate(method)})
        else:
            out[method] = float(mean)
    return out


def evaluate(preds: dict[str, list[dict]], gts: list[dict[str, Any]], tious: tuple[float, ...] = DEFAULT_TIOUS,
             max_proposals: int = 1000, seed: int = 0) -> dict[str, Any]:
    preds = {v: p[:max_proposals] for v, p in preds.items()}
    scorers = _scorers()
    per_tiou: dict[str, dict[str, float]] = {}
    for t in tious:
        scores = evaluate_tiou(preds, gts, t, scorers, seed)
        p, r = detection_precision_recall(preds, gts, t)
        per_tiou[str(t)] = {**scores, "Precision": p, "Recall": r}
        print(f"[densevid] tIoU {t}: METEOR {100 * scores['METEOR']:.3f} CIDEr {100 * scores['CIDEr']:.3f}",
              flush=True)
    metrics = next(iter(per_tiou.values())).keys()
    mean = {m: round(100 * float(np.mean([per_tiou[str(t)][m] for t in tious])), 4) for m in metrics}
    return {"evaluator": f"densevid_eval py3 port @ {SOURCE_COMMIT}", "tious": list(tious),
            "n_gt_videos": len(gt_video_ids(gts)), "n_pred_videos": len(set(preds) & set(gt_video_ids(gts))),
            "mean_x100": mean, "per_tiou": per_tiou}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--gt", type=Path, action="append", default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    gt_paths = args.gt or [TOOLKIT / "data/validation/val_1.json", TOOLKIT / "data/validation/val_2.json"]
    gts = [json.loads(p.read_text(encoding="utf-8")) for p in gt_paths]
    preds = json.loads(args.pred.read_text(encoding="utf-8"))["results"]
    result = evaluate(preds, gts)
    print(json.dumps(result["mean_x100"], indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
