"""Grounding gap for Live Score: how much of a model's LS depends on actually watching *its* video.

On ActivityNet val a single fixed sentence chosen on train ("A man is seen standing on a ladder and speaking to
the camera.") scores LS 21.82 / 9.30 / 23.09, above the published LVC model (19.45 / 9.41 / 21.30), so raw LS
mostly measures ActivityNet phrasing. This script re-scores the same captions after a cyclic shift across videos
(every video receives another video's captions, segment by segment) and reports, per variant and scorer,

    gap = LS(own video) - LS(shuffled)      with a 95% bootstrap CI over videos (paired),

plus the fraction of LS that is video-specific. Inputs are per-video outputs of `scripts.lvc_live_score --out`.

  python -m scripts.lvc_grounding_gap --pred PRED.json --own OWN_SCORES.json [--shuffled SHUF_SCORES.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.lvc_live_score import METRICS, MODES, evaluate

BOOTSTRAP = 2000
SEED = 20261201


def shuffle_predictions(pred: dict) -> dict:
    """Cyclic shift of captions across sorted video ids (a derangement); timestamps stay with the target video."""
    vids = sorted(pred["results"])
    donor = dict(zip(vids, vids[1:] + vids[:1]))
    out = {}
    for v in vids:
        sents = [s["sentence"] for s in pred["results"][donor[v]]]
        out[v] = [{**seg, "sentence": sents[i % len(sents)]} for i, seg in enumerate(pred["results"][v])]
    return {**pred, "results": out}


def paired_gap(own: dict[str, dict], shuf: dict[str, dict]) -> dict[str, dict[str, dict[str, float]]]:
    vids = sorted(set(own) & set(shuf))
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(vids), size=(BOOTSTRAP, len(vids)))
    report: dict[str, dict[str, dict[str, float]]] = {}
    for mode in MODES:
        report[mode] = {}
        for i, metric in enumerate(METRICS):
            a = np.array([own[v][mode][i] for v in vids]) * 100
            b = np.array([shuf[v][mode][i] for v in vids]) * 100
            d = a - b
            boots = d[idx].mean(axis=1)
            report[mode][metric] = {"own": round(float(a.mean()), 2), "shuffled": round(float(b.mean()), 2),
                                    "gap": round(float(d.mean()), 2),
                                    "ci95": [round(float(np.percentile(boots, 2.5)), 2),
                                             round(float(np.percentile(boots, 97.5)), 2)],
                                    "video_specific_pct": round(100 * float(d.mean()) / max(1e-9, float(a.mean())), 1)}
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--own", type=Path, required=True, help="lvc_live_score --out file for --pred")
    ap.add_argument("--shuffled", type=Path, default=None, help="reuse an existing scored shuffle")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    own = json.loads(args.own.read_text(encoding="utf-8"))["per_video"]
    if args.shuffled and args.shuffled.exists():
        shuf = json.loads(args.shuffled.read_text(encoding="utf-8"))["per_video"]
    else:
        shuf_pred = args.pred.with_name(args.pred.stem + "_shuffled.json")
        shuf_pred.write_text(json.dumps(shuffle_predictions(json.loads(args.pred.read_text(encoding="utf-8")))),
                             encoding="utf-8")
        gt = [Path(__file__).resolve().parents[1] / "third_party/lvc_official/data/validation" / f
              for f in ("val_1.json", "val_2.json")]
        shuf = evaluate(shuf_pred, gt)["per_video"]
    report = paired_gap(own, shuf)
    print(json.dumps(report["LS"], indent=1))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
