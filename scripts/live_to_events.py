"""Turn live (one sentence per Δt segment) predictions into events by merging consecutive identical sentences.

The live format emits the same sentence for several segments while an event lasts. Dense-captioning metrics
(densevid_eval, SODA) match predictions to ground-truth events by tIoU, so a 4 s segment almost never reaches
tIoU 0.3 with a ~36 s event. Merging consecutive identical sentences (case and surrounding whitespace ignored)
gives the event view of the same output. Both views are reported; neither changes Live Score.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _key(sentence: str) -> str:
    return sentence.strip().lower()


def merge_consecutive(results: dict[str, list[dict]]) -> dict[str, list[dict]]:
    merged: dict[str, list[dict]] = {}
    for vid, segs in results.items():
        events: list[dict] = []
        for seg in sorted(segs, key=lambda s: s["timestamp"][0]):
            if events and _key(events[-1]["sentence"]) == _key(seg["sentence"]):
                events[-1]["timestamp"] = [events[-1]["timestamp"][0], seg["timestamp"][1]]
            else:
                events.append({"timestamp": list(seg["timestamp"]), "sentence": seg["sentence"]})
        merged[vid] = events
    return merged


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sub = json.loads(args.pred.read_text(encoding="utf-8"))
    out = {"version": sub.get("version", "VERSION 1.0"), "external_data": sub.get("external_data", {}),
           "results": merge_consecutive(sub["results"])}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
