"""Hypothesis `v7-daily`: v5 (DistilGPT-2) retrained with everyday-action tubes added to its train split.

Model, loss, 12 epochs, seeds, normalisation and checkpoint selection on N4-Fixed-Val are exactly those of v5; only the
train rows change. Decision rule: output/pt_c1_v7_daily/CRITERIA.json. Locked-Test is never loaded.

  python -m scripts.train_pt_c1_person_v7_daily --seed 42
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import torch

from scripts.build_pt_c1_v7_daily_data import OUT, V5_DIR
from scripts.prepare_pt_daily_action_full import read_jsonl
from scripts.train_pt_c1_person_v5 import load_packed_cache, log, train_one_backbone

CKPT_STEM = "c1_person_v7daily"
TRAIN_KEYS = ("t", "c", "p", "tr", "co", "cl")


def with_extra(data: dict[str, Any], extra: dict[str, np.ndarray], captions: list[str]) -> dict[str, Any]:
    """Copy of the v5 data with rows appended to train; validation and normalisation are untouched."""
    if any(len(extra[k]) != len(captions) for k in TRAIN_KEYS):
        raise ValueError("extra arrays and captions differ in length")
    grown = {f"tr_{k}": np.concatenate([data[f"tr_{k}"], extra[k].astype(data[f"tr_{k}"].dtype)]) for k in TRAIN_KEYS}
    return {**data, **grown, "tr_caps": [*data["tr_caps"], *captions]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true", help="only report the train size")
    args = ap.parse_args()
    if not (OUT / "CRITERIA.json").is_file():
        raise FileNotFoundError("CRITERIA.json must exist before training")
    data = {k: v for k, v in load_packed_cache(V5_DIR).items() if not k.startswith("te_")}
    with np.load(OUT / "extra_train.npz") as z:
        grown = with_extra(data, {k: z[k] for k in TRAIN_KEYS}, [r["caption"] for r in read_jsonl(OUT / "extra_train.jsonl")])
    info = {"seed": args.seed, "train_before": len(data["tr_caps"]), "train_after": len(grown["tr_caps"])}
    log(json.dumps(info))
    if args.dry_run:
        return 0
    run = train_one_backbone("distilgpt2", args.seed, grown, OUT, epochs=args.epochs,
                             device="cuda" if torch.cuda.is_available() else "cpu", ckpt_stem=CKPT_STEM)
    (OUT / f"run_s{args.seed}.json").write_text(json.dumps({**info, **run}, indent=1), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
