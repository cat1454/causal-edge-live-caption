"""Hypothesis `v9-cctvneg`: the v8 recipe (arm template_mix) with CCTV-HAR walk/run/pick_up tubes added to train. GPU: Kaggle or Colab.

Only the extra train rows differ from v8. Decision rule: output/pt_c1_v9_cctvneg/CRITERIA.json. Locked-Test is never loaded.

  python -m scripts.train_pt_c1_person_v9_cctvneg --seed 42
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from scripts.build_pt_c1_v7_daily_data import ROOT, V5_DIR
from scripts.prepare_pt_daily_action_full import read_jsonl
from scripts.train_pt_c1_person_v5 import load_packed_cache, log, train_one_backbone
from scripts.train_pt_c1_person_v7_daily import TRAIN_KEYS, with_extra
from scripts.train_pt_c1_person_v8_direction import make_extra_loss

OUT = ROOT / "output/pt_c1_v9_cctvneg"
ARM, STEM = "template_mix", "c1_person_v9cctvneg"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()
    if not (OUT / "CRITERIA.json").is_file():
        raise FileNotFoundError("CRITERIA.json must exist before training")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = {k: v for k, v in load_packed_cache(V5_DIR).items() if not k.startswith("te_")}
    rows = read_jsonl(OUT / "extra_train.jsonl")
    with np.load(OUT / "extra_train.npz") as z:
        feats = {k: z[k] for k in TRAIN_KEYS}
    grown = with_extra(data, feats, [r["caption"] for r in rows])
    info = {"arm": ARM, "seed": args.seed, "train": len(grown["tr_caps"]), "extra": len(rows)}
    log(json.dumps(info))
    run = train_one_backbone("distilgpt2", args.seed, grown, OUT, epochs=args.epochs, device=device, ckpt_stem=STEM,
                             extra_loss=make_extra_loss(ARM, rows, feats, {}, args.seed, device))
    (OUT / f"run_s{args.seed}.json").write_text(json.dumps({**info, **run}, indent=1), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
