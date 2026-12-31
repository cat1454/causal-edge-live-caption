"""Hypothesis `v8-direction`: make the caption follow the direction of sit-down / stand-up tubes (local GPU, 0 CU).

v7-daily keeps the direction in its visual prefix (a linear probe reads it) but the text decoder ignores it. Every step
draws K extra sit/stand tubes of the train split and adds one term. Arms:
  base       v7 recipe, nothing added
  oversample caption loss on the extra tubes (control: more exposure only)
  reverse    oversample + the caption must fit the tube better than the same tube played backwards
  template   oversample + "stands, then sits" against "sits, then stands up" on the same tube
  *_mix      the same term + caption loss on K tubes of the other daily families (round 2: round 1 taught the decoder to
             end captions of phone, guitar or laptop tubes with "then sits on a couch")

  python -m scripts.train_pt_c1_person_v8_direction --dev --arm reverse --seed 42   # train without the dev groups, score dev
  python -m scripts.train_pt_c1_person_v8_direction --arm reverse --seed 42         # full train split
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

from online_lvc_pt.action_agreement import agrees
from online_lvc_pt.time_reversal import reverse_steps, reverse_trajectory
from scripts.build_pt_c1_v7_daily_data import OUT as V7_DIR
from scripts.build_pt_c1_v7_daily_data import ROOT, V5_DIR, normalise
from scripts.prepare_pt_action_hint_pilot import SOURCES
from scripts.prepare_pt_daily_action_full import read_jsonl
from scripts.train_pt_c1_person_v5 import (
    _encode_lm_batch,
    load_packed_cache,
    log,
    train_one_backbone,
)
from scripts.train_pt_c1_person_v7_daily import TRAIN_KEYS, with_extra

OUT = ROOT / "output/pt_c1_v8_direction"
ARMS = ("base", "oversample", "reverse", "template", "reverse_mix", "template_mix")
MIX = "_mix"
DIRECTIONS = ("sit_down", "stand_up")
OPPOSITE = {"sit_down": "stand_up", "stand_up": "sit_down"}
VIS = ("t", "c", "tr", "co", "p")
K = 16
W_CAPTION, W_DIRECTION, MARGIN = K / 48, 0.5, 0.45
DEV_FOLDS = 4
TEMPLATES = (
    ("A person stands near a chair, then sits down.", "A person sits on a chair, then stands up."),
    ("A person moves from standing to sitting.", "A person moves from sitting to standing."),
    ("A person in dark clothing stands, then sits on a couch.", "A person in dark clothing sits on a couch, then stands."),
    ("A person in a light top walks to a seat and sits down.", "A person in a light top rises from a seat and walks away."),
)


def dev_groups(rows: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """One of `DEV_FOLDS` folds of recording groups per source, taken over the sit/stand tubes."""
    out: set[tuple[str, str]] = set()
    for ds in sorted({r["dataset"] for r in rows}):
        sub = [r for r in rows if r["dataset"] == ds and r["family"] in DIRECTIONS]
        keys = [r["session_key"] for r in sub]
        if len(set(keys)) >= DEV_FOLDS:
            _, dev = next(GroupKFold(DEV_FOLDS).split(keys, groups=keys))
            out |= {(ds, keys[i]) for i in dev}
    return out


def reversed_features(rows: list[dict[str, Any]], norm: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Normalised features of every row played backwards, rebuilt from the raw tube banks."""
    raw: dict[str, list[np.ndarray]] = {k: [None] * len(rows) for k in ("tight_cls", "ctx_cls", "pose_raw", "traj")}
    for ds, path in SOURCES.items():
        where = {r["tube_id"]: i for i, r in enumerate(read_jsonl(path))}
        with np.load(path.with_suffix(".npz")) as z:
            bank = {k: z[k] for k in raw}
        for j, r in enumerate(rows):
            if r["dataset"] == ds:
                n_obs = r["run_steps"][1] - r["run_steps"][0] + 1
                for k, rows_k in raw.items():
                    rows_k[j] = (reverse_trajectory if k == "traj" else reverse_steps)(bank[k][where[r["tube_id"]]], n_obs)
    return normalise({k: np.stack(v) for k, v in raw.items()}, norm)


def other_tubes(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Tubes outside the two directions, with weights that give every family the same chance."""
    idx = np.array([i for i, r in enumerate(rows) if r["family"] not in DIRECTIONS], dtype=int)
    size = Counter(rows[i]["family"] for i in idx)
    weights = np.array([1.0 / size[rows[i]["family"]] for i in idx])
    return idx, weights / weights.sum() if len(idx) else weights


def make_extra_loss(arm: str, rows: list[dict[str, Any]], feats: dict[str, np.ndarray], backwards: dict[str, np.ndarray],
                    seed: int, device: str) -> Callable[[Any, Any], torch.Tensor] | None:
    """Loss on K sit/stand tubes per step; half of them sit down, half stand up."""
    if arm == "base":
        return None
    rng = np.random.default_rng(seed)
    pools = [np.array([i for i, r in enumerate(rows) if r["family"] == d]) for d in DIRECTIONS]
    term, has_mix = arm.removesuffix(MIX), arm.endswith(MIX)
    others, weights = other_tubes(rows)

    def prefix(model: Any, src: dict[str, np.ndarray], idx: np.ndarray) -> torch.Tensor:
        arrays = {**src, "co": feats["co"]}
        return model.encode_prefix(*(torch.from_numpy(arrays[k][idx].astype(np.float32)).to(device) for k in VIS))[0]

    def nll(model: Any, tok: Any, pref: torch.Tensor, caps: list[str], smooth: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
        ids, msk = (x.to(device) for x in _encode_lm_batch(caps, tok, max_len=40))
        return model.sequence_nll(pref, ids, msk, label_smoothing=smooth), msk.float().sum(1)

    def loss(model: Any, tok: Any) -> torch.Tensor:
        idx = np.concatenate([rng.choice(p, K // 2, replace=False) for p in pools])
        caps, pref = [rows[i]["caption"] for i in idx], prefix(model, feats, idx)
        pos, _ = nll(model, tok, pref, caps, smooth=0.05)
        total = W_CAPTION * pos.mean()
        if has_mix:
            mix = rng.choice(others, K, replace=False, p=weights)
            total = total + W_CAPTION * nll(model, tok, prefix(model, feats, mix), [rows[i]["caption"] for i in mix], smooth=0.05)[0].mean()
        if term == "reverse":
            neg, _ = nll(model, tok, prefix(model, backwards, idx), caps)
            total = total + W_DIRECTION * torch.relu(MARGIN - (neg - pos)).mean()
        elif term == "template":
            pair = TEMPLATES[int(rng.integers(len(TEMPLATES)))]
            logit = torch.stack([-(n * m) for n, m in (nll(model, tok, pref, [t] * len(idx)) for t in pair)], dim=1)
            target = torch.tensor([DIRECTIONS.index(rows[i]["family"]) for i in idx], device=device)
            total = total + W_DIRECTION * torch.nn.functional.cross_entropy(logit, target)
        return total

    return loss


def direction_scores(rows: list[dict[str, Any]], preds: list[str]) -> dict[str, float]:
    """Right and reversed rates (%), averaged over the two directions so that neither can be traded for the other."""
    out: dict[str, float] = {}
    for d in DIRECTIONS:
        caps = [p for r, p in zip(rows, preds, strict=True) if r["family"] == d]
        out[f"{d}_right"] = 100.0 * float(np.mean([agrees(c, d) for c in caps]))
        out[f"{d}_reversed"] = 100.0 * float(np.mean([agrees(c, OPPOSITE[d]) and not agrees(c, d) for c in caps]))
    for kind in ("right", "reversed"):
        out[kind] = float(np.mean([out[f"{d}_{kind}"] for d in DIRECTIONS]))
    out["net"] = out["right"] - out["reversed"]
    return {k: round(v, 2) for k, v in out.items()}


def false_direction(rows: list[dict[str, Any]], preds: list[str]) -> float:
    """Share (%) of other-family tubes whose caption claims a sit-down or stand-up that the reference does not mention."""
    pairs = [(r["caption"], p) for r, p in zip(rows, preds, strict=True) if r["family"] not in DIRECTIONS]
    said = [any(agrees(p, d) and not agrees(ref, d) for d in DIRECTIONS) for ref, p in pairs]
    return round(100.0 * float(np.mean(said)), 2) if said else 0.0


def score_dev(ckpt: Any, rows: list[dict[str, Any]], feats: dict[str, np.ndarray], device: str) -> dict[str, float]:
    from scripts.eval_pt_c1_person_v5_paper_suite import free, generate
    from scripts.eval_pt_wimans_bench import load_checkpoint

    lm, _ = load_checkpoint(ckpt, device)
    preds, _ = generate(lm, *(feats[k] for k in VIS), device)
    free(lm)
    rest = [agrees(p, r["action"]) for r, p in zip(rows, preds, strict=True) if r["family"] not in DIRECTIONS]
    other = {"other_right": round(100.0 * float(np.mean(rest)), 2) if rest else 0.0, "other_false": false_direction(rows, preds)}
    return {**direction_scores(rows, preds), **other}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--dev", action="store_true", help="hold out the dev groups from training and score them")
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()
    rule = OUT / (("DEV_RULE_2.json" if args.arm.endswith(MIX) else "DEV_RULE.json") if args.dev else "CRITERIA.json")
    if not rule.is_file():
        raise FileNotFoundError(f"{rule} must exist before training")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = {k: v for k, v in load_packed_cache(V5_DIR).items() if not k.startswith("te_")}
    rows = read_jsonl(V7_DIR / "extra_train.jsonl")
    with np.load(V7_DIR / "extra_train.npz") as z:
        feats = {k: z[k] for k in TRAIN_KEYS}
    held = dev_groups(rows) if args.dev else set()
    is_dev = np.array([(r["dataset"], r["session_key"]) in held for r in rows])
    train_rows = [r for r, d in zip(rows, is_dev, strict=True) if not d]
    train_feats = {k: v[~is_dev] for k, v in feats.items()}
    norm = {k: np.asarray(v, dtype=np.float32) for k, v in data["norm_stats"].items()}
    backwards = reversed_features(train_rows, norm) if args.arm.startswith("reverse") else {}
    grown = with_extra(data, train_feats, [r["caption"] for r in train_rows])
    info = {"arm": args.arm, "seed": args.seed, "dev": args.dev, "train": len(grown["tr_caps"]), "dev_tubes": int(is_dev.sum())}
    log(json.dumps(info))
    stem = f"c1_person_v8{'dev' if args.dev else ''}{args.arm}"
    run = train_one_backbone("distilgpt2", args.seed, grown, OUT, epochs=args.epochs, device=device, ckpt_stem=stem,
                             extra_loss=make_extra_loss(args.arm, train_rows, train_feats, backwards, args.seed, device))
    if args.dev:
        run["dev_scores"] = score_dev(OUT / f"{stem}_distilgpt2_s{args.seed}.pt", [r for r, d in zip(rows, is_dev, strict=True) if d],
                                      {k: v[is_dev] for k, v in feats.items()}, device)
    (OUT / f"run_{stem}_s{args.seed}.json").write_text(json.dumps({**info, **run}, indent=1), encoding="utf-8", newline="\n")
    log(json.dumps({"stem": stem, **run.get("dev_scores", {}), **{k: run["val_metrics"][k] for k in ("rouge_l", "grounding_gap_rl", "defect_pct")}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
