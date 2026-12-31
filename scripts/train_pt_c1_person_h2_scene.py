"""Hypothesis `h2-scene`: the v8 recipe (same rows, loss, seeds) with the whole frame of every step as an extra gated input. GPU: Kaggle.

Decision rule: output/pt_c1_h2_scene/CRITERIA.json. Locked-Test is never loaded.

  python -m scripts.train_pt_c1_person_h2_scene --seed 42 --out /kaggle/working/out
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.build_pt_c1_v7_daily_data import OUT as V7_DIR
from scripts.build_pt_c1_v7_daily_data import ROOT, V5_DIR
from scripts.prepare_pt_daily_action_full import read_jsonl
from scripts.train_pt_c1_person_v5 import (
    amp_dtype,
    load_packed_cache,
    log,
    train_one_backbone,
)
from scripts.train_pt_c1_person_v7_daily import TRAIN_KEYS, with_extra
from scripts.train_pt_c1_person_v8_direction import make_extra_loss

OUT = ROOT / "output/pt_c1_h2_scene"
ARM, STEM = "template_mix", "c1_person_h2scene"
SCENE = {"use_scene": True}
KEYS = ("t", "c", "tr", "co", "p")


def joined(ctx: np.ndarray, scene: np.ndarray) -> np.ndarray:
    """The whole-frame feature travels behind the crop feature, so no caller of the model has to change."""
    if ctx.shape != scene.shape:
        raise ValueError(f"{ctx.shape} crops but {scene.shape} scenes")
    return np.concatenate([ctx, scene.astype(ctx.dtype)], axis=-1)


def scene_causality(model: Any, device: str) -> float:
    """Largest change of the first 4 steps when only later whole frames change (or vanish)."""
    g = torch.Generator().manual_seed(0)
    x = [torch.randn(2, 8, 1024, generator=g), torch.randn(2, 8, 2048, generator=g), torch.rand(2, 8, 8, generator=g), torch.zeros(2, 15), torch.randn(2, 8, 93, generator=g)]
    x = [v.to(device) for v in x]
    worst = 0.0
    with torch.no_grad():
        base = model.encode_prefix(*x)[0][:, :4]
        for fill in (5.0, 0.0):
            c = x[1].clone()
            c[:, 4:, 1024:] = fill
            worst = max(worst, float((model.encode_prefix(x[0], c, *x[2:])[0][:, :4] - base).abs().max()))
    return worst


def wimans_inputs(bench: Path, norm: dict[str, np.ndarray]) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    from online_lvc_pt.c1_person_model import encode_coco_nearby_multihot
    from scripts.build_pt_c1_v7_daily_data import normalise

    tubes = read_jsonl(bench / "wimans_bench_tubes.jsonl")
    with np.load(bench / "wimans_bench_tubes.npz") as z:
        feats = normalise({k: z[k] for k in ("tight_cls", "ctx_cls", "pose_raw", "traj")}, norm)
    return tubes, {**feats, "co": np.stack([encode_coco_nearby_multihot(t["coco_nearby"]) for t in tubes])}


def caption_all(ckpt: Path, bench: Path, device: str) -> dict[str, Any]:
    """Captions with the own scene, and on the holdout and WiMANS also with another recording's scene or none."""
    from scripts.eval_pt_c1_person_v5_paper_suite import generate
    from scripts.eval_pt_wimans_bench import load_checkpoint

    lm, norm = load_checkpoint(ckpt, device)
    with np.load(OUT / "scene.npz") as z:
        s = {k: z[k] for k in z.files if k not in ("tr", "ex")}
    with np.load(V5_DIR / "n4_v5_packed_cache.npz") as z:
        va = {k: z[f"va_{k}"] for k in KEYS}
    with np.load(V7_DIR / "holdout.npz") as z:
        ho = {k: z[k] for k in KEYS}
    tubes, wi = wimans_inputs(bench, norm)
    wi_scene = (s["wi"].astype(np.float32) - s["mean"]) / s["std"]

    def run(feats: dict[str, np.ndarray], scene: np.ndarray) -> tuple[list[str], float]:
        return generate(lm, feats["t"], joined(feats["c"], scene), feats["tr"], feats["co"], feats["p"], device)

    out: dict[str, Any] = {"scene_causality": scene_causality(lm.model, device), "scene_gate": float(torch.tanh(lm.model.scene_gate).item())}
    out["fixed_val"], out["ms_per_person"] = run(va, s["va"])
    ho_scenes = {"holdout": s["ho"], "holdout_swap": s["ho"][s["ho_swap"]], "holdout_swap_same_source": s["ho"][s["ho_swap_same_source"]], "holdout_none": np.zeros_like(s["ho"])}
    out |= {name: run(ho, scene)[0] for name, scene in ho_scenes.items()}
    for name, scene in (("wimans", wi_scene), ("wimans_swap", wi_scene[s["wi_swap"]])):
        out[name] = {t["tube_id"]: c for t, c in zip(tubes, run(wi, scene)[0], strict=True)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--out", type=Path, default=OUT / "runs")
    ap.add_argument("--bench", type=Path, default=Path("wimans_bench"))
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only the first N v5 train rows")
    args = ap.parse_args()
    if not (OUT / "CRITERIA.json").is_file():
        raise FileNotFoundError("CRITERIA.json must exist before training")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = {k: v for k, v in load_packed_cache(V5_DIR).items() if not k.startswith("te_")}
    rows = read_jsonl(V7_DIR / "extra_train.jsonl")
    with np.load(V7_DIR / "extra_train.npz") as z:
        feats = {k: z[k] for k in TRAIN_KEYS}
    with np.load(OUT / "scene.npz") as z:
        feats["c"] = joined(feats["c"], z["ex"])
        data |= {"tr_c": joined(data["tr_c"], z["tr"]), "va_c": joined(data["va_c"], z["va"])}
        data["norm_stats"] = {**data["norm_stats"], "scene_mean": z["mean"], "scene_std": z["std"]}
    if args.limit:
        data = {k: v[: args.limit] if k.startswith(("tr_", "va_")) else v for k, v in data.items()}
    grown = with_extra(data, feats, [r["caption"] for r in rows])
    info = {"arm": ARM, "seed": args.seed, "train": len(grown["tr_caps"]), "extra": len(rows), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "train_dtype": str(amp_dtype(device))}
    log(json.dumps(info))
    args.out.mkdir(parents=True, exist_ok=True)
    work = OUT / "runs"
    run = train_one_backbone("distilgpt2", args.seed, grown, work, epochs=args.epochs, device=device, ckpt_stem=STEM, model_kwargs=SCENE,
                             extra_loss=make_extra_loss(ARM, rows, feats, {}, args.seed, device))
    ckpt = work / f"{STEM}_distilgpt2_s{args.seed}.pt"
    captions = caption_all(ckpt, args.bench, device)
    (args.out / f"captions_h2_s{args.seed}.json").write_text(json.dumps({**info, "run": run, **captions}), encoding="utf-8")
    if ckpt.parent.resolve() != args.out.resolve():
        shutil.copy2(ckpt, args.out / ckpt.name)
    log(json.dumps({k: captions[k] for k in ("scene_gate", "scene_causality")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
