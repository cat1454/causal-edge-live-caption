"""Pack the whole-frame features of H2 next to the v5 / v7 rows (CPU, no training).

  python -m scripts.build_pt_c1_h2_scene_data --swaps   # local, before the rule is frozen: which scene replaces which in the controls
  python -m scripts.build_pt_c1_h2_scene_data           # in the training kernel, after the features are extracted

Reads known.npz (AVA, MEVA) and the new features, checks every re-encoded person crop against the stored tube feature, then
writes scene.npz: tr / va / ex / ho normalised with train statistics, wi raw, plus the swap lists used as controls.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from typing import Any

import numpy as np

from online_lvc_pt.scene_sources import STEPS, read_jsonl
from scripts.build_pt_c1_h2_scene_inputs import OUT, V7, WIMANS

KAGGLE = OUT / "kaggle_out/out"
PARTS = ("tr", "va", "ex", "ho", "wi")
MIN_COSINE, MAX_BAD_SHARE, MIN_PROBE_COSINE = 0.90, 0.02, 0.98
SWAP_SEED = 20261216


def swap_index(groups: list[str], pools: list[str], seed: int = SWAP_SEED) -> np.ndarray:
    """For every row, a random row of the same pool that comes from another recording group."""
    rng, members = np.random.default_rng(seed), defaultdict(list)
    for i, p in enumerate(pools):
        members[p].append(i)
    out = np.empty(len(groups), dtype=np.int64)
    for i, (g, p) in enumerate(zip(groups, pools, strict=True)):
        others = [j for j in members[p] if groups[j] != g]
        if not others:
            raise ValueError(f"no other recording in pool {p}")
        out[i] = rng.choice(others)
    return out


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float32), b.astype(np.float32)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def gather(index: list[dict[str, Any]]) -> tuple[np.ndarray, dict[str, Any]]:
    """Scene feature of every tube, and how well the new extraction agrees with what was stored."""
    scene, have = np.zeros((len(index), STEPS, 1024), dtype=np.float16), np.zeros(len(index), dtype=bool)
    with np.load(OUT / "known.npz") as z:
        scene[z["n"]], have[z["n"]] = z["scene"], True
    crop, probes = {}, []
    for shard in sorted(KAGGLE.glob("scene_*.npz")):
        with np.load(shard) as z:
            for n, s, c in zip(z["n"], z["scene"], z["cosine"], strict=True):
                crop[int(n)] = float(c.min())
                if have[n]:
                    probes.append(float(cosine(scene[n], s).min()))
                else:
                    scene[n], have[n] = s, True
    if not have.all():
        raise RuntimeError(f"{int((~have).sum())} tubes have no scene feature")
    by_source = defaultdict(list)
    for n, c in crop.items():
        by_source[index[n]["source"]].append(c)
    check = {s: {"tubes": len(v), "median": round(float(np.median(v)), 4), "below_min": int(np.sum(np.array(v) < MIN_COSINE))} for s, v in by_source.items()}
    return scene, {"crop_cosine_by_source": check, "meva_probe": {"tubes": len(probes), "min_cosine": round(min(probes), 4)},
                   "bad_tubes": [index[n]["tube_id"] for n, c in crop.items() if c < MIN_COSINE]}


def write_swaps() -> None:
    ho, wi = read_jsonl(V7 / "holdout.jsonl"), read_jsonl(WIMANS / "wimans_bench_tubes.jsonl")
    groups = [f"{r['dataset']}/{r['session_key']}" for r in ho]
    np.savez(OUT / "swaps.npz", ho_swap=swap_index(groups, ["all"] * len(ho)), ho_swap_same_source=swap_index(groups, [r["dataset"] for r in ho]),
             wi_swap=swap_index([r["video_id"] for r in wi], ["all"] * len(wi)))


def build() -> None:
    index = read_jsonl(OUT / "index.jsonl")
    scene, check = gather(index)
    (OUT / "SCENE_CHECK.json").write_text(json.dumps(check, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({**check, "bad_tubes": len(check["bad_tubes"])}, indent=1))
    if len(check["bad_tubes"]) / len(index) > MAX_BAD_SHARE or check["meva_probe"]["min_cosine"] < MIN_PROBE_COSINE:
        raise RuntimeError("the decoded frames do not match the tubes well enough")
    part = np.array([x["part"] for x in index])
    raw = {p: scene[part == p] for p in PARTS}
    if any([x["i"] for x in index if x["part"] == p] != list(range(len(raw[p]))) for p in PARTS):
        raise RuntimeError("tube index is out of order")
    train = raw["tr"].astype(np.float32)
    mean, std = train.mean(axis=(0, 1), keepdims=True), train.std(axis=(0, 1), keepdims=True)
    arrays = {p: ((raw[p].astype(np.float32) - mean) / std).astype(np.float16) for p in ("tr", "va", "ex", "ho")}
    with np.load(OUT / "swaps.npz") as z:
        swaps = {k: z[k] for k in z.files}
    np.savez(OUT / "scene.npz", **arrays, wi=raw["wi"], mean=mean, std=std, **swaps)
    print({p: len(v) for p, v in raw.items()})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--swaps", action="store_true")
    write_swaps() if ap.parse_args().swaps else build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
