"""Score C1-Person captions on the WiMANS multi-person benchmark (local, 0 CU, inference only).

  python -m scripts.eval_pt_wimans_bench --controls               # validity check, no model
  python -m scripts.eval_pt_wimans_bench --ckpt <c1_person_*.pt>  # caption every tube, then score

Controls: `oracle` (captions written from the labels) must reach 100 % accuracy and 0 % swap, `neighbour`
(each person gets the caption of another person of the clip) must be punished, and `always_stands` shows what
a constant sentence earns. Results are auxiliary: never used to select a checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from online_lvc_pt.c1_person_model import encode_coco_nearby_multihot
from online_lvc_pt.c1_person_qwen25 import CausalPersonPrefixLM
from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone
from online_lvc_pt.infra.lm_qwen25 import load_qwen25_05b_backbone
from online_lvc_pt.infra.pose_vitpose import camera_invariant_pose_features
from online_lvc_pt.wimans_bench import score_captions
from scripts.eval_pt_c1_person_v5_paper_suite import LoadedModel, generate

BENCH_DIR = Path("D:/datasets/wimans_bench")
OUT_DIR = Path(__file__).resolve().parents[1] / "output/pt_wimans_bench"
CONSTANT_CAPTION = "A person in dark clothing stands facing forward, hands empty."
ORACLE = {
    "nothing": "A person in dark clothing stands still, facing forward.",
    "walk": "A person in dark clothing walks across the room.",
    "wave": "A person in dark clothing stands and raises one hand, waving.",
    "pick_up": "A person in dark clothing bends down toward the floor.",
    "sit_down": "A person in dark clothing sits on a chair.",
    "stand_up": "A person in dark clothing rises from a chair.",
}


def load_tubes(bench: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in (bench / "wimans_bench_tubes.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]


def control_captions(tubes: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    by_clip: dict[str, list[dict[str, Any]]] = {}
    for t in tubes:
        by_clip.setdefault(t["video_id"], []).append(t)
    shifted = {
        me["tube_id"]: ORACLE[members[(i + 1) % len(members)]["action"]]
        for members in by_clip.values()
        for i, me in enumerate(members)
    }
    return {
        "oracle": {t["tube_id"]: ORACLE[t["action"]] for t in tubes},
        "neighbour": shifted,
        "always_stands": {t["tube_id"]: CONSTANT_CAPTION for t in tubes},
    }


def load_checkpoint(path: Path, device: str) -> tuple[LoadedModel, dict[str, np.ndarray]]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["backbone_tag"] == "qwen25_05b":
        lm, tok, _ = load_qwen25_05b_backbone(device=device, verify=True, unfreeze_top_blocks=4)
    else:
        lm, tok, _ = load_distilgpt2_backbone(device=device, verify=True, unfreeze_top_blocks=2)
    model = CausalPersonPrefixLM(lm, d_vis=384, n_heads=6, enc_layers=2, pose_dim=93, **(ck.get("model_kwargs") or {})).to(device)
    state = model.state_dict()
    state.update({k: v.to(device) for k, v in ck["state_dict_trainable"].items()})
    model.load_state_dict(state)
    model.eval()
    norm = {k: np.asarray(v, dtype=np.float32).reshape(1, 1, -1) for k, v in ck["norm_stats"].items()}
    return LoadedModel(path.stem, model, tok, None), norm


def caption_tubes(ckpt: Path, bench: Path, tubes: list[dict[str, Any]], device: str) -> dict[str, str]:
    lm, norm = load_checkpoint(ckpt, device)
    with np.load(bench / "wimans_bench_tubes.npz") as z:
        raw = {k: z[k].astype(np.float32) for k in ("tight_cls", "ctx_cls", "pose_raw", "traj")}
    if len(raw["traj"]) != len(tubes):
        raise ValueError(f"{len(tubes)} rows but {len(raw['traj'])} feature tubes")
    kin = camera_invariant_pose_features(torch.from_numpy(raw["pose_raw"])).numpy()
    tight = (raw["tight_cls"] - norm["tight_mean"]) / norm["tight_std"]
    ctx = (raw["ctx_cls"] - norm["ctx_mean"]) / norm["ctx_std"]
    pose = (kin - norm["pose_mean"]) / norm["pose_std"]
    coco = np.stack([encode_coco_nearby_multihot(t["coco_nearby"]) for t in tubes])
    preds, _ = generate(lm, tight, ctx, raw["traj"], coco, pose, device)
    return {t["tube_id"]: p for t, p in zip(tubes, preds, strict=True)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, default=BENCH_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--controls", action="store_true")
    mode.add_argument("--ckpt", type=Path)
    args = ap.parse_args()

    tubes = load_tubes(args.bench)
    runs = control_captions(tubes) if args.controls else {args.ckpt.stem: caption_tubes(args.ckpt, args.bench, tubes, args.device)}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, caps in runs.items():
        report = {"name": name, **score_captions(tubes, caps)}
        (args.out_dir / f"{name}_captions.json").write_text(json.dumps(caps, indent=0), encoding="utf-8")
        (args.out_dir / f"{name}_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
