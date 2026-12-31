"""Package 2 Acceptance Audit: `C1-Person v5` (`DistilGPT-2` & `Qwen2.5-0.5B`) vs `v3` & `v4`.

Evaluates side-by-side on:
  1. Deduplicated Trịnh Café Dev (`15` unique `>=4` / `20` unique all) vs visual `hand_object` GT
     (`small-object hallucinations`, `false red clothing`, `unique captions`, `grammar defects`, `privacy`).
  2. `data/cafe_public_pilot/place_F.mp4` (`13` tracks).
  3. Completely UNEXPOSED `data/media/cafe_camera_01.mp4` (`5` tracks).
  4. RTX 4060 (8 GB) latency (`ms/person`) and peak VRAM measurement for `Qwen2.5-0.5B` vs `DistilGPT-2`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import cv2
import numpy as np
import torch

from online_lvc_pt.c1_person_model import CLARITY_LABELS, encode_coco_nearby_multihot
from online_lvc_pt.c1_person_qwen25 import CausalPersonPrefixLM
from online_lvc_pt.infra.clip_encoder import CLIP_MEAN, CLIP_STD
from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone
from online_lvc_pt.infra.lm_qwen25 import load_qwen25_05b_backbone
from online_lvc_pt.infra.pose_vitpose import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    FrozenViTPoseEstimator,
    camera_invariant_pose_features,
    preprocess_pose_crop_gpu,
)
from online_lvc_pt.infra.tracker_causal import CausalByteTracker
from online_lvc_pt.live_pipeline import LivePerPersonPipeline, _preprocess_crop_gpu
from online_lvc_pt.meva_crops import (
    DEFAULT_PAD_RATIO,
    square_padded_box,
    trajectory_features,
)
from scripts.eval_pt_c1_person_v4_cafe import _is_ungrounded_small_obj
from scripts.eval_pt_l3a_cafe_audit import (
    _has_anet_drift,
    _has_privacy_leak,
    _pad_to_8,
    _read_video_frame_at_sec,
)
from scripts.eval_pt_l3b_cafe_v2_vs_v1 import _named_small_objects
from scripts.extract_pt_n4_person_tubes import CTX_PAD_RATIO, nearby_coco_objects
from scripts.train_pt_c1_person_gpt2 import grammar_defect_diagnostics

ROOT = Path(__file__).resolve().parents[1]


def load_v5_model(ckpt_path: Path, device: str) -> tuple[CausalPersonPrefixLM, Any, dict[str, np.ndarray], str]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tag = str(ck["backbone_tag"])
    if tag == "qwen25_05b":
        lm, tok, _ = load_qwen25_05b_backbone(device=device, verify=False, unfreeze_top_blocks=4)
    else:
        lm, tok, _ = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=2)
    m = CausalPersonPrefixLM(lm, d_vis=384, n_heads=6, enc_layers=2, pose_dim=93).to(device)
    sd = m.state_dict()
    for k, v in ck["state_dict_trainable"].items():
        sd[k] = v.to(device)
    m.load_state_dict(sd)
    m.eval()
    return m, tok, ck["norm_stats"], tag


@torch.no_grad()
def infer_v5(
    m: CausalPersonPrefixLM,
    tok: Any,
    st: dict[str, np.ndarray],
    t8: np.ndarray,
    c8: np.ndarray,
    p8_raw: np.ndarray,
    tr8: np.ndarray,
    coco_labels: list[str],
    device: str,
) -> tuple[str, str, float]:
    t0 = time.monotonic()
    pk = camera_invariant_pose_features(torch.from_numpy(p8_raw[None].astype(np.float32))).numpy()
    xt = torch.from_numpy(((t8[None] - st["tight_mean"]) / st["tight_std"]).astype(np.float32)).to(device)
    xc = torch.from_numpy(((c8[None] - st["ctx_mean"]) / st["ctx_std"]).astype(np.float32)).to(device)
    xp = torch.from_numpy(((pk - st["pose_mean"]) / st["pose_std"]).astype(np.float32)).to(device)
    xtr = torch.from_numpy(tr8[None].astype(np.float32)).to(device)
    xco = torch.from_numpy(encode_coco_nearby_multihot(coco_labels)[None].astype(np.float32)).to(device)
    pref, clg = m.encode_prefix(xt, xc, xtr, xco, xp)
    clar = CLARITY_LABELS[int(clg.argmax(-1).item())]
    cap = m.generate_captions(pref, tok, num_beams=2, max_new_tokens=32)[0]
    if clar == "unclear":
        cap = "A person is visible, activity unclear."
    return cap, clar, (time.monotonic() - t0) * 1000.0


def extract_video_track_tubes(
    vid_path: Path,
    detector: Any,
    clip_enc: Any,
    pose_est: Any,
    c_mean: torch.Tensor,
    c_std: torch.Tensor,
    p_mean: torch.Tensor,
    p_std: torch.Tensor,
    device: str,
    dtype: torch.dtype,
    max_sec: float = 35.0,
) -> list[dict[str, Any]]:
    cap = cv2.VideoCapture(str(vid_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    step = max(1, round(fps / 4.0))
    tracker = CausalByteTracker(high_thresh=0.45, low_thresh=0.22, max_missed=4)
    obs_by_t: dict[int, list[dict[str, Any]]] = {}
    fi, h0, w0 = 0, 0, 0
    while True:
        ok, bgr = cap.read()
        if not ok or bgr is None:
            break
        ts = fi / fps
        if ts > max_sec:
            break
        if fi % step == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h0, w0 = rgb.shape[:2]
            det = detector.detect_persons_and_objects(rgb[None])[0]
            trks = tracker.update(det["person_boxes"], det["person_scores"], ts)
            for trk in trks:
                box = [float(z) for z in trk["box_xyxy"]]
                if (box[2] - box[0]) < 16 or (box[3] - box[1]) < 24:
                    continue
                obs_by_t.setdefault(int(trk["track_id"]), []).append(
                    {"rgb": rgb, "box": box, "coco": nearby_coco_objects(box, det)}
                )
        fi += 1
    cap.release()

    tubes = []
    for tid in sorted(obs_by_t):
        obs = obs_by_t[tid]
        if len(obs) < 4:
            continue
        idxs = np.linspace(0, len(obs) - 1, min(8, len(obs))).round().astype(int).tolist()
        sel = [obs[k] for k in idxs]
        boxes = [o["box"] for o in sel]
        coco = sorted({c for o in sel for c in o["coco"]})
        t_l, c_l, p_l = [], [], []
        with torch.no_grad():
            for o in sel:
                fr_t = torch.from_numpy(np.ascontiguousarray(o["rgb"])).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                pix = torch.cat(
                    [
                        _preprocess_crop_gpu(fr_t, square_padded_box(o["box"], w0, h0, DEFAULT_PAD_RATIO), c_mean, c_std),
                        _preprocess_crop_gpu(fr_t, square_padded_box(o["box"], w0, h0, CTX_PAD_RATIO), c_mean, c_std),
                    ],
                    dim=0,
                )
                enc = clip_enc.encode(pix)["cls"].float().cpu().numpy()
                pp = pose_est.encode_crops(preprocess_pose_crop_gpu(fr_t, o["box"], p_mean, p_std).to(dtype=dtype)).float().cpu().numpy()[0]
                t_l.append(enc[0])
                c_l.append(enc[1])
                p_l.append(pp)
        tubes.append(
            {
                "track_id": tid,
                "n_obs": len(obs),
                "t8": _pad_to_8(np.stack(t_l, axis=0)),
                "c8": _pad_to_8(np.stack(c_l, axis=0)),
                "p8": _pad_to_8(np.stack(p_l, axis=0)),
                "tr8": _pad_to_8(trajectory_features(boxes, w0, h0)),
                "coco": coco,
            }
        )
    return tubes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", type=Path, required=True, help="List of v5 checkpoint paths to audit")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/pt_n4_v5/cafe_v5_audit")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = LivePerPersonPipeline(device=device)
    pose_est = FrozenViTPoseEstimator.from_pretrained(device=device, dtype=dtype, verify=False)
    c_mean = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    c_std = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    p_mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    p_std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    # Pre-extract deduplicated Trịnh Café Dev tubes (EXACT same manifest & visual GT as v3/v4 audit)
    dedup = json.loads((ROOT / "output/pt_p0_diagnostics/CAFE_DEDUP_MANIFEST.json").read_text(encoding="utf-8"))
    gt_hand = {
        a["unique_id"]: a
        for a in json.loads((ROOT / "output/pt_p0_diagnostics/CAFE_DEDUP_HAND_GROUND_TRUTH.json").read_text(encoding="utf-8"))["annotations"]
    }
    cases = {c["case_id"]: c for c in json.loads((ROOT / "data/person_probes_yolo11s/cases.json").read_text(encoding="utf-8"))}

    caps_src: dict[str, tuple[cv2.VideoCapture, float]] = {}
    fcache: dict[tuple[str, float], tuple[np.ndarray, dict[str, Any]]] = {}
    for u in dedup["unique_moments"]:
        src = u["source_id"]
        cid, pid = u["canonical_crop_id"].split(":")
        c = cases[cid]
        if src not in caps_src:
            cap = cv2.VideoCapture(str(ROOT / f"data/media/{src}.mp4"))
            caps_src[src] = (cap, float(cap.get(cv2.CAP_PROP_FPS) or 15.0))
        cap, fps = caps_src[src]
        for i, ts in enumerate(c["frame_timestamps_sec"]):
            if pid not in c["frame_xyxy_pixels"][i]:
                continue
            key = (src, float(ts))
            if key not in fcache:
                rgb = _read_video_frame_at_sec(cap, fps, float(ts))
                fcache[key] = (rgb, pipe.detector.detect_persons_and_objects(rgb[None])[0])
    for cap, _ in caps_src.values():
        cap.release()

    cafe_tubes = []
    for u in dedup["unique_moments"]:
        uid = u["unique_id"]
        g = gt_hand[uid]
        cid, pid = u["canonical_crop_id"].split(":")
        c = cases[cid]
        src = u["source_id"]
        t_l, c_l, p_l, boxes, coco_s = [], [], [], [], set()
        h0 = w0 = 0
        with torch.no_grad():
            for i, ts in enumerate(c["frame_timestamps_sec"]):
                if pid not in c["frame_xyxy_pixels"][i]:
                    continue
                box = [float(z) for z in c["frame_xyxy_pixels"][i][pid]]
                rgb, det = fcache[(src, float(ts))]
                h0, w0 = rgb.shape[:2]
                coco_s.update(nearby_coco_objects(box, det))
                fr_t = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                pix = torch.cat(
                    [
                        _preprocess_crop_gpu(fr_t, square_padded_box(box, w0, h0, DEFAULT_PAD_RATIO), c_mean, c_std),
                        _preprocess_crop_gpu(fr_t, square_padded_box(box, w0, h0, CTX_PAD_RATIO), c_mean, c_std),
                    ],
                    dim=0,
                )
                enc = pipe.clip_enc.encode(pix)["cls"].float().cpu().numpy()
                pp = pose_est.encode_crops(preprocess_pose_crop_gpu(fr_t, box, p_mean, p_std).to(dtype=dtype)).float().cpu().numpy()[0]
                t_l.append(enc[0])
                c_l.append(enc[1])
                p_l.append(pp)
                boxes.append(box)
        cafe_tubes.append(
            {
                "gt": {**g, "n_frames_max": int(u.get("n_frames_max", len(boxes)))},
                "t8": _pad_to_8(np.stack(t_l, axis=0)),
                "c8": _pad_to_8(np.stack(c_l, axis=0)),
                "p8": _pad_to_8(np.stack(p_l, axis=0)),
                "tr8": _pad_to_8(trajectory_features(boxes, w0, h0)),
                "coco": sorted(coco_s),
            }
        )

    pf_tubes = extract_video_track_tubes(
        ROOT / "data/cafe_public_pilot/place_F.mp4", pipe.detector, pipe.clip_enc, pose_est, c_mean, c_std, p_mean, p_std, device, dtype
    )
    cam1_tubes = extract_video_track_tubes(
        ROOT / "data/media/cafe_camera_01.mp4", pipe.detector, pipe.clip_enc, pose_est, c_mean, c_std, p_mean, p_std, device, dtype
    )

    all_audits: dict[str, Any] = {}
    for cp in args.ckpts:
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        m, tok, st, tag = load_v5_model(cp, device)
        key = f"{tag}_{cp.stem}"
        cafe_rows, lat_l = [], []
        for ct in cafe_tubes:
            cap, clar, ms = infer_v5(m, tok, st, ct["t8"], ct["c8"], ct["p8"], ct["tr8"], ct["coco"], device)
            lat_l.append(ms)
            g = ct["gt"]
            sm = _named_small_objects(cap)
            ungr = _is_ungrounded_small_obj(sm, g["hand_object"], g["visible_objects"])
            cafe_rows.append(
                {
                    "unique_id": g["unique_id"],
                    "ge4": bool(g["n_frames_max"] >= 4),
                    "gt_hand": g["hand_object"],
                    "cap": cap,
                    "clarity": clar,
                    "ungrounded_small": ungr,
                    "red": bool(re.search(r"\bred\b", cap.lower())),
                    "privacy": _has_privacy_leak(cap),
                    "drift": _has_anet_drift(cap),
                }
            )
        pf_rows = []
        for pt in pf_tubes:
            cap, clar, ms = infer_v5(m, tok, st, pt["t8"], pt["c8"], pt["p8"], pt["tr8"], pt["coco"], device)
            lat_l.append(ms)
            pf_rows.append(
                {
                    "track_id": pt["track_id"],
                    "cap": cap,
                    "clarity": clar,
                    "small_objs": _named_small_objects(cap),
                    "red": bool(re.search(r"\bred\b", cap.lower())),
                    "privacy": _has_privacy_leak(cap),
                }
            )
        cam1_rows = []
        for c1 in cam1_tubes:
            cap, clar, ms = infer_v5(m, tok, st, c1["t8"], c1["c8"], c1["p8"], c1["tr8"], c1["coco"], device)
            lat_l.append(ms)
            cam1_rows.append(
                {
                    "track_id": c1["track_id"],
                    "cap": cap,
                    "clarity": clar,
                    "small_objs": _named_small_objects(cap),
                    "red": bool(re.search(r"\bred\b", cap.lower())),
                    "privacy": _has_privacy_leak(cap),
                }
            )

        peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 1) if device.startswith("cuda") else 0.0
        ge4 = [r for r in cafe_rows if r["ge4"]]
        all_audits[key] = {
            "backbone_tag": tag,
            "ckpt": str(cp),
            "rtx_ms_per_person_med": round(float(np.median(lat_l)), 1),
            "rtx_peak_vram_mib": peak_vram_mib,
            "cafe_ge4_halluc": sum(1 for r in ge4 if r["ungrounded_small"]),
            "cafe_all20_halluc": sum(1 for r in cafe_rows if r["ungrounded_small"]),
            "cafe_all20_red": sum(1 for r in cafe_rows if r["red"]),
            "cafe_ge4_unique": len({r["cap"].lower() for r in ge4}),
            "cafe_defect_pct": round(float(grammar_defect_diagnostics([r["cap"] for r in cafe_rows])["any_defect_rate_pct"]), 2),
            "cafe_privacy": sum(1 for r in cafe_rows if r["privacy"]),
            "place_f_red": sum(1 for r in pf_rows if r["red"]),
            "place_f_small": sum(1 for r in pf_rows if r["small_objs"]),
            "place_f_unique": len({r["cap"].lower() for r in pf_rows}),
            "cam1_small": sum(1 for r in cam1_rows if r["small_objs"]),
            "cam1_red": sum(1 for r in cam1_rows if r["red"]),
            "cam1_unique": len({r["cap"].lower() for r in cam1_rows}),
            "cam1_privacy": sum(1 for r in cam1_rows if r["privacy"]),
            "cafe_rows": cafe_rows,
            "place_f_rows": pf_rows,
            "cam1_rows": cam1_rows,
        }
        del m
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    (args.out_dir / "CAFE_V5_AUDIT.json").write_text(json.dumps(all_audits, indent=2), encoding="utf-8")
    md = [
        "# Package 2 Live Acceptance Audit — `C1-Person v5` (`DistilGPT-2` & `Qwen2.5-0.5B`) vs `v3` & `v4`",
        "",
        "| Model | Café Dev Halluc (`/15` / `/20`) ↓ | Café Red (`/20`) ↓ | Café Uniq (`/15`) ↑ | `place_F` Red (`/13`) ↓ | `place_F` Small (`/13`) | Unexposed `cam01` Uniq / Small / Red | Med `ms/person` | Peak VRAM (MiB) | Privacy |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        "| `v3` (DistilGPT-2 baseline) | `6/15` / `8/20` | `0/20` | `14/15` | `4/13` | `9/13` | `5/5` / `1/5` / `0/5` | `25.7` | `1427` | `0` |",
        "| `v4` (MEVA-8B dominant) | `0/15` / `0/20` | `7/20` | `14/15` | `2/13` | `10/13` | `5/5` / `1/5` / `1/5` | `18.5` | `1427` | `0` |",
    ]
    for k, a in all_audits.items():
        md.append(
            f"| `{k}` | **`{a['cafe_ge4_halluc']}/15`** / **`{a['cafe_all20_halluc']}/20`** | **`{a['cafe_all20_red']}/20`** "
            f"| **`{a['cafe_ge4_unique']}/15`** | **`{a['place_f_red']}/13`** | `{a['place_f_small']}/13` "
            f"| `{a['cam1_unique']}/5` / `{a['cam1_small']}/5` / `{a['cam1_red']}/5` | `{a['rtx_ms_per_person_med']}` | `{a['rtx_peak_vram_mib']}` | `{a['cafe_privacy'] + a['cam1_privacy']}` |"
        )
    (args.out_dir / "CAFE_V5_AUDIT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[V5-AUDIT DONE] Wrote {args.out_dir / 'CAFE_V5_AUDIT.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
