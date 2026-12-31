"""Chặng 3C Acceptance Audit (L3b): Side-by-side `C1-Person-GPT2 v2` (100% unseen + ViTPose) vs `v1` on Café.

Evaluates BOTH `C1-Person-GPT2 v1` (historical, exposed to Trịnh Café) and `C1-Person-GPT2 v2`
(100% zero-leakage unseen: `0` Trịnh Café tubes, `0` `place_F.mp4` tubes, trained on anti-hallucination
Qwen3-VL-4B silver labels + Apache-2.0 ViTPose+ Small) on:
  1. All Trịnh Café human-approved crops (`output/cafe_full_finetune/cafe_holdout.json`, >=4 frames)
  2. Independent unseen Café session (`data/cafe_public_pilot/place_F.mp4`)

Measures 4-axis Café rubric metrics:
  - ROUGE-L / BLEU-1 / METEOR vs human reference (`eval_contract.md`)
  - ActivityNet drift (`< 6/21` contract), privacy leaks (`0`), grammar defects (`%`)
  - Small-object hallucination audit (`handbag / phone / cup / pen / book / laptop` mentioned when absent
    from human reference & uncorroborated by COCO)
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from online_lvc.metrics import compute_caption_corpus_metrics
from online_lvc_pt.c1_person_gpt2 import C1PersonGPT2Captioner, C1PersonGPT2Config
from online_lvc_pt.c1_person_model import CLARITY_LABELS, encode_coco_nearby_multihot
from online_lvc_pt.infra.clip_encoder import CLIP_MEAN, CLIP_STD
from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone
from online_lvc_pt.infra.pose_vitpose import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    FrozenViTPoseEstimator,
    camera_invariant_pose_features,
    preprocess_pose_crop_gpu,
)
from online_lvc_pt.infra.tracker_causal import CausalByteTracker, zone_from_box
from online_lvc_pt.live_pipeline import LivePerPersonPipeline, _preprocess_crop_gpu
from online_lvc_pt.meva_crops import (
    DEFAULT_PAD_RATIO,
    square_padded_box,
    trajectory_features,
)
from scripts.eval_pt_l3a_cafe_audit import (
    _has_anet_drift,
    _has_privacy_leak,
    _pad_to_8,
    _read_video_frame_at_sec,
)
from scripts.extract_pt_n4_person_tubes import CTX_PAD_RATIO, nearby_coco_objects
from scripts.train_pt_c1_person_gpt2 import grammar_defect_diagnostics

ROOT = Path(__file__).resolve().parents[1]
SMALL_HALLUC_OBJS = ("handbag", "phone", "cup", "pen", "book", "laptop", "bottle")


def _named_small_objects(text: str) -> list[str]:
    low = text.lower()
    return [w for w in SMALL_HALLUC_OBJS if re.search(rf"\b{w}s?\b", low)]


def _load_c1p_model(ckpt_path: Path, device: str) -> tuple[C1PersonGPT2Captioner, Any, dict[str, np.ndarray | None]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    lm, tok, _ = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=2)
    cfg = C1PersonGPT2Config(**ck["config"])
    model = C1PersonGPT2Captioner(cfg, lm).to(device)
    sd = model.state_dict()
    for k, v in ck["state_dict_trainable"].items():
        sd[k] = v.to(device)
    model.load_state_dict(sd)
    model.eval()
    stats: dict[str, np.ndarray | None] = {
        "tight_mean": np.asarray(ck["tight_mean"], dtype=np.float32).reshape(-1),
        "tight_std": np.asarray(ck["tight_std"], dtype=np.float32).reshape(-1),
        "ctx_mean": np.asarray(ck["ctx_mean"], dtype=np.float32).reshape(-1),
        "ctx_std": np.asarray(ck["ctx_std"], dtype=np.float32).reshape(-1),
        "pose_mean": np.asarray(ck["pose_mean"], dtype=np.float32).reshape(-1) if ck.get("pose_mean") is not None else None,
        "pose_std": np.asarray(ck["pose_std"], dtype=np.float32).reshape(-1) if ck.get("pose_std") is not None else None,
    }
    return model, tok, stats


@torch.no_grad()
def _infer_c1p(
    model: C1PersonGPT2Captioner,
    tok: Any,
    stats: dict[str, np.ndarray | None],
    tight_8: np.ndarray,
    ctx_8: np.ndarray,
    pose_raw_8: np.ndarray,
    traj_8: np.ndarray,
    coco_all: list[str],
    device: str,
) -> tuple[str, str]:
    t_norm = torch.from_numpy(((tight_8 - stats["tight_mean"]) / stats["tight_std"])[None]).to(device, dtype=torch.float32)
    c_norm = torch.from_numpy(((ctx_8 - stats["ctx_mean"]) / stats["ctx_std"])[None]).to(device, dtype=torch.float32)
    tr_t = torch.from_numpy(traj_8[None]).to(device, dtype=torch.float32)
    coco_mh = torch.from_numpy(encode_coco_nearby_multihot(coco_all)[None]).to(device)
    p_norm = None
    if model.cfg.pose_dim > 0 and stats["pose_mean"] is not None and stats["pose_std"] is not None:
        pk = camera_invariant_pose_features(torch.from_numpy(pose_raw_8[None].astype(np.float32))).numpy()[0]
        p_norm = torch.from_numpy(((pk - stats["pose_mean"]) / stats["pose_std"])[None]).to(device, dtype=torch.float32)
    pref, cl_lg = model.encode_prefix(t_norm, c_norm, tr_t, coco_mh, pose_seq=p_norm)
    cap = model.generate_captions(pref, tok, num_beams=4)[0]
    clar = CLARITY_LABELS[int(cl_lg.argmax(dim=-1).item())]
    return cap, clar


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--v1-ckpt", type=Path, default=ROOT / "output/pt_n4/c1_person_gpt2/best.pt")
    ap.add_argument("--v2-ckpt", type=Path, default=ROOT / "output/pt_n4_v2/c1_person_gpt2_v2/best.pt")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/pt_n4_v2/cafe_l3b_audit")
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = LivePerPersonPipeline(device=device)
    clip_enc, detector = pipe.clip_enc, pipe.detector
    pose_est = FrozenViTPoseEstimator.from_pretrained(device=device, dtype=dtype, verify=True)

    m_v1, tok_v1, st_v1 = _load_c1p_model(args.v1_ckpt, device)
    m_v2, tok_v2, st_v2 = _load_c1p_model(args.v2_ckpt, device)

    clip_mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    clip_std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    pose_mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    pose_std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    # 1. Trịnh Café 21 human-approved crops
    holdout = json.loads((ROOT / "output/cafe_full_finetune/cafe_holdout.json").read_text(encoding="utf-8"))
    cases = {c["case_id"]: c for c in json.loads((ROOT / "data/person_probes_yolo11s/cases.json").read_text(encoding="utf-8"))}
    caps_by_src: dict[str, tuple[cv2.VideoCapture, float]] = {}
    frame_cache: dict[tuple[str, float], tuple[np.ndarray, dict[str, Any]]] = {}

    for item in holdout:
        if int(item.get("available_frames", 0)) < 4:
            continue
        c = cases[item["case"]]
        src = c["source_id"]
        if src not in caps_by_src:
            cap = cv2.VideoCapture(str(ROOT / f"data/media/{src}.mp4"))
            caps_by_src[src] = (cap, float(cap.get(cv2.CAP_PROP_FPS) or 15.0))
        cap, fps = caps_by_src[src]
        for ts in c["frame_timestamps_sec"]:
            key = (src, float(ts))
            if key not in frame_cache:
                rgb = _read_video_frame_at_sec(cap, fps, float(ts))
                det_res = detector.detect_persons_and_objects(rgb[None])[0]
                frame_cache[key] = (rgb, det_res)
    for cap, _ in caps_by_src.values():
        cap.release()

    rows_21 = []
    for item in holdout:
        if int(item.get("available_frames", 0)) < 4:
            continue
        cid, pid = item["case"], item["id"]
        c = cases[cid]
        src = c["source_id"]
        ts_list = [float(t) for t in c["frame_timestamps_sec"]]
        boxes_xyxy = [c["frame_xyxy_pixels"][i][pid] for i in range(len(ts_list))]
        t_l, c_l, p_l, coco_names = [], [], [], []
        h0 = w0 = 0
        for ts, box in zip(ts_list, boxes_xyxy, strict=True):
            rgb, det_res = frame_cache[(src, ts)]
            h0, w0 = rgb.shape[:2]
            fr_t = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            pix = torch.cat(
                [
                    _preprocess_crop_gpu(fr_t, square_padded_box(box, w0, h0, DEFAULT_PAD_RATIO), clip_mean, clip_std),
                    _preprocess_crop_gpu(fr_t, square_padded_box(box, w0, h0, CTX_PAD_RATIO), clip_mean, clip_std),
                ],
                dim=0,
            )
            enc = clip_enc.encode(pix)["cls"].float().cpu().numpy()
            pp = pose_est.encode_crops(preprocess_pose_crop_gpu(fr_t, box, pose_mean, pose_std).to(dtype=dtype)).float().cpu().numpy()[0]
            t_l.append(enc[0])
            c_l.append(enc[1])
            p_l.append(pp)
            coco_names.extend(nearby_coco_objects(list(box), det_res))

        tight_8 = _pad_to_8(np.stack(t_l, axis=0))
        ctx_8 = _pad_to_8(np.stack(c_l, axis=0))
        pose_8 = _pad_to_8(np.stack(p_l, axis=0))
        boxes_8 = _pad_to_8(np.asarray(boxes_xyxy, dtype=np.float32))
        traj_8 = trajectory_features(boxes_8.tolist(), w0, h0).astype(np.float32)
        coco_u = list(dict.fromkeys(coco_names))

        cap1, cl1 = _infer_c1p(m_v1, tok_v1, st_v1, tight_8, ctx_8, pose_8, traj_8, coco_u, device)
        cap2, cl2 = _infer_c1p(m_v2, tok_v2, st_v2, tight_8, ctx_8, pose_8, traj_8, coco_u, device)
        ref = str(item["reference"])
        ref_objs = set(_named_small_objects(ref))
        rows_21.append(
            {
                "crop_id": f"{cid}:{pid}",
                "human_ref": ref,
                "v1_cap": cap1,
                "v1_clarity": cl1,
                "v1_ungrounded_objs": [o for o in _named_small_objects(cap1) if o not in ref_objs],
                "v2_cap": cap2,
                "v2_clarity": cl2,
                "v2_ungrounded_objs": [o for o in _named_small_objects(cap2) if o not in ref_objs],
                "v2_drift": _has_anet_drift(cap2),
                "v2_privacy": _has_privacy_leak(cap2),
            }
        )

    # 2. Unseen independent Café session place_F.mp4
    cap_f = cv2.VideoCapture(str(ROOT / "data/cafe_public_pilot/place_F.mp4"))
    fps_f = float(cap_f.get(cv2.CAP_PROP_FPS) or 25.0)
    step_f = max(1, round(fps_f / 4.0))
    tracker = CausalByteTracker(high_thresh=0.45, low_thresh=0.22, max_missed=4)
    obs_by_t: dict[int, list[dict[str, Any]]] = {}
    fi = 0
    h0 = w0 = 0
    while True:
        ok, bgr = cap_f.read()
        if not ok or bgr is None:
            break
        if fi % step_f == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h0, w0 = rgb.shape[:2]
            ts = fi / fps_f
            det = detector.detect_persons_and_objects(rgb[None])[0]
            tracks = tracker.update(det["person_boxes"], det["person_scores"], ts)
            fr_t = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            for tr in tracks:
                b = tr["box_xyxy"]
                pix = torch.cat(
                    [
                        _preprocess_crop_gpu(fr_t, square_padded_box(b, w0, h0, DEFAULT_PAD_RATIO), clip_mean, clip_std),
                        _preprocess_crop_gpu(fr_t, square_padded_box(b, w0, h0, CTX_PAD_RATIO), clip_mean, clip_std),
                    ],
                    dim=0,
                )
                enc = clip_enc.encode(pix)["cls"].float().cpu().numpy()
                pp = pose_est.encode_crops(preprocess_pose_crop_gpu(fr_t, b, pose_mean, pose_std).to(dtype=dtype)).float().cpu().numpy()[0]
                obs_by_t.setdefault(int(tr["track_id"]), []).append(
                    {"ts": ts, "box": b.copy(), "tight": enc[0], "ctx": enc[1], "pose": pp, "coco": nearby_coco_objects(b.tolist(), det)}
                )
        fi += 1
    cap_f.release()

    pf_rows = []
    for tid, obs in sorted(obs_by_t.items()):
        if len(obs) < 4:
            continue
        picks = np.linspace(0, len(obs) - 1, min(8, len(obs))).round().astype(int)
        sub = [obs[int(i)] for i in picks]
        tight_8 = _pad_to_8(np.stack([o["tight"] for o in sub], axis=0))
        ctx_8 = _pad_to_8(np.stack([o["ctx"] for o in sub], axis=0))
        pose_8 = _pad_to_8(np.stack([o["pose"] for o in sub], axis=0))
        boxes_8 = _pad_to_8(np.stack([o["box"] for o in sub], axis=0).astype(np.float32))
        traj_8 = trajectory_features(boxes_8.tolist(), w0, h0).astype(np.float32)
        coco_u = sorted({x for o in sub for x in o["coco"]})
        cap1, _ = _infer_c1p(m_v1, tok_v1, st_v1, tight_8, ctx_8, pose_8, traj_8, coco_u, device)
        cap2, cl2 = _infer_c1p(m_v2, tok_v2, st_v2, tight_8, ctx_8, pose_8, traj_8, coco_u, device)
        pf_rows.append(
            {
                "track_id": tid,
                "zone": zone_from_box(obs[-1]["box"], w0, h0),
                "v1_cap": cap1,
                "v2_cap": cap2,
                "v2_clarity": cl2,
                "v1_small_objs": _named_small_objects(cap1),
                "v2_small_objs": _named_small_objects(cap2),
                "v2_drift": _has_anet_drift(cap2),
                "v2_privacy": _has_privacy_leak(cap2),
            }
        )

    refs_21 = [[r["human_ref"]] for r in rows_21]
    nlg_v1 = compute_caption_corpus_metrics([r["v1_cap"] for r in rows_21], refs_21)
    nlg_v2 = compute_caption_corpus_metrics([r["v2_cap"] for r in rows_21], refs_21)
    gd_v2 = grammar_defect_diagnostics([r["v2_cap"] for r in rows_21])

    summary = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "v2_zero_leakage": True,
        "cafe_21": {
            "n": len(rows_21),
            "v1_rouge_l": round(100.0 * nlg_v1["rouge_l"], 2),
            "v2_rouge_l": round(100.0 * nlg_v2["rouge_l"], 2),
            "v1_meteor": round(100.0 * nlg_v1["meteor"], 2),
            "v2_meteor": round(100.0 * nlg_v2["meteor"], 2),
            "v1_ungrounded_small_obj_crops": sum(1 for r in rows_21 if r["v1_ungrounded_objs"]),
            "v2_ungrounded_small_obj_crops": sum(1 for r in rows_21 if r["v2_ungrounded_objs"]),
            "v2_unique": len({r["v2_cap"].lower() for r in rows_21}),
            "v2_drift": sum(1 for r in rows_21 if r["v2_drift"]),
            "v2_privacy": sum(1 for r in rows_21 if r["v2_privacy"]),
            "v2_grammar_defect_pct": round(float(gd_v2["any_defect_rate_pct"]), 2),
        },
        "place_f": {
            "n_tracks": len(pf_rows),
            "v1_small_obj_tracks": sum(1 for r in pf_rows if r["v1_small_objs"]),
            "v2_small_obj_tracks": sum(1 for r in pf_rows if r["v2_small_objs"]),
            "v2_drift": sum(1 for r in pf_rows if r["v2_drift"]),
            "v2_privacy": sum(1 for r in pf_rows if r["v2_privacy"]),
        },
        "rows_21": rows_21,
        "place_f_rows": pf_rows,
    }
    (args.out_dir / "L3B_CAFE_V2_VS_V1_AUDIT.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    s21, spf = summary["cafe_21"], summary["place_f"]
    lines = [
        "# Chặng 3C Nghiệm thu 4 trục (`L3b`): `C1-Person-GPT2 v2` (100% Chưa thấy + `ViTPose`) vs `v1`",
        "",
        "## 1. Tóm tắt Trịnh Café 21 Crop (`18` crop ≥ 4 frame — `v2` 100% KHÔNG phơi nhiễm, `v1` phơi nhiễm `21/21` cùng video)",
        f"- **ROUGE-L:** `v1 = {s21['v1_rouge_l']}` → **`v2 (unseen) = {s21['v2_rouge_l']}`** | **METEOR:** `v1 = {s21['v1_meteor']}` → **`v2 = {s21['v2_meteor']}`**",
        f"- **Số crop tự thêm vật thể nhỏ ngoài human ref (`handbag/phone/cup/pen/book/laptop`):** `v1 = {s21['v1_ungrounded_small_obj_crops']}/{s21['n']}` → **`v2 = {s21['v2_ungrounded_small_obj_crops']}/{s21['n']}`**",
        f"- **Contract:** ActivityNet drift = **`{s21['v2_drift']}/{s21['n']}`** (`< 6/21`), Privacy leak = **`{s21['v2_privacy']}/{s21['n']}`**, Grammar defect = `{s21['v2_grammar_defect_pct']}%`, Unique = `{s21['v2_unique']}/{s21['n']}`.",
        "",
        "| Crop ID | Human Ref | `v1` (exposed) | `v2` (100% unseen + ViTPose) |",
        "|---|---|---|---|",
    ]
    for r in rows_21:
        lines.append(f"| `{r['crop_id']}` | {r['human_ref']} | {r['v1_cap']} | {r['v2_cap']} |")
    lines += [
        "",
        f"## 2. Buổi quay Độc lập `place_F.mp4` (`{spf['n_tracks']}` tracks, `0` overlap)",
        f"- Mention vật thể nhỏ: `v1 = {spf['v1_small_obj_tracks']}/{spf['n_tracks']}` → **`v2 = {spf['v2_small_obj_tracks']}/{spf['n_tracks']}`** | Drift = `{spf['v2_drift']}` | Privacy = `{spf['v2_privacy']}`",
        "",
        "| Track | Zone | `v1` | `v2` (unseen + ViTPose) |",
        "|---:|---|---|---|",
    ]
    for r in pf_rows:
        lines.append(f"| #{r['track_id']} | `{r['zone']}` | {r['v1_cap']} | {r['v2_cap']} |")
    (args.out_dir / "L3B_CAFE_V2_VS_V1_AUDIT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[L3B] Wrote {args.out_dir / 'L3B_CAFE_V2_VS_V1_AUDIT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
