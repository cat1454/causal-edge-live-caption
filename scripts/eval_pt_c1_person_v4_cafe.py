"""Phase 1 Acceptance Audit: Side-by-side `C1-Person-GPT2 v4` vs `v3` on:
  1. Deduplicated Trịnh Café Dev (`15` unique `>=4` / `20` unique person-moments), scored strictly against
     visual ground-truth `output/pt_p0_diagnostics/CAFE_DEDUP_HAND_GROUND_TRUTH.json`.
  2. `data/cafe_public_pilot/place_F.mp4` (`13` tracks — tracking `"red hoodie"`, small-object hallucinations, diversity).
  3. Completely UNEXPOSED `data/media/cafe_camera_01.mp4` (`0` entries in `cafe_holdout.json`, `0` prior audits!).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from online_lvc_pt.infra.clip_encoder import CLIP_MEAN, CLIP_STD
from online_lvc_pt.infra.pose_vitpose import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    FrozenViTPoseEstimator,
    preprocess_pose_crop_gpu,
)
from online_lvc_pt.infra.tracker_causal import CausalByteTracker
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
from scripts.eval_pt_l3b_cafe_v2_vs_v1 import (
    _infer_c1p,
    _load_c1p_model,
    _named_small_objects,
)
from scripts.extract_pt_n4_person_tubes import CTX_PAD_RATIO, nearby_coco_objects
from scripts.train_pt_c1_person_gpt2 import grammar_defect_diagnostics

ROOT = Path(__file__).resolve().parents[1]
V3_CKPT = ROOT / "output/pt_n4_v3/c1_person_gpt2_v3/best.pt"
V4_CKPT = ROOT / "output/pt_n4_v4/c1_person_gpt2_v4/best.pt"
OUT_DIR = ROOT / "output/pt_n4_v4/cafe_v4_vs_v3_audit"


def _is_ungrounded_small_obj(named_objs: list[str], gt_hand_obj: str, visible_objs: list[str]) -> list[str]:
    vis_set = set()
    for vo in visible_objs:
        for tok in ("handbag", "phone", "cup", "pen", "book", "laptop", "bottle"):
            if tok in vo.lower():
                vis_set.add(tok)
    if gt_hand_obj == "no":
        return list(named_objs)
    return [o for o in named_objs if o not in vis_set]


def _audit_video_tracks(
    vid_path: Path,
    detector: Any,
    clip_enc: Any,
    pose_est: Any,
    m3: Any,
    tok3: Any,
    st3: Any,
    m4: Any,
    tok4: Any,
    st4: Any,
    clip_mean: torch.Tensor,
    clip_std: torch.Tensor,
    pose_mean: torch.Tensor,
    pose_std: torch.Tensor,
    device: str,
    dtype: torch.dtype,
    max_sec: float = 35.0,
) -> list[dict[str, Any]]:
    cap = cv2.VideoCapture(str(vid_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    step = max(1, round(fps / 4.0))
    tracker = CausalByteTracker(high_thresh=0.45, low_thresh=0.22, max_missed=4)
    obs_by_t: dict[int, list[dict[str, Any]]] = {}
    fi = 0
    h0 = w0 = 0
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
                    {"box": b.copy(), "tight": enc[0], "ctx": enc[1], "pose": pp, "coco": nearby_coco_objects(b.tolist(), det)}
                )
        fi += 1
    cap.release()

    rows = []
    for tid in sorted(obs_by_t):
        obs = obs_by_t[tid]
        if len(obs) < 4:
            continue
        idx = np.linspace(0, len(obs) - 1, min(8, len(obs))).astype(int)
        sub = [obs[i] for i in idx]
        t8 = _pad_to_8(np.stack([o["tight"] for o in sub], axis=0))
        c8 = _pad_to_8(np.stack([o["ctx"] for o in sub], axis=0))
        p8 = _pad_to_8(np.stack([o["pose"] for o in sub], axis=0))
        b8 = _pad_to_8(np.stack([o["box"] for o in sub], axis=0))
        tr8 = trajectory_features(b8.tolist(), w0, h0).astype(np.float32)
        coco_u = list(dict.fromkeys([lbl for o in sub for lbl in o["coco"]]))
        cap3, _cl3 = _infer_c1p(m3, tok3, st3, t8, c8, p8, tr8, coco_u, device)
        cap4, cl4 = _infer_c1p(m4, tok4, st4, t8, c8, p8, tr8, coco_u, device)
        rows.append(
            {
                "track_id": tid,
                "n_obs": len(obs),
                "v3_cap": cap3,
                "v3_small_objs": _named_small_objects(cap3),
                "v3_red": "red" in cap3.lower().split(),
                "v4_cap": cap4,
                "v4_clarity": cl4,
                "v4_small_objs": _named_small_objects(cap4),
                "v4_red": "red" in cap4.lower().split(),
                "v4_privacy": _has_privacy_leak(cap4),
                "v4_drift": _has_anet_drift(cap4),
            }
        )
    return rows


def main() -> int:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = LivePerPersonPipeline(device=device)
    clip_enc, detector = pipe.clip_enc, pipe.detector
    pose_est = FrozenViTPoseEstimator.from_pretrained(device=device, dtype=dtype, verify=True)
    m3, tok3, st3 = _load_c1p_model(V3_CKPT, device)
    m4, tok4, st4 = _load_c1p_model(V4_CKPT, device)

    c_mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    c_std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    p_mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    p_std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    # 1. Deduplicated Trịnh Café Dev (visual hand_object ground truth)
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
                fcache[key] = (rgb, detector.detect_persons_and_objects(rgb[None])[0])
    for cap, _ in caps_src.values():
        cap.release()

    cafe_rows = []
    for u in dedup["unique_moments"]:
        uid = u["unique_id"]
        cid, pid = u["canonical_crop_id"].split(":")
        c = cases[cid]
        src = u["source_id"]
        t_l, c_l, p_l, b_l, coco_l = [], [], [], [], []
        h0 = w0 = 0
        for i, ts in enumerate(c["frame_timestamps_sec"]):
            if pid not in c["frame_xyxy_pixels"][i]:
                continue
            box = c["frame_xyxy_pixels"][i][pid]
            rgb, det = fcache[(src, float(ts))]
            h0, w0 = rgb.shape[:2]
            fr_t = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            pix = torch.cat(
                [
                    _preprocess_crop_gpu(fr_t, square_padded_box(box, w0, h0, DEFAULT_PAD_RATIO), c_mean, c_std),
                    _preprocess_crop_gpu(fr_t, square_padded_box(box, w0, h0, CTX_PAD_RATIO), c_mean, c_std),
                ],
                dim=0,
            )
            enc = clip_enc.encode(pix)["cls"].float().cpu().numpy()
            pp = pose_est.encode_crops(preprocess_pose_crop_gpu(fr_t, box, p_mean, p_std).to(dtype=dtype)).float().cpu().numpy()[0]
            t_l.append(enc[0])
            c_l.append(enc[1])
            p_l.append(pp)
            b_l.append(box)
            coco_l.extend(nearby_coco_objects(list(box), det))

        t8 = _pad_to_8(np.stack(t_l, axis=0))
        c8 = _pad_to_8(np.stack(c_l, axis=0))
        p8 = _pad_to_8(np.stack(p_l, axis=0))
        b8 = _pad_to_8(np.asarray(b_l, dtype=np.float32))
        tr8 = trajectory_features(b8.tolist(), w0, h0).astype(np.float32)
        coco_u = list(dict.fromkeys(coco_l))
        cap3, _cl3 = _infer_c1p(m3, tok3, st3, t8, c8, p8, tr8, coco_u, device)
        cap4, cl4 = _infer_c1p(m4, tok4, st4, t8, c8, p8, tr8, coco_u, device)
        gt = gt_hand[uid]
        u3 = _is_ungrounded_small_obj(_named_small_objects(cap3), gt["hand_object"], gt["visible_objects"])
        u4 = _is_ungrounded_small_obj(_named_small_objects(cap4), gt["hand_object"], gt["visible_objects"])
        cafe_rows.append(
            {
                "unique_id": uid,
                "ge4": bool(u["has_ge4_member"]),
                "human_ref": u["human_refs"][0],
                "gt_hand_object": gt["hand_object"],
                "v3_cap": cap3,
                "v3_ungrounded_objs": u3,
                "v4_cap": cap4,
                "v4_clarity": cl4,
                "v4_ungrounded_objs": u4,
                "v4_privacy": _has_privacy_leak(cap4),
                "v4_drift": _has_anet_drift(cap4),
            }
        )

    # 2. place_F.mp4 & 3. Unexposed cafe_camera_01.mp4
    pf_rows = _audit_video_tracks(ROOT / "data/cafe_public_pilot/place_F.mp4", detector, clip_enc, pose_est, m3, tok3, st3, m4, tok4, st4, c_mean, c_std, p_mean, p_std, device, dtype, max_sec=60.0)
    cam1_rows = _audit_video_tracks(ROOT / "data/media/cafe_camera_01.mp4", detector, clip_enc, pose_est, m3, tok3, st3, m4, tok4, st4, c_mean, c_std, p_mean, p_std, device, dtype, max_sec=25.0)

    ge4 = [r for r in cafe_rows if r["ge4"]]
    v3_h_ge4 = sum(1 for r in ge4 if r["v3_ungrounded_objs"])
    v4_h_ge4 = sum(1 for r in ge4 if r["v4_ungrounded_objs"])
    v3_h_all = sum(1 for r in cafe_rows if r["v3_ungrounded_objs"])
    v4_h_all = sum(1 for r in cafe_rows if r["v4_ungrounded_objs"])
    v4_uniq_ge4 = len({r["v4_cap"].lower() for r in ge4})
    v3_uniq_ge4 = len({r["v3_cap"].lower() for r in ge4})
    v4_gram = grammar_defect_diagnostics([r["v4_cap"] for r in cafe_rows])
    v3_gram = grammar_defect_diagnostics([r["v3_cap"] for r in cafe_rows])

    summary = {
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "cafe_dev_dedup_ge4": {
            "n_unique": len(ge4),
            "v3_hallucinations": v3_h_ge4,
            "v4_hallucinations": v4_h_ge4,
            "v3_unique_captions": v3_uniq_ge4,
            "v4_unique_captions": v4_uniq_ge4,
        },
        "cafe_dev_dedup_all20": {
            "n_unique": len(cafe_rows),
            "v3_hallucinations": v3_h_all,
            "v4_hallucinations": v4_h_all,
            "v3_grammar_defect_pct": v3_gram["any_defect_rate_pct"],
            "v4_grammar_defect_pct": v4_gram["any_defect_rate_pct"],
            "v4_privacy_leaks": sum(1 for r in cafe_rows if r["v4_privacy"]),
        },
        "place_f": {
            "n_tracks": len(pf_rows),
            "v3_red_mentions": sum(1 for r in pf_rows if r["v3_red"]),
            "v4_red_mentions": sum(1 for r in pf_rows if r["v4_red"]),
            "v3_small_obj_tracks": sum(1 for r in pf_rows if r["v3_small_objs"]),
            "v4_small_obj_tracks": sum(1 for r in pf_rows if r["v4_small_objs"]),
            "v4_unique_captions": len({r["v4_cap"].lower() for r in pf_rows}),
        },
        "unexposed_cafe_camera_01": {
            "n_tracks": len(cam1_rows),
            "v3_small_obj_tracks": sum(1 for r in cam1_rows if r["v3_small_objs"]),
            "v4_small_obj_tracks": sum(1 for r in cam1_rows if r["v4_small_objs"]),
            "v4_unique_captions": len({r["v4_cap"].lower() for r in cam1_rows}),
            "v4_privacy_leaks": sum(1 for r in cam1_rows if r["v4_privacy"]),
        },
        "cafe_rows": cafe_rows,
        "place_f_rows": pf_rows,
        "cam1_rows": cam1_rows,
    }
    (OUT_DIR / "CAFE_V4_VS_V3_AUDIT.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Phase 1 Acceptance Audit — `C1-Person-GPT2 v4` vs `v3` (Deduplicated Café Dev + `place_F` + Unexposed `cafe_camera_01`)",
        "",
        "## 1. Headline Metrics",
        "",
        "| Benchmark | Metric | `C1-Person v3` | `C1-Person v4` (Rebalanced + MEVA 8B) |",
        "|---|---|---:|---:|",
        f"| **Deduplicated Trịnh Café Dev (`15` unique `>=4`)** | Ungrounded small-object hallucination ↓ | `{v3_h_ge4} / 15` | **`{v4_h_ge4} / 15`** |",
        f"| **Deduplicated Trịnh Café Dev (`15` unique `>=4`)** | Unique captions ↑ | `{v3_uniq_ge4} / 15` | **`{v4_uniq_ge4} / 15`** |",
        f"| **Deduplicated Trịnh Café Dev (`20` unique all)** | Ungrounded small-object hallucination ↓ | `{v3_h_all} / 20` | **`{v4_h_all} / 20`** |",
        f"| **Deduplicated Trịnh Café Dev (`20` unique all)** | Grammar defect rate ↓ | `{v3_gram['any_defect_rate_pct']:.1f}%` | **`{v4_gram['any_defect_rate_pct']:.1f}%`** |",
        f"| **`place_F.mp4` (`{len(pf_rows)}` tracks)** | False `red` clothing mentions ↓ | `{summary['place_f']['v3_red_mentions']} / {len(pf_rows)}` | **`{summary['place_f']['v4_red_mentions']} / {len(pf_rows)}`** |",
        f"| **`place_F.mp4` (`{len(pf_rows)}` tracks)** | Tracks naming small objects | `{summary['place_f']['v3_small_obj_tracks']} / {len(pf_rows)}` | **`{summary['place_f']['v4_small_obj_tracks']} / {len(pf_rows)}`** |",
        f"| **UNEXPOSED `cafe_camera_01.mp4` (`{len(cam1_rows)}` tracks)** | Tracks naming small objects ↓ | `{summary['unexposed_cafe_camera_01']['v3_small_obj_tracks']} / {len(cam1_rows)}` | **`{summary['unexposed_cafe_camera_01']['v4_small_obj_tracks']} / {len(cam1_rows)}`** |",
        f"| **UNEXPOSED `cafe_camera_01.mp4` (`{len(cam1_rows)}` tracks)** | Unique captions / Privacy leaks | — | **`{summary['unexposed_cafe_camera_01']['v4_unique_captions']} / {len(cam1_rows)}`** / **`{summary['unexposed_cafe_camera_01']['v4_privacy_leaks']}`** |",
        "",
        "## 2. Deduplicated Trịnh Café Dev (`15` unique `>=4` + `5` `<4`)",
        "",
        "| ID | GT `hand_object` | `v3` Caption | `v4` Caption | `v4` Halluc? |",
        "|---|---|---|---|---|",
    ]
    for r in cafe_rows:
        md.append(f"| `{r['unique_id']}` | `{r['gt_hand_object']}` | {r['v3_cap']} | {r['v4_cap']} | `{r['v4_ungrounded_objs'] or 'NO'}` |")
    md.extend(["", "## 3. `place_F.mp4` Tracks", "", "| Track | `v3` Caption | `v4` Caption |", "|---:|---|---|"])
    for r in pf_rows:
        md.append(f"| `T#{r['track_id']}` | {r['v3_cap']} | {r['v4_cap']} |")
    md.extend(["", "## 4. UNEXPOSED `cafe_camera_01.mp4` Tracks (Zero Prior Exposure)", "", "| Track | `v3` Caption | `v4` Caption |", "|---:|---|---|"])
    for r in cam1_rows[:20]:
        md.append(f"| `T#{r['track_id']}` | {r['v3_cap']} | {r['v4_cap']} |")
    (OUT_DIR / "CAFE_V4_VS_V3_AUDIT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[CAFE-V4-AUDIT DONE] v3={v3_h_ge4}/15 -> v4={v4_h_ge4}/15 | place_F red: {summary['place_f']['v3_red_mentions']}->{summary['place_f']['v4_red_mentions']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
