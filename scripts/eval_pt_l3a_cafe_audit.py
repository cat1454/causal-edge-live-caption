"""L3a Local RTX 4060 Audit: Direction A (`R1-R4` Structured + `C1-Person-GPT2 v1`) on Trịnh Café 21 Crops & Unseen `place_F.mp4`.

Produces an auditable baseline report across:
  1. All 21 human-approved Trịnh Café person crops (`output/cafe_full_finetune/cafe_holdout.json` +
     `data/person_probes_yolo11s/cases.json`), explicitly disclosing L0 overlap (`5/21` direct time overlap
     with N4 train, `21/21` same source video as N4 train).
  2. Independent unseen Café recording session (`data/cafe_public_pilot/place_F.mp4`, `0` tubes in N4 train).
  3. Explicit disclosure of 2x90s Cam 03/04 overlap (`136` train tubes) and 4-axis rubric readiness
     (`eval_contract.md`: >=9/21 action correct, <6/21 ActivityNet drift, wrong-person/hallucination, abstention).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from online_lvc.metrics import compute_caption_corpus_metrics
from online_lvc_pt.c1_person_gpt2 import C1PersonGPT2Captioner, C1PersonGPT2Config
from online_lvc_pt.c1_person_model import CLARITY_LABELS, encode_coco_nearby_multihot
from online_lvc_pt.infra.clip_encoder import CLIP_MEAN, CLIP_STD, FrozenClipImageEncoder
from online_lvc_pt.infra.detector_dfine import FrozenDFinePersonDetector
from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone
from online_lvc_pt.infra.tracker_causal import CausalByteTracker, zone_from_box
from online_lvc_pt.live_pipeline import (
    LivePerPersonPipeline,
    _preprocess_crop_gpu,
    _TrackHistory,
)
from online_lvc_pt.meva_crops import (
    DEFAULT_PAD_RATIO,
    square_padded_box,
    trajectory_features,
)
from online_lvc_pt.r3_attributes import extract_upper_clothing_color_from_crop
from scripts.extract_pt_n4_person_tubes import CTX_PAD_RATIO, nearby_coco_objects
from scripts.train_pt_c1_person_gpt2 import grammar_defect_diagnostics

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output/pt_stage3"

ANET_DRIFT_KEYWORDS = (
    "camera",
    "cigarette",
    "smokes",
    "guitar",
    "violin",
    "piano",
    "bicycle",
    "swimming",
    "skiing",
    "soccer",
    "basketball",
    "horse",
    "ladder",
    "outdoors",
    "stage",
    "gym",
    "pool",
)


def _has_anet_drift(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in ANET_DRIFT_KEYWORDS)


def _has_privacy_leak(text: str) -> bool:
    toks = [w.strip(".,!?;:\"'()") for w in text.lower().split()]
    demo = {"man", "woman", "boy", "girl", "male", "female", "elderly", "asian", "hispanic", "caucasian", "teenager", "child", "kid"}
    return any(t in demo for t in toks)


def _read_video_frame_at_sec(cap: cv2.VideoCapture, fps: float, sec: float) -> np.ndarray:
    idx = max(0, round(sec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
    ok, bgr = cap.read()
    if not ok or bgr is None:
        raise RuntimeError(f"Failed to read frame at {sec}s (idx={idx})")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _pad_to_8(arr: np.ndarray) -> np.ndarray:
    t = arr.shape[0]
    if t >= 8:
        return arr[-8:]
    pad = np.repeat(arr[:1], 8 - t, axis=0)
    return np.concatenate([pad, arr], axis=0)


def _predict_r1_single(pipe: LivePerPersonPipeline, tight_seq: np.ndarray, boxes_seq: np.ndarray, w0: int, h0: int) -> tuple[str, float]:
    hist = _TrackHistory(track_id=1)
    hist.clip_cls = [tight_seq[i].astype(np.float32) for i in range(len(tight_seq))]
    hist.boxes = [boxes_seq[i].tolist() for i in range(len(boxes_seq))]
    r1_p, _r2_p, _r3_p = pipe._infer_r1_r2_r3_batch([hist], w0, h0)
    probs = r1_p[0]
    best_i = int(np.argmax(probs))
    best_p = float(probs[best_i])
    act = pipe.action_names[best_i] if best_p >= pipe.r1_unknown_thresh else "unknown"
    return act, best_p


@torch.no_grad()
def evaluate_21_crops(
    clip_enc: FrozenClipImageEncoder,
    detector: FrozenDFinePersonDetector,
    pipe: LivePerPersonPipeline,
    c1p: C1PersonGPT2Captioner,
    c1p_tok: Any,
    norm_stats: dict[str, np.ndarray],
    device: str,
) -> list[dict[str, Any]]:
    holdout = json.loads((ROOT / "output/cafe_full_finetune/cafe_holdout.json").read_text(encoding="utf-8"))
    cases = {
        c["case_id"]: c
        for c in json.loads((ROOT / "data/person_probes_yolo11s/cases.json").read_text(encoding="utf-8"))
    }
    l0 = json.loads((ROOT / "output/pt_n4/L0_CAFE_21CROP_OVERLAP_AUDIT.json").read_text(encoding="utf-8"))
    l0_by_id = {r["crop_id"]: r for r in l0["rows"]}

    mean_t = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    frame_cache: dict[tuple[str, float], tuple[np.ndarray, dict[str, Any]]] = {}
    caps_by_src: dict[str, tuple[cv2.VideoCapture, float]] = {}
    for src in sorted({c["source_id"] for c in cases.values()}):
        vp = ROOT / "data/media" / f"{src}.mp4"
        cap = cv2.VideoCapture(str(vp))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        caps_by_src[src] = (cap, fps)

    for c in cases.values():
        src = c["source_id"]
        cap, fps = caps_by_src[src]
        for ts in c["frame_timestamps_sec"]:
            key = (src, float(ts))
            if key not in frame_cache:
                rgb = _read_video_frame_at_sec(cap, fps, float(ts))
                det_res = detector.detect_persons_and_objects(rgb[None])[0]
                frame_cache[key] = (rgb, det_res)

    for cap, _ in caps_by_src.values():
        cap.release()

    rows_out: list[dict[str, Any]] = []
    for item in holdout:
        if int(item.get("available_frames", 0)) < 4:
            continue
        cid = item["case"]
        pid = item["id"]
        crop_id = f"{cid}:{pid}"
        c = cases[cid]
        src = c["source_id"]
        ts_list = [float(t) for t in c["frame_timestamps_sec"]]
        boxes_xyxy = [c["frame_xyxy_pixels"][i][pid] for i in range(len(ts_list))]

        tight_list, ctx_list = [], []
        coco_names: list[str] = []
        h0, w0 = 0, 0
        for ts, box in zip(ts_list, boxes_xyxy, strict=True):
            rgb, det_res = frame_cache[(src, ts)]
            h0, w0 = rgb.shape[:2]
            fr_t = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            tb = square_padded_box(box, w0, h0, pad_ratio=DEFAULT_PAD_RATIO)
            cb = square_padded_box(box, w0, h0, pad_ratio=CTX_PAD_RATIO)
            pix = torch.cat([_preprocess_crop_gpu(fr_t, tb, mean_t, std_t), _preprocess_crop_gpu(fr_t, cb, mean_t, std_t)], dim=0)
            enc = clip_enc.encode(pix)["cls"].float().cpu().numpy()
            tight_list.append(enc[0])
            ctx_list.append(enc[1])
            coco_names.extend(nearby_coco_objects(list(box), det_res))

        tight_8 = _pad_to_8(np.stack(tight_list, axis=0))
        ctx_8 = _pad_to_8(np.stack(ctx_list, axis=0))
        boxes_8 = _pad_to_8(np.asarray(boxes_xyxy, dtype=np.float32))
        traj_8 = trajectory_features(boxes_8.tolist(), w0, h0).astype(np.float32)

        r1_act, r1_prob = _predict_r1_single(pipe, tight_8, boxes_8, w0, h0)

        t_norm = torch.from_numpy(((tight_8 - norm_stats["tight_mean"]) / norm_stats["tight_std"])[None]).to(device, dtype=torch.float32)
        c_norm = torch.from_numpy(((ctx_8 - norm_stats["ctx_mean"]) / norm_stats["ctx_std"])[None]).to(device, dtype=torch.float32)
        tr_t = torch.from_numpy(traj_8[None]).to(device, dtype=torch.float32)
        coco_mh = torch.from_numpy(encode_coco_nearby_multihot(list(dict.fromkeys(coco_names)))[None]).to(device)
        pref, clarity_logits = c1p.encode_prefix(t_norm, c_norm, tr_t, coco_mh)
        c1p_cap = c1p.generate_captions(pref, c1p_tok, num_beams=4)[0]
        c1p_clarity = CLARITY_LABELS[int(clarity_logits.argmax(dim=-1).item())]

        l0_r = l0_by_id.get(crop_id, {})
        rows_out.append(
            {
                "crop_id": crop_id,
                "source_video": f"{src}.mp4",
                "span_sec": [round(min(ts_list), 3), round(max(ts_list), 3)],
                "n4_train_time_overlap_tubes": int(l0_r.get("n_n4_train_tubes_time_overlap", 0)),
                "human_ref": str(item["reference"]),
                "r1_action": r1_act,
                "r1_prob": round(r1_prob, 3),
                "r1_unclear": r1_act == "unknown",
                "c1p_gpt2_v1_caption": c1p_cap,
                "c1p_gpt2_v1_clarity": c1p_clarity,
                "c1p_anet_drift": _has_anet_drift(c1p_cap),
                "c1p_privacy_leak": _has_privacy_leak(c1p_cap),
                "coco_nearby": sorted(set(coco_names)),
            }
        )
    return rows_out


@torch.no_grad()
def evaluate_unseen_place_f(
    clip_enc: FrozenClipImageEncoder,
    detector: FrozenDFinePersonDetector,
    pipe: LivePerPersonPipeline,
    c1p: C1PersonGPT2Captioner,
    c1p_tok: Any,
    norm_stats: dict[str, np.ndarray],
    device: str,
) -> list[dict[str, Any]]:
    vp = ROOT / "data/cafe_public_pilot/place_F.mp4"
    cap = cv2.VideoCapture(str(vp))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    stride = max(1, round(fps / 4.0))
    tracker = CausalByteTracker()
    mean_t = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    track_obs: dict[int, list[dict[str, Any]]] = {}
    f_idx = 0
    h0, w0 = 0, 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if f_idx % stride == 0:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h0, w0 = rgb.shape[:2]
            ts = f_idx / fps
            det = detector.detect_persons_and_objects(rgb[None])[0]
            tracks = tracker.update(det["person_boxes"], det["person_scores"], timestamp_sec=ts)
            fr_t = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            for tr in tracks:
                tid = int(tr["track_id"])
                box = np.asarray(tr["box_xyxy"], dtype=np.float32)
                tb = square_padded_box(box, w0, h0, pad_ratio=DEFAULT_PAD_RATIO)
                cb = square_padded_box(box, w0, h0, pad_ratio=CTX_PAD_RATIO)
                pix = torch.cat([_preprocess_crop_gpu(fr_t, tb, mean_t, std_t), _preprocess_crop_gpu(fr_t, cb, mean_t, std_t)], dim=0)
                enc = clip_enc.encode(pix)["cls"].float().cpu().numpy()
                bx1, by1, bx2, by2 = [max(0, int(round(v))) for v in box]
                bx2, by2 = min(w0, bx2), min(h0, by2)
                crop_u8 = rgb[by1:by2, bx1:bx2] if (bx2 > bx1 and by2 > by1) else np.zeros((0, 0, 3), dtype=np.uint8)
                col_lbl, _ = extract_upper_clothing_color_from_crop(crop_u8)
                track_obs.setdefault(tid, []).append(
                    {
                        "ts": ts,
                        "box": box.copy(),
                        "tight": enc[0],
                        "ctx": enc[1],
                        "coco": nearby_coco_objects(box.tolist(), det),
                        "color": col_lbl,
                    }
                )
        f_idx += 1
    cap.release()

    out_tracks: list[dict[str, Any]] = []
    for tid, obs in sorted(track_obs.items()):
        if len(obs) < 4:
            continue
        picks = np.linspace(0, len(obs) - 1, min(8, len(obs))).round().astype(int)
        sub = [obs[int(i)] for i in picks]
        tight_8 = _pad_to_8(np.stack([o["tight"] for o in sub], axis=0))
        ctx_8 = _pad_to_8(np.stack([o["ctx"] for o in sub], axis=0))
        boxes_8 = _pad_to_8(np.stack([o["box"] for o in sub], axis=0).astype(np.float32))
        traj_8 = trajectory_features(boxes_8.tolist(), w0, h0).astype(np.float32)
        r1_act, r1_prob = _predict_r1_single(pipe, tight_8, boxes_8, w0, h0)
        coco_all = sorted({x for o in sub for x in o["coco"]})

        t_norm = torch.from_numpy(((tight_8 - norm_stats["tight_mean"]) / norm_stats["tight_std"])[None]).to(device, dtype=torch.float32)
        c_norm = torch.from_numpy(((ctx_8 - norm_stats["ctx_mean"]) / norm_stats["ctx_std"])[None]).to(device, dtype=torch.float32)
        tr_t = torch.from_numpy(traj_8[None]).to(device, dtype=torch.float32)
        coco_mh = torch.from_numpy(encode_coco_nearby_multihot(coco_all)[None]).to(device)
        pref, cl_lg = c1p.encode_prefix(t_norm, c_norm, tr_t, coco_mh)
        c1p_cap = c1p.generate_captions(pref, c1p_tok, num_beams=4)[0]
        out_tracks.append(
            {
                "track_id": tid,
                "n_obs": len(obs),
                "span_sec": [round(obs[0]["ts"], 2), round(obs[-1]["ts"], 2)],
                "zone": zone_from_box(obs[-1]["box"], w0, h0),
                "heuristic_color": obs[-1]["color"],
                "r1_action": r1_act,
                "r1_prob": round(r1_prob, 3),
                "c1p_gpt2_v1_caption": c1p_cap,
                "c1p_clarity": CLARITY_LABELS[int(cl_lg.argmax(dim=-1).item())],
                "c1p_anet_drift": _has_anet_drift(c1p_cap),
                "c1p_privacy_leak": _has_privacy_leak(c1p_cap),
                "coco_nearby": coco_all,
            }
        )
    return out_tracks


def main() -> int:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pipe = LivePerPersonPipeline(device=device)
    clip_enc = pipe.clip_enc
    detector = pipe.detector

    ck = torch.load(ROOT / "output/pt_n4/c1_person_gpt2/best.pt", map_location="cpu", weights_only=False)
    lm, tok, _ = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=2)
    c1p = C1PersonGPT2Captioner(C1PersonGPT2Config(**ck["config"]), lm).to(device)
    cur = c1p.state_dict()
    for k, v in ck["state_dict_trainable"].items():
        cur[k] = v.to(device)
    c1p.load_state_dict(cur)
    c1p.eval()
    norm_stats = {
        "tight_mean": np.asarray(ck["tight_mean"], dtype=np.float32).reshape(-1),
        "tight_std": np.asarray(ck["tight_std"], dtype=np.float32).reshape(-1),
        "ctx_mean": np.asarray(ck["ctx_mean"], dtype=np.float32).reshape(-1),
        "ctx_std": np.asarray(ck["ctx_std"], dtype=np.float32).reshape(-1),
    }

    rows_21 = evaluate_21_crops(clip_enc, detector, pipe, c1p, tok, norm_stats, device)
    place_f = evaluate_unseen_place_f(clip_enc, detector, pipe, c1p, tok, norm_stats, device)

    c1p_caps = [r["c1p_gpt2_v1_caption"] for r in rows_21]
    refs_21 = [[r["human_ref"]] for r in rows_21]
    nlg_21 = compute_caption_corpus_metrics(c1p_caps, refs_21)
    gdiag_21 = grammar_defect_diagnostics(c1p_caps)

    summary = {
        "audit": "L3a_direction_a_cafe_baseline_audit",
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "exposure_disclosures": {
            "cafe_90s_cam03_cam04": "136 N4 train tubes overlap [0, 90s] (16 Cam03/cafe_camera_01, 120 Cam04/cafe_camera_03).",
            "cafe_21_crops": "5/21 crops directly overlap N4 train in time; 21/21 come from same source videos as N4 train (see L0).",
            "place_F_unseen": "0 tubes in N4 train (100% independent unseen Cafe recording session).",
        },
        "cafe_21_summary": {
            "n_crops": len(rows_21),
            "r1_unclear_count": sum(1 for r in rows_21 if r["r1_unclear"]),
            "r1_predicted_count": sum(1 for r in rows_21 if not r["r1_unclear"]),
            "c1p_rouge_l": round(100.0 * nlg_21["rouge_l"], 2),
            "c1p_bleu1": round(100.0 * nlg_21["bleu1"], 2),
            "c1p_meteor": round(100.0 * nlg_21["meteor"], 2),
            "c1p_unique_captions": len({c.lower() for c in c1p_caps}),
            "c1p_anet_drift_count": sum(1 for r in rows_21 if r["c1p_anet_drift"]),
            "c1p_privacy_leak_count": sum(1 for r in rows_21 if r["c1p_privacy_leak"]),
            "c1p_grammar_defect_pct": round(float(gdiag_21["any_defect_rate_pct"]), 2),
        },
        "place_f_summary": {
            "n_tracks_ge4_obs": len(place_f),
            "r1_unclear_count": sum(1 for r in place_f if r["r1_action"] == "unknown"),
            "c1p_anet_drift_count": sum(1 for r in place_f if r["c1p_anet_drift"]),
            "c1p_privacy_leak_count": sum(1 for r in place_f if r["c1p_privacy_leak"]),
        },
        "rows_21": rows_21,
        "place_f_tracks": place_f,
    }
    (OUT_DIR / "L3A_CAFE_4AXIS_AUDIT.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    s21 = summary["cafe_21_summary"]
    spf = summary["place_f_summary"]
    lines = [
        "# L3a Baseline Audit — Direction A (`R1–R4` + `C1-Person-GPT2 v1`) trên Trịnh Café 21 Crop & Buổi quay Độc lập `place_F.mp4`",
        "",
        "## Công bố phơi nhiễm bắt buộc (từ kiểm toán L0 & Cam 03/04)",
        "- **2 đoạn Café 90s (`Cam 03 / Cam 04`):** `136` tube train N4 cũ giao `[0, 90s]` → giữ để so lỗi hồi quy giữa các phiên bản, KHÔNG dùng như tập test hoàn toàn mới cho `C1-Person-GPT2 v1`.",
        "- **21 crop Trịnh Café:** `5/21` crop giao trực tiếp thời gian với train N4, và `21/21` thuộc cùng video nguồn với train N4 (`cafe_camera_02/03.mp4`).",
        "- **Buổi quay độc lập chưa thấy (`place_F.mp4`):** **`0` tube trong train N4** (`100%` cảnh quay mới).",
        "",
        "## 1. Tóm tắt 21 Crop Trịnh Café (Hướng A hiện tại — trước Chặng 2/3)",
        f"- **`R1–R4` (chỉ train MEVA):** `unknown / unclear = {s21['r1_unclear_count']}/21`, dự đoán hành động cụ thể = `{s21['r1_predicted_count']}/21`.",
        f"- **`C1-Person-GPT2 v1`:** ROUGE-L = `{s21['c1p_rouge_l']}`, unique = `{s21['c1p_unique_captions']}/21`, ActivityNet drift = **`{s21['c1p_anet_drift_count']}/21`** (mốc `< 6/21`), vi phạm riêng tư = **`{s21['c1p_privacy_leak_count']}/21`**, lỗi ngữ pháp = `{s21['c1p_grammar_defect_pct']}%`.",
        "",
        "| Crop ID | L0 Overlap | Human Ref (`eval_contract`) | `R1` MEVA (`prob`) | `C1-Person-GPT2 v1` | Drift? |",
        "|---|---:|---|---|---|---|",
    ]
    for r in rows_21:
        ov = f"{r['n4_train_time_overlap_tubes']}t" if r["n4_train_time_overlap_tubes"] > 0 else "0t (same vid)"
        lines.append(
            f"| `{r['crop_id']}` | {ov} | {r['human_ref']} | `{r['r1_action']}` ({r['r1_prob']:.2f}) | {r['c1p_gpt2_v1_caption']} | {'YES' if r['c1p_anet_drift'] else 'no'} |"
        )
    lines.extend(
        [
            "",
            f"## 2. Buổi quay Độc lập 100% Chưa thấy: `data/cafe_public_pilot/place_F.mp4` (`{spf['n_tracks_ge4_obs']}` tracks, `0` train overlap)",
            f"- `R1` unclear: `{spf['r1_unclear_count']}/{spf['n_tracks_ge4_obs']}` | `C1-Person-GPT2 v1` drift: `{spf['c1p_anet_drift_count']}/{spf['n_tracks_ge4_obs']}` | privacy leak: `{spf['c1p_privacy_leak_count']}/{spf['n_tracks_ge4_obs']}`",
            "",
            "| Track | Span | Zone | Heuristic Color | `R1` MEVA (`prob`) | `C1-Person-GPT2 v1` |",
            "|---:|---|---|---|---|---|",
        ]
    )
    for t in place_f:
        lines.append(
            f"| #{t['track_id']} ({t['n_obs']}f) | `{t['span_sec'][0]}–{t['span_sec'][1]}s` | `{t['zone']}` | `{t['heuristic_color']}` | `{t['r1_action']}` ({t['r1_prob']:.2f}) | {t['c1p_gpt2_v1_caption']} |"
        )
    md = "\n".join(lines) + "\n"
    (OUT_DIR / "L3A_CAFE_4AXIS_AUDIT.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
