"""PBL6 (DUT - IT) Real-Time Online Video Captioning Demo & Live Comparator.

Supports 3 execution modes on local GPU (RTX 4060) or CPU:
  1. `--mode web` (default): Modern offline-ready FastAPI + MJPEG dashboard with
     built-in Unseen CCTV & Charades Val gallery, MP4 upload streaming, live Webcam,
     Motion-ROI bounding-box + PiP overlay, Silence Gate HUD, and instant multi-model
     side-by-side comparison.
  2. `--mode export-mp4`: Renders annotated real-time streaming demo videos (single video
     or curated showcase reel of Unseen CCTV + Charades clips) for slide backup.
  3. `--mode opencv`: Native OpenCV live window for webcam (`--source 0`) or video file.

Usage examples:
  python -m scripts.demo_realtime_pbl6 --mode web --port 8080
  python -m scripts.demo_realtime_pbl6 --mode export-mp4 --showcase-reel --out output/pbl6_final_comparison/demo_showcase.mp4
  python -m scripts.demo_realtime_pbl6 --mode opencv --source 0 --model swin3d_t_pretrained
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from online_lvc import (
    LABELS,
    LVCConfig,
    PBL6_MODEL_NAMES,
    PRETRAINED_BENCH_MODEL_NAMES,
    SEMANTIC_MODEL_NAMES,
    build_pbl6_scratch_model,
    build_pretrained_bench_model,
    build_semantic_caption_model,
    extract_motion_roi_clip,
)
from online_lvc.multiperson import MultiPersonPipeline
from online_lvc.sentence_models import (
    SENTENCE_MODEL_NAMES,
    Swin3DGPT2Captioner,
    build_sentence_caption_model,
)
from scratch_caption.common import read_json
from scratch_caption.data import Vocabulary

ALL_FULL_SENTENCE_KEYS = (*SENTENCE_MODEL_NAMES, *SEMANTIC_MODEL_NAMES)

try:
    from fastapi import FastAPI, File, Query, UploadFile
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
except ImportError:
    FastAPI = File = Query = UploadFile = HTMLResponse = JSONResponse = StreamingResponse = None  # type: ignore[assignment]

VI_LABELS: dict[str, str] = {
    "walking": "Đang đi bộ",
    "drinking": "Đang uống nước",
    "sitting": "Đang ngồi",
    "eating": "Đang ăn",
    "opening": "Đang mở cửa / đồ vật",
    "closing": "Đang đóng cửa / đồ vật",
    "silence": "Nền tĩnh (Không có hành động)",
}


@dataclass
class ModelSpec:
    key: str
    title: str
    group: str
    ckpt_path: Path
    color_hex: str


def discover_checkpoints(project_root: Path = PROJECT) -> list[ModelSpec]:
    """Auto-discover available trained PBL6 checkpoints ordered from strongest to baseline."""
    candidates = [
        ModelSpec(
            key="clip_motion_gpt2_captioner",
            title="CLIP-ViT-B/16 + Multi-ROI + DistilGPT-2 (019)",
            group="Semantic-Motion LVC (019)",
            ckpt_path=project_root / "output/pbl6_semantic_lvc_019/clip_motion_gpt2_captioner/best.pt",
            color_hex="#0d9488",
        ),
        ModelSpec(
            key="clip_motion_attn_lstm",
            title="CLIP-ViT-B/16 + Multi-ROI + Attn-LSTM (019)",
            group="Semantic-Motion LVC (019)",
            ckpt_path=project_root / "output/pbl6_semantic_lvc_019/clip_motion_attn_lstm/best.pt",
            color_hex="#2563eb",
        ),
        ModelSpec(
            key="swin3d_t_gpt2_captioner",
            title="Swin3D-T + Motion-ROI + DistilGPT-2 (Full Sentence)",
            group="Full-Sentence Online LVC",
            ckpt_path=project_root / "output/pbl6_full_sentence_018/swin3d_t_gpt2_captioner/best.pt",
            color_hex="#0ea5e9",
        ),
        ModelSpec(
            key="swin3d_t_sentence_lstm",
            title="Swin3D-T + Motion-ROI + Attn-LSTM (Full Sentence)",
            group="Full-Sentence Online LVC",
            ckpt_path=project_root / "output/pbl6_full_sentence_018/swin3d_t_sentence_lstm/best.pt",
            color_hex="#0284c7",
        ),
        ModelSpec(
            key="swin3d_t_motion_roi",
            title="Swin3D-T + Motion-ROI (CCTV-Balanced)",
            group="Proposed Dual-View Video",
            ckpt_path=project_root / "output/pbl6_swin3d_cctv_017/swin3d_t_motion_roi/best.pt",
            color_hex="#16a085",
        ),
        ModelSpec(
            key="swin3d_t_pretrained",
            title="Swin3D-T Pretrained (Kinetics-400)",
            group="Pretrained Video",
            ckpt_path=project_root / "output/pbl6_pretrained_016/swin3d_t_pretrained/best.pt",
            color_hex="#e67e22",
        ),
        ModelSpec(
            key="online_lvc_pretrained_bb",
            title="OnlineLVC-Pretrained-BB (ImageNet)",
            group="Pretrained Vision BB",
            ckpt_path=project_root / "output/pbl6_pretrained_016/online_lvc_pretrained_bb/best.pt",
            color_hex="#9b59b6",
        ),
        ModelSpec(
            key="temporal_attn_scratch",
            title="TemporalAttn-Scratch (4x4+TSM+ROI)",
            group="100% From-Scratch",
            ckpt_path=project_root / "output/pbl6_kaggle_015/temporal_attn_scratch/best.pt",
            color_hex="#2980b9",
        ),
        ModelSpec(
            key="s2vt_scratch",
            title="S2VT-Scratch (2-Layer LSTM)",
            group="100% From-Scratch",
            ckpt_path=project_root / "output/pbl6_kaggle_015/s2vt_scratch/best.pt",
            color_hex="#7f8c8d",
        ),
        ModelSpec(
            key="online_lvc_scratch",
            title="OnlineLVC-Scratch (4x4+TSM+ROI)",
            group="100% From-Scratch",
            ckpt_path=project_root / "output/pbl6_kaggle_015/online_lvc_scratch/best.pt",
            color_hex="#27ae60",
        ),
    ]
    return [c for c in candidates if c.ckpt_path.exists()]


def load_vocabulary(project_root: Path = PROJECT) -> Vocabulary:
    for rel in (
        "output/pbl6_pretrained_016/cctv_val_bundle/vocabulary.json",
        "output/online_lvc_011/data/vocabulary.json",
        "output/pbl6_large_data/data/vocabulary.json",
    ):
        p = project_root / rel
        if p.exists():
            return Vocabulary(read_json(p)["words"])
    raise FileNotFoundError("Could not locate vocabulary.json in output directories.")


def letterbox_rgb_frame(frame_bgr: np.ndarray, size: int = 224) -> np.ndarray:
    """Convert BGR frame to aspect-preserved letterboxed RGB uint8 `(size, size, 3)`."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    scale = min(size / float(w), size / float(h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def load_demo_gallery(project_root: Path = PROJECT) -> list[dict[str, Any]]:
    """Load Trinh Ca Phe real CCTV clips (if extracted), Unseen CCTV Sentences (120), 6-class (60), and Charades Val (48)."""
    samples: list[dict[str, Any]] = []
    smap_path = project_root / "online_lvc/base_sentence_map.json"
    smap = read_json(smap_path)["cases"] if smap_path.exists() else {}

    cafe_dir = project_root / "output/demo_trinhcaphe/gallery_bundle"
    cafe_manifest = cafe_dir / "manifest.json"
    if cafe_manifest.exists():
        for rec in read_json(cafe_manifest).get("records", []):
            npz_path = cafe_dir / rec["npz_rel"]
            if npz_path.exists():
                samples.append(
                    {
                        "id": rec["id"],
                        "domain": rec["domain"],
                        "label": rec["label"],
                        "label_vi": rec.get("label_vi", rec["label"]),
                        "is_silence": bool(rec.get("is_silence", False)),
                        "npz_path": str(npz_path),
                    }
                )

    sent_dir = project_root / "output/pbl6_full_sentence_018/sent_val_bundle"
    sent_manifest = sent_dir / "cctv_sent_val_manifest.json"
    if sent_manifest.exists():
        for rec in read_json(sent_manifest).get("records", []):
            npz_path = sent_dir / rec["cache"]
            if npz_path.exists():
                sents = rec.get("sentences") or []
                is_sil = not sents
                ref_s = "silence" if is_sil else sents[0]
                samples.append(
                    {
                        "id": rec["case_id"],
                        "domain": "Unseen CCTV Sentences",
                        "label": ref_s,
                        "label_vi": "Nền tĩnh" if is_sil else ref_s,
                        "is_silence": is_sil,
                        "npz_path": str(npz_path),
                    }
                )

    cctv_dir = project_root / "output/pbl6_pretrained_016/cctv_val_bundle"
    cctv_manifest = cctv_dir / "cctv_val_manifest.json"
    if cctv_manifest.exists():
        for rec in read_json(cctv_manifest).get("records", []):
            npz_path = cctv_dir / rec["cache"]
            if npz_path.exists():
                samples.append(
                    {
                        "id": rec["case_id"],
                        "domain": "Unseen CCTV (UCA)",
                        "label": rec["label"],
                        "label_vi": VI_LABELS.get(rec["label"], rec["label"]),
                        "is_silence": rec["label"] == "silence",
                        "npz_path": str(npz_path),
                    }
                )

    val_dir = project_root / "output/online_lvc_011/data"
    val_manifest = val_dir / "manifest.json"
    if val_manifest.exists():
        for rec in read_json(val_manifest).get("records", []):
            if rec.get("split") != "validation":
                continue
            npz_path = val_dir / rec["cache"]
            if npz_path.exists():
                ref_list = smap.get(rec["case_id"], [])
                samples.append(
                    {
                        "id": rec["case_id"],
                        "domain": "Charades Val",
                        "label": rec["label"],
                        "label_vi": ref_list[0] if ref_list else VI_LABELS.get(rec["label"], rec["label"]),
                        "is_silence": rec["label"] == "silence",
                        "npz_path": str(npz_path),
                    }
                )
    return samples


class RealtimeInferenceEngine:
    """Thread-safe GPU inference manager supporting hot model switching & side-by-side eval."""

    def __init__(self, project_root: Path = PROJECT, device: str | None = None, use_fp16: bool = True):
        self.project_root = project_root
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = bool(use_fp16 and self.device == "cuda")
        self.cfg = LVCConfig(dropout=0.2, foreground_threshold=0.35)
        self.vocab = load_vocabulary(project_root)
        self.label_ids = [self.vocab.lookup[lbl] for lbl in LABELS]
        self.specs = {s.key: s for s in discover_checkpoints(project_root)}
        self.models: dict[str, torch.nn.Module] = {}
        self.sent_tokenizers: dict[str, Any] = {}
        self.params_m: dict[str, float] = {}
        self._lock = threading.Lock()
        self.gallery = load_demo_gallery(project_root)
        self.gallery_map = {g["id"]: g for g in self.gallery}
        self._mp_pipeline: MultiPersonPipeline | None = None

    @property
    def mp_pipeline(self) -> MultiPersonPipeline:
        if self._mp_pipeline is None:
            self._mp_pipeline = MultiPersonPipeline(
                device=self.device, score_thresh=0.42, max_clusters=3, backend="frcnn_mbv3_320"
            )
        return self._mp_pipeline

    def available_models(self) -> list[dict[str, Any]]:
        out = []
        for k, spec in self.specs.items():
            out.append(
                {
                    "key": k,
                    "title": spec.title,
                    "group": spec.group,
                    "color": spec.color_hex,
                    "loaded": k in self.models,
                    "params_m": self.params_m.get(k),
                }
            )
        return out

    def get_model(self, key: str) -> torch.nn.Module:
        if key not in self.specs:
            raise KeyError(f"Checkpoint not available for model '{key}'. Available: {list(self.specs)}")
        with self._lock:
            if key in self.models:
                return self.models[key]
            spec = self.specs[key]
            if key == "online_lvc_pretrained_bb":
                # Must construct BatchNorm2d ResNet-18 architecture (not GroupNorm+TSM scratch)
                try:
                    model = build_pretrained_bench_model(
                        key, len(self.vocab.words), self.cfg, seed=17, pretrained=True
                    )
                except Exception:
                    from torchvision.models import resnet18 as _tv_resnet18

                    model = build_pretrained_bench_model(
                        key, len(self.vocab.words), self.cfg, seed=17, pretrained=False
                    )
                    bb = _tv_resnet18(weights=None)
                    bb.fc = torch.nn.Identity()
                    model.encoder.rgb_backbone = bb
                    model.encoder.use_tsm = False
            elif key in SEMANTIC_MODEL_NAMES:
                payload = torch.load(spec.ckpt_path, map_location="cpu", weights_only=False)
                dim_k = int(payload.get("dim", 384)) if isinstance(payload, dict) else 384
                cfg_k = LVCConfig(dropout=0.2, dim=dim_k, foreground_threshold=0.35)
                if key == "clip_motion_gpt2_captioner":
                    from transformers import AutoTokenizer

                    self.sent_tokenizers[key] = AutoTokenizer.from_pretrained("distilgpt2")
                    model = build_semantic_caption_model(
                        key, cfg=cfg_k, pretrained=True, seed=17
                    )
                else:
                    sv_path = self.project_root / "output/pbl6_semantic_lvc_019/sent_val_bundle/sentence_vocabulary.json"
                    if not sv_path.exists():
                        sv_path = self.project_root / "output/pbl6_full_sentence_018/sent_val_bundle/sentence_vocabulary.json"
                    sv = Vocabulary(read_json(sv_path)["words"]) if sv_path.exists() else self.vocab
                    v_size = int(payload.get("vocab_size", len(sv.words))) if isinstance(payload, dict) else len(sv.words)
                    self.sent_tokenizers[key] = sv
                    model = build_semantic_caption_model(
                        key, cfg=cfg_k, vocab_size=v_size, pretrained=True, seed=17
                    )
            elif key in SENTENCE_MODEL_NAMES:
                payload = torch.load(spec.ckpt_path, map_location="cpu", weights_only=False)
                if key == "swin3d_t_gpt2_captioner":
                    from transformers import AutoTokenizer

                    self.sent_tokenizers[key] = AutoTokenizer.from_pretrained("distilgpt2")
                    model = build_sentence_caption_model(
                        key, cfg=self.cfg, pretrained=True, seed=17
                    )
                else:
                    sv_path = self.project_root / "output/pbl6_full_sentence_018/sent_val_bundle/sentence_vocabulary.json"
                    sv = Vocabulary(read_json(sv_path)["words"]) if sv_path.exists() else self.vocab
                    self.sent_tokenizers[key] = sv
                    model = build_sentence_caption_model(
                        key, cfg=self.cfg, vocab_size=len(sv.words), pretrained=False, seed=17
                    )
            elif key in PRETRAINED_BENCH_MODEL_NAMES:
                payload = torch.load(spec.ckpt_path, map_location="cpu", weights_only=False)
                model = build_pretrained_bench_model(
                    key, len(self.vocab.words), self.cfg, seed=17, pretrained=False
                )
            elif key in PBL6_MODEL_NAMES:
                payload = torch.load(spec.ckpt_path, map_location="cpu", weights_only=False)
                model = build_pbl6_scratch_model(key, len(self.vocab.words), self.cfg, seed=17)
            else:
                raise ValueError(f"Unsupported model key: {key}")
            if "payload" not in locals():
                payload = torch.load(spec.ckpt_path, map_location="cpu", weights_only=False)
            state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
            if key in SEMANTIC_MODEL_NAMES:
                from online_lvc.semantic_models import load_semantic_state_dict

                load_semantic_state_dict(model, state)
            else:
                model.load_state_dict(state)
            model.to(self.device).eval()
            self.models[key] = model
            self.params_m[key] = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
            # Warmup 1 dummy clip so latency measurement reflects steady-state streaming
            dummy = torch.zeros((1, self.cfg.frames_per_segment, 3, 224, 224), device=self.device)
            with torch.inference_mode():
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_fp16):
                    if key in ALL_FULL_SENTENCE_KEYS:
                        _ = model.predict_sentences(dummy, self.sent_tokenizers[key], beam_size=1)
                    else:
                        _ = model.predict_segments(dummy, self.vocab)
            if self.device == "cuda":
                torch.cuda.synchronize()
            return model

    @torch.inference_mode()
    def infer_frames(
        self,
        model_key: str,
        frames_rgb_u8: np.ndarray,
        use_fp16: bool | None = None,
        multi_person: bool = False,
        reset_tracker: bool = True,
    ) -> dict[str, Any]:
        """Run online streaming inference on `(T, H, W, 3)` uint8 RGB clip (optional Multi-Person Batched Mode)."""
        model = self.get_model(model_key)
        amp_on = self.use_fp16 if use_fp16 is None else bool(use_fp16 and self.device == "cuda")

        # Ensure exact T=8 frames via uniform sampling if needed
        if frames_rgb_u8.shape[0] != self.cfg.frames_per_segment:
            idx = np.linspace(0, frames_rgb_u8.shape[0] - 1, self.cfg.frames_per_segment).round().astype(int)
            frames_rgb_u8 = frames_rgb_u8[idx]

        # Optional Step 1: Detect -> Hungarian Track -> Interaction Grouping -> Build [Global, Cluster_1..K] batch
        mp_info: dict[str, Any] | None = None
        clip_batch_np = [frames_rgb_u8]
        if multi_person:
            mp_info = self.mp_pipeline.analyze_clip(frames_rgb_u8, reset_tracker=reset_tracker)
            for cl in mp_info["clusters"]:
                clip_batch_np.append(cl["crop_frames"])

        x_batch = (
            torch.from_numpy(np.ascontiguousarray(np.stack(clip_batch_np, axis=0)))
            .to(self.device, non_blocking=True)
            .permute(0, 1, 4, 2, 3)
            .float()
            / 127.5
            - 1.0
        )

        with self._lock:
            if self.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if model_key in ALL_FULL_SENTENCE_KEYS:
                bs = 1 if model_key in ("swin3d_t_gpt2_captioner", "clip_motion_gpt2_captioner") else 3
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
                    outs_all = model.predict_sentences(x_batch, self.sent_tokenizers[model_key], beam_size=bs)
                if self.device == "cuda":
                    torch.cuda.synchronize()
                latency_ms = (time.perf_counter() - t0) * 1000.0
                vram_mib = (
                    float(torch.cuda.memory_allocated() / (1024.0 * 1024.0))
                    if self.device == "cuda"
                    else 0.0
                )
                out_s = outs_all[0]
                cap_str = str(out_s["caption"])
                mp_payload = {"enabled": False}
                if mp_info is not None:
                    cluster_outs = []
                    for ci, cl in enumerate(mp_info["clusters"]):
                        co = outs_all[ci + 1]
                        cluster_outs.append(
                            {
                                "cluster_id": cl["cluster_id"],
                                "member_ids": cl["member_ids"],
                                "raw_box": cl["raw_box"],
                                "crop_box": cl["crop_box"],
                                "is_interaction": cl["is_interaction"],
                                "motion_energy": cl["motion_energy"],
                                "caption": str(co["caption"]),
                                "is_silence": bool(co["is_silence"]),
                                "active_prob": round(float(co["active_prob"]), 3),
                            }
                        )
                    mp_payload = {
                        "enabled": True,
                        "person_count": mp_info["person_count"],
                        "cluster_count": len(cluster_outs),
                        "detect_ms": mp_info["detect_ms"],
                        "tracks": mp_info["tracks"],
                        "clusters": cluster_outs,
                    }
                total_lat = latency_ms + (mp_info["detect_ms"] if mp_info is not None else 0.0)
                return {
                    "model_key": model_key,
                    "model_title": self.specs[model_key].title,
                    "params_m": self.params_m.get(model_key, 0.0),
                    "top_caption": cap_str,
                    "caption_vi": "Nền tĩnh (Không có hành động)" if out_s["is_silence"] else "Mô tả câu đầy đủ (Full-Sentence)",
                    "is_silence": bool(out_s["is_silence"]),
                    "confidence": round(float(out_s["active_prob"]), 4),
                    "active_prob": round(float(out_s["active_prob"]), 4),
                    "silence_prob": round(float(out_s["silence_prob"]), 4),
                    "closed_top1": "sentence",
                    "closed_probs": [],
                    "motion_roi_box": [round(float(v), 4) for v in out_s["motion_roi_box"]],
                    "motion_roi_boxes": [
                        [round(float(v), 4) for v in b]
                        for b in out_s.get("motion_roi_boxes", [out_s["motion_roi_box"]])
                    ],
                    "motion_peak_gap": 0.0,
                    "motion_zoom_conf": round(float(out_s.get("motion_zoom_conf", 0.0)), 4),
                    "latency_ms": round(total_lat, 2),
                    "caption_latency_ms": round(latency_ms, 2),
                    "fps_equiv": round(1000.0 / max(1e-3, total_lat), 1),
                    "vram_mib": round(vram_mib, 1),
                    "fp16": amp_on,
                    "multi_person": mp_payload,
                }

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_on):
                pred = model.predict_segments(x_batch, self.vocab)
                bos = torch.ones((1, 1), dtype=torch.long, device=self.device)
                best_q = pred["fg_logits"][0:1].argmax(dim=-1)
                best_ctx = pred["cap_context"][0:1, best_q[0]]
                first_logits = model.caption_logits(best_ctx, bos)[0, 0].float()
                probs6 = F.softmax(first_logits[self.label_ids], dim=-1).cpu().tolist()
            if self.device == "cuda":
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0

            _, motion_stats, roi_boxes = extract_motion_roi_clip(x_batch[:1])
            roi_box = [round(float(v), 4) for v in roi_boxes[0].cpu().tolist()]
            peak_gap = float(motion_stats[0, 1].cpu())
            zoom_conf = float(motion_stats[0, 2].cpu())
            vram_mib = (
                float(torch.cuda.memory_allocated() / (1024.0 * 1024.0))
                if self.device == "cuda"
                else 0.0
            )

        res0 = pred["results"][0]
        top_cap = str(res0["top_caption"])
        sil_p = float(res0["silence_prob"])
        act_p = float(max(0.0, min(1.0, 1.0 - sil_p)))
        ranked = sorted(
            [{"label": lbl, "label_vi": VI_LABELS[lbl], "prob": round(float(p), 4)} for lbl, p in zip(LABELS, probs6)],
            key=lambda item: item["prob"],
            reverse=True,
        )
        mp_payload = {"enabled": False}
        if mp_info is not None:
            cluster_outs = []
            for ci, cl in enumerate(mp_info["clusters"]):
                cr = pred["results"][ci + 1]
                c_cap = str(cr["top_caption"])
                c_sil = float(cr["silence_prob"])
                cluster_outs.append(
                    {
                        "cluster_id": cl["cluster_id"],
                        "member_ids": cl["member_ids"],
                        "raw_box": cl["raw_box"],
                        "crop_box": cl["crop_box"],
                        "is_interaction": cl["is_interaction"],
                        "motion_energy": cl["motion_energy"],
                        "caption": c_cap,
                        "caption_vi": VI_LABELS.get(c_cap, c_cap),
                        "is_silence": c_cap == "silence",
                        "active_prob": round(max(0.0, min(1.0, 1.0 - c_sil)), 3),
                    }
                )
            mp_payload = {
                "enabled": True,
                "person_count": mp_info["person_count"],
                "cluster_count": len(cluster_outs),
                "detect_ms": mp_info["detect_ms"],
                "tracks": mp_info["tracks"],
                "clusters": cluster_outs,
            }
        total_lat = latency_ms + (mp_info["detect_ms"] if mp_info is not None else 0.0)
        return {
            "model_key": model_key,
            "model_title": self.specs[model_key].title,
            "params_m": self.params_m.get(model_key, 0.0),
            "top_caption": top_cap,
            "caption_vi": VI_LABELS.get(top_cap, top_cap),
            "is_silence": top_cap == "silence",
            "confidence": round(float(res0.get("top_confidence", act_p)), 4),
            "active_prob": round(act_p, 4),
            "silence_prob": round(sil_p, 4),
            "closed_top1": ranked[0]["label"],
            "closed_probs": ranked,
            "motion_roi_box": res0.get("motion_roi_box", roi_box),
            "motion_roi_boxes": [res0.get("motion_roi_box", roi_box)],
            "motion_peak_gap": round(peak_gap, 4),
            "motion_zoom_conf": round(zoom_conf, 4),
            "latency_ms": round(total_lat, 2),
            "caption_latency_ms": round(latency_ms, 2),
            "fps_equiv": round(1000.0 / max(1e-3, total_lat), 1),
            "vram_mib": round(vram_mib, 1),
            "fp16": amp_on,
            "multi_person": mp_payload,
        }

    def load_sample_frames(self, sample_id: str) -> tuple[np.ndarray, dict[str, Any]]:
        if sample_id not in self.gallery_map:
            raise KeyError(f"Unknown sample_id: {sample_id}")
        meta = self.gallery_map[sample_id]
        with np.load(meta["npz_path"]) as data:
            key = "pixels" if "pixels" in data.files else ("frames" if "frames" in data.files else data.files[0])
            arr = np.array(data[key])
        return arr, meta


def render_hud_frame(
    rgb_frame: np.ndarray,
    result: dict[str, Any],
    gt_label: str | None = None,
    step_text: str = "",
    out_w: int = 768,
    out_h: int = 520,
) -> np.ndarray:
    """Render sleek surveillance HUD BGR image with Motion-ROI box, PiP zoom, and telemetry."""
    canvas = np.full((out_h, out_w, 3), (30, 22, 18), dtype=np.uint8)  # Cool dark slate (BGR)
    vid_size = 448
    vx0, vy0 = 16, 56
    bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    vid_disp = cv2.resize(bgr, (vid_size, vid_size), interpolation=cv2.INTER_CUBIC)

    # Draw Motion-ROI bounding box(es) OR Multi-Person Track IDs + Union Interaction Clusters
    box = result.get("motion_roi_box", [0.0, 0.0, 1.0, 1.0])
    is_sil = bool(result["is_silence"])
    box_col = (165, 150, 130) if is_sil else (160, 210, 40)  # BGR teal/emerald for active
    mp = result.get("multi_person") or {}
    if mp.get("enabled") and mp.get("tracks"):
        # 1. Draw individual tracked person boxes (amber/cyan)
        for tr in mp["tracks"]:
            tb = tr["box"]
            tx0, ty0 = int(round(tb[0] * vid_size)), int(round(tb[1] * vid_size))
            tx1, ty1 = int(round(tb[2] * vid_size)), int(round(tb[3] * vid_size))
            cv2.rectangle(vid_disp, (tx0, ty0), (tx1, ty1), (75, 195, 250), 1)
            cv2.putText(
                vid_disp,
                f"#{tr['track_id']} ({tr['score']*100:.0f}%)",
                (max(3, tx0 + 2), max(14, ty0 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (75, 210, 255),
                1,
                cv2.LINE_AA,
            )
        # 2. Draw Union Interaction Clusters (bold emerald / magenta)
        cl_colors = [(160, 225, 50), (245, 120, 220), (80, 175, 255)]
        for ci, cl in enumerate(mp.get("clusters", [])):
            cb = cl["raw_box"]
            ccol = cl_colors[ci % len(cl_colors)]
            cx0, cy0 = int(round(cb[0] * vid_size)), int(round(cb[1] * vid_size))
            cx1, cy1 = int(round(cb[2] * vid_size)), int(round(cb[3] * vid_size))
            cv2.rectangle(vid_disp, (cx0, cy0), (cx1, cy1), ccol, 2)
            ids_tag = "+".join(f"#{i}" for i in cl["member_ids"][:3])
            if len(cl["member_ids"]) > 3:
                ids_tag += "+"
            is_short_cap = len(str(cl["caption"]).split()) <= 2
            lbl_txt = (
                f"G{cl['cluster_id']}[{ids_tag}]: {str(cl['caption']).upper()}"
                if is_short_cap
                else f"G{cl['cluster_id']}[{ids_tag}{' INT' if cl['is_interaction'] else ''}]"
            )
            (tw_l, th_l), _ = cv2.getTextSize(lbl_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
            lx0 = max(2, min(cx0, vid_size - tw_l - 8))
            ly0 = max(16, cy0 + 14)
            cv2.rectangle(vid_disp, (lx0, ly0 - th_l - 4), (min(vid_size - 2, lx0 + tw_l + 6), ly0 + 3), (20, 18, 16), -1)
            cv2.putText(vid_disp, lbl_txt, (lx0 + 3, ly0), cv2.FONT_HERSHEY_SIMPLEX, 0.40, ccol, 1, cv2.LINE_AA)
        # Focus PiP zoom onto the top active cluster if available
        if mp.get("clusters"):
            box = mp["clusters"][0]["crop_box"]
    else:
        roi_all = result.get("motion_roi_boxes") or [box]
        for r_i, rbox in enumerate(roi_all[:2]):
            rx0 = int(round(rbox[0] * vid_size))
            ry0 = int(round(rbox[1] * vid_size))
            rx1 = int(round(rbox[2] * vid_size))
            ry1 = int(round(rbox[3] * vid_size))
            rcol = box_col if r_i == 0 else (235, 165, 65)
            cv2.rectangle(vid_disp, (rx0, ry0), (rx1, ry1), rcol, 2 if r_i == 0 else 1)
            r_lbl = (
                f"Motion-ROI ({result.get('motion_zoom_conf', 0.0)*100:.0f}%)"
                if r_i == 0
                else "ROI #2 (Multi-Peak)"
            )
            cv2.putText(
                vid_disp,
                r_lbl,
                (max(4, rx0 + 4), max(18, ry0 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48 if r_i == 0 else 0.42,
                rcol,
                1,
                cv2.LINE_AA,
            )
    canvas[vy0 : vy0 + vid_size, vx0 : vx0 + vid_size] = vid_disp

    # If model emitted a multi-word full sentence, overlay crisp wrapped subtitle strip on bottom of video
    cap_words = str(result["top_caption"]).split()
    if not is_sil and len(cap_words) >= 3:
        lines_sub, cur_l = [], ""
        for w in cap_words:
            cand = (cur_l + " " + w).strip()
            if len(cand) > 46 and cur_l:
                lines_sub.append(cur_l)
                cur_l = w
            else:
                cur_l = cand
        if cur_l:
            lines_sub.append(cur_l)
        lines_sub = lines_sub[:3]
        strip_h = 14 + 20 * len(lines_sub)
        sub_y0 = vy0 + vid_size - strip_h
        overlay = canvas[sub_y0 : vy0 + vid_size, vx0 : vx0 + vid_size].copy()
        cv2.rectangle(overlay, (0, 0), (vid_size, strip_h), (15, 18, 25), -1)
        cv2.addWeighted(overlay, 0.78, canvas[sub_y0 : vy0 + vid_size, vx0 : vx0 + vid_size], 0.22, 0, canvas[sub_y0 : vy0 + vid_size, vx0 : vx0 + vid_size])
        for li, ltxt in enumerate(lines_sub):
            cv2.putText(
                canvas,
                ltxt,
                (vx0 + 10, sub_y0 + 18 + li * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (245, 250, 255),
                1,
                cv2.LINE_AA,
            )

    # Header bar (Cool navy BGR)
    cv2.rectangle(canvas, (0, 0), (out_w, 46), (46, 33, 24), -1)
    cv2.rectangle(canvas, (0, 44), (out_w, 46), (136, 148, 13), -1)  # Teal bottom accent
    clean_title = (
        str(result["model_title"])
        .replace(" (Full Sentence)", "")
        .replace(" (Kinetics-400)", "")
        .strip()
    )
    tw_step = 0
    if step_text:
        (tw_step, _), _ = cv2.getTextSize(step_text, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        cv2.putText(
            canvas,
            step_text,
            (out_w - tw_step - 14, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 210, 135),
            1,
            cv2.LINE_AA,
        )
    max_title_w = out_w - tw_step - 42
    title_str = f"PBL6 ONLINE LVC  |  {clean_title}"
    while len(title_str) > 22:
        (tw_t, _), _ = cv2.getTextSize(title_str, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        if tw_t <= max_title_w:
            break
        title_str = title_str[:-4].rstrip() + "..."
    cv2.putText(
        canvas,
        title_str,
        (16, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (250, 245, 240),
        1,
        cv2.LINE_AA,
    )

    # Right Telemetry Panel
    px = vx0 + vid_size + 18
    pw = out_w - px - 14
    is_sent_out = (not is_sil) and (len(cap_words) >= 3 or not result.get("closed_probs"))

    # Status Pill (ACTIVE vs SILENCE)
    pill_col = (96, 84, 72) if is_sil else (76, 155, 46)
    cv2.rectangle(canvas, (px, vy0), (px + pw, vy0 + 54), pill_col, -1)
    if is_sil:
        pill_label = "SILENCE GATE: STATIC"
    elif is_sent_out:
        pill_label = "ACTIVE: FULL-SENTENCE"
    else:
        pill_label = f"ACTION: {result['top_caption'].upper()}"
    cv2.putText(
        canvas,
        pill_label,
        (px + 10, vy0 + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"Conf: {result['confidence']*100:.1f}%  |  ActP: {result['active_prob']*100:.0f}%",
        (px + 10, vy0 + 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (245, 245, 235),
        1,
        cv2.LINE_AA,
    )

    # Ground Truth comparison badge (if known)
    y_cur = vy0 + 68
    if gt_label is not None:
        gt_str = str(gt_label).strip()
        is_gt_sent = len(gt_str.split()) >= 3
        if is_gt_sent:
            gt_col = (195, 165, 65)  # Info blue-teal for free-form sentence reference
            gt_disp = f"REF: {gt_str[:21]}{'...' if len(gt_str) > 21 else ''}"
        else:
            hit = (result["top_caption"] == gt_str) or (is_sent_out and gt_str != "silence")
            gt_col = (80, 185, 50) if hit else (75, 75, 225)
            tag = "ACTIVE" if (is_sent_out and gt_str != "silence") else ("MATCH" if hit else "MISS")
            gt_disp = f"GT: {gt_str.upper()[:16]}  ({tag})"
        cv2.rectangle(canvas, (px, y_cur), (px + pw, y_cur + 32), (56, 42, 34), -1)
        cv2.rectangle(canvas, (px, y_cur), (px + 5, y_cur + 32), gt_col, -1)
        cv2.putText(
            canvas,
            gt_disp,
            (px + 12, y_cur + 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44 if is_gt_sent else 0.46,
            (245, 240, 230),
            1,
            cv2.LINE_AA,
        )
        y_cur += 44

    # PiP Motion-ROI Zoomed Preview
    cv2.putText(canvas, "Motion-ROI Zoom View:", (px, y_cur + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 195, 180), 1, cv2.LINE_AA)
    y_cur += 22
    h0, w0 = bgr.shape[:2]
    cx0, cy0 = max(0, int(round(box[0] * w0))), max(0, int(round(box[1] * h0)))
    cx1, cy1 = min(w0, max(cx0 + 16, int(round(box[2] * w0)))), min(h0, max(cy0 + 16, int(round(box[3] * h0))))
    crop_bgr = cv2.resize(bgr[cy0:cy1, cx0:cx1], (124, 124), interpolation=cv2.INTER_CUBIC)
    canvas[y_cur : y_cur + 124, px : px + 124] = crop_bgr
    cv2.rectangle(canvas, (px, y_cur), (px + 124, y_cur + 124), box_col, 1)

    # Latency & VRAM box next to PiP
    lx = px + 134
    cv2.putText(canvas, f"{result['latency_ms']:.1f} ms", (lx, y_cur + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (255, 220, 110), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"~{result['fps_equiv']:.0f} clips/s", (lx, y_cur + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 205, 190), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"VRAM: {result['vram_mib']:.0f} MB", (lx, y_cur + 84), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (190, 225, 175), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Params: {result['params_m']:.1f}M", (lx, y_cur + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (215, 200, 190), 1, cv2.LINE_AA)
    y_cur += 140

    # Bottom Telemetry Block: Multi-Person Clusters OR Closed-Set Probabilities OR Full-Sentence Caption Panel
    if mp.get("enabled") and mp.get("clusters"):
        cv2.putText(
            canvas,
            f"Multi-Person ({mp.get('person_count', 0)} ppl -> {mp.get('cluster_count', 0)} grp):",
            (px, y_cur + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (110, 225, 255),
            1,
            cv2.LINE_AA,
        )
        y_cur += 20
        box_h = max(68, out_h - y_cur - 14)
        cv2.rectangle(canvas, (px, y_cur), (px + pw, y_cur + box_h), (46, 35, 28), -1)
        cv2.rectangle(canvas, (px, y_cur), (px + 4, y_cur + box_h), (160, 225, 50), -1)
        cl_colors = [(160, 225, 50), (245, 120, 220), (80, 175, 255)]
        ly = y_cur + 16
        for ci, cl in enumerate(mp["clusters"][:2]):
            ids_tag = "+".join(f"#{i}" for i in cl["member_ids"])
            kind_t = "INT" if cl["is_interaction"] else "SOLO"
            ccol = cl_colors[ci % len(cl_colors)]
            hdr = f"G{cl['cluster_id']} [{ids_tag} {kind_t}] ({cl['active_prob']*100:.0f}%)"
            cv2.putText(canvas, hdr[:33], (px + 9, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.40, ccol, 1, cv2.LINE_AA)
            ly += 16
            cap_c = str(cl["caption"])
            if len(cap_c) > 33:
                cap_c = cap_c[:30].rstrip() + "..."
            cv2.putText(canvas, cap_c, (px + 11, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (240, 244, 248), 1, cv2.LINE_AA)
            ly += 21
            if ly > y_cur + box_h - 6:
                break
    elif result.get("closed_probs"):
        cv2.putText(canvas, "Closed-Set Probabilities:", (px, y_cur + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 195, 180), 1, cv2.LINE_AA)
        y_cur += 22
        for row in result["closed_probs"][:4]:
            lbl = row["label"]
            prob = float(row["prob"])
            bar_w = int(round(prob * (pw - 105)))
            cv2.putText(canvas, f"{lbl[:8]:8s}", (px, y_cur + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 230, 220), 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (px + 72, y_cur + 2), (px + pw - 36, y_cur + 14), (62, 48, 40), -1)
            cv2.rectangle(canvas, (px + 72, y_cur + 2), (px + 72 + bar_w, y_cur + 14), (245, 155, 50), -1)
            cv2.putText(canvas, f"{prob*100:4.0f}%", (px + pw - 33, y_cur + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (230, 220, 210), 1, cv2.LINE_AA)
            y_cur += 22
    else:
        n_words = 0 if is_sil else len(cap_words)
        cv2.putText(
            canvas,
            f"Generated Caption ({n_words} words):" if not is_sil else "Generated Caption (Silence Gate):",
            (px, y_cur + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (210, 195, 180),
            1,
            cv2.LINE_AA,
        )
        y_cur += 20
        box_h = max(68, out_h - y_cur - 14)
        cv2.rectangle(canvas, (px, y_cur), (px + pw, y_cur + box_h), (46, 35, 28), -1)
        cv2.rectangle(canvas, (px, y_cur), (px + 4, y_cur + box_h), box_col, -1)
        cap_display = "No foreground action detected." if is_sil else str(result["top_caption"])
        wrap_lines, cur_line = [], ""
        for w in cap_display.split():
            cand = (cur_line + " " + w).strip()
            if len(cand) > 30 and cur_line:
                wrap_lines.append(cur_line)
                cur_line = w
            else:
                cur_line = cand
        if cur_line:
            wrap_lines.append(cur_line)
        max_lines = max(2, (box_h - 10) // 18)
        for li, ltxt in enumerate(wrap_lines[:max_lines]):
            cv2.putText(
                canvas,
                ltxt,
                (px + 10, y_cur + 18 + li * 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (245, 248, 250) if not is_sil else (195, 185, 175),
                1,
                cv2.LINE_AA,
            )

    return canvas


def export_mp4_demo(
    engine: RealtimeInferenceEngine,
    model_key: str,
    out_path: Path,
    source_video: str | None = None,
    showcase_reel: bool = False,
    fps_out: float = 8.0,
    multi_person: bool = False,
) -> dict[str, Any]:
    """Render annotated MP4 demo video from a local video file or curated CCTV/Val showcase reel."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_w, out_h = 768, 520
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_out,
        (out_w, out_h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter at {out_path}")

    records_summary = []
    if showcase_reel or not source_video:
        is_sent_model = model_key in ALL_FULL_SENTENCE_KEYS
        if is_sent_model:
            cctv_act = [g for g in engine.gallery if g["domain"] == "Unseen CCTV Sentences" and not g["is_silence"]]
            cctv_sil = [g for g in engine.gallery if g["domain"] == "Unseen CCTV Sentences" and g["is_silence"]]
        else:
            cctv_act = [g for g in engine.gallery if g["domain"] == "Unseen CCTV (UCA)" and not g["is_silence"]]
            cctv_sil = [g for g in engine.gallery if g["domain"] == "Unseen CCTV (UCA)" and g["is_silence"]]
        char_act = [g for g in engine.gallery if g["domain"].startswith("Charades") and not g["is_silence"]]
        picked = []
        seen_lbls = set()
        for g in cctv_act:
            key_lbl = g["id"] if is_sent_model else g["label"]
            if key_lbl not in seen_lbls and len(picked) < 4:
                picked.append(g)
                seen_lbls.add(key_lbl)
        picked.extend(cctv_sil[:2])
        seen_c = set()
        for g in char_act:
            if g["label"] not in seen_c and len(picked) < 10:
                picked.append(g)
                seen_c.add(g["label"])

        for idx, meta in enumerate(picked):
            frames_u8, _ = engine.load_sample_frames(meta["id"])
            res = engine.infer_frames(model_key, frames_u8, multi_person=multi_person, reset_tracker=True)
            gt_disp = meta["label_vi"] if (is_sent_model and meta["domain"].startswith("Charades")) else meta["label"]
            records_summary.append({"id": meta["id"], "domain": meta["domain"], "gt": gt_disp, "pred": res["top_caption"], "latency_ms": res["latency_ms"]})
            # Repeat clip twice at smooth playback speed so viewer can clearly read HUD
            for _loop in range(2):
                for f_i in range(frames_u8.shape[0]):
                    hud = render_hud_frame(
                        frames_u8[f_i],
                        res,
                        gt_label=gt_disp,
                        step_text=f"Clip {idx+1}/{len(picked)} ({meta['domain'][:11]})",
                        out_w=out_w,
                        out_h=out_h,
                    )
                    for _hold in range(2):
                        writer.write(hud)
    else:
        cap = cv2.VideoCapture(source_video)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open source video: {source_video}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        sample_every = max(1, int(round(src_fps / 2.0)))  # ~2 Hz causal sampling (8 frames = 4s window)
        buf: deque[np.ndarray] = deque(maxlen=engine.cfg.frames_per_segment)
        last_res: dict[str, Any] | None = None
        frame_idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % sample_every == 0:
                rgb224 = letterbox_rgb_frame(bgr, 224)
                buf.append(rgb224)
                if len(buf) == engine.cfg.frames_per_segment:
                    clip = np.stack(list(buf), axis=0)
                    last_res = engine.infer_frames(
                        model_key, clip, multi_person=multi_person, reset_tracker=False
                    )
                    t_sec = frame_idx / src_fps
                    records_summary.append({"t_sec": round(t_sec, 1), "pred": last_res["top_caption"], "latency_ms": last_res["latency_ms"]})
                    hud = render_hud_frame(
                        rgb224,
                        last_res,
                        gt_label=None,
                        step_text=f"t={t_sec:05.1f}s (Live)",
                        out_w=out_w,
                        out_h=out_h,
                    )
                    for _hold in range(max(1, int(round(fps_out / 2.0)))):
                        writer.write(hud)
            frame_idx += 1
        cap.release()

    writer.release()
    return {"out_path": str(out_path), "model_key": model_key, "steps": len(records_summary), "records": records_summary}


def run_opencv_live(
    engine: RealtimeInferenceEngine, model_key: str, source: str, multi_person: bool = False
) -> None:
    """Run native OpenCV real-time streaming window (webcam `0` or video path)."""
    src_val: Any = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src_val)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video/camera source: {source}")

    keys = list(engine.specs.keys())
    cur_idx = keys.index(model_key) if model_key in keys else 0
    buf: deque[np.ndarray] = deque(maxlen=engine.cfg.frames_per_segment)
    last_sample_t = 0.0
    last_res: dict[str, Any] | None = None
    mp_on = bool(multi_person)

    print("[DEMO] Press 'm' to switch model, 'p' to toggle Multi-Person Tracking, 'q' to quit.", flush=True)
    while True:
        ok, bgr = cap.read()
        if not ok:
            if isinstance(src_val, str):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            break
        now = time.perf_counter()
        rgb224 = letterbox_rgb_frame(bgr, 224)
        if now - last_sample_t >= 0.35 or len(buf) < engine.cfg.frames_per_segment:
            buf.append(rgb224)
            last_sample_t = now
            if len(buf) == engine.cfg.frames_per_segment:
                last_res = engine.infer_frames(
                    keys[cur_idx], np.stack(list(buf), axis=0), multi_person=mp_on, reset_tracker=False
                )

        if last_res is not None:
            hud = render_hud_frame(
                rgb224, last_res, step_text=f"LIVE [{'MP:ON' if mp_on else 'MP:OFF'} m/p/q]"
            )
            cv2.imshow("PBL6 Online Video Captioning Live Demo", hud)
        else:
            cv2.imshow("PBL6 Online Video Captioning Live Demo", bgr)

        k = cv2.waitKey(15) & 0xFF
        if k == ord("q"):
            break
        if k == ord("m"):
            cur_idx = (cur_idx + 1) % len(keys)
            print(f"[DEMO] Switched model -> {keys[cur_idx]}", flush=True)
        if k == ord("p"):
            mp_on = not mp_on
            print(f"[DEMO] Multi-Person Tracking -> {'ON' if mp_on else 'OFF'}", flush=True)

    cap.release()
    cv2.destroyAllWindows()


HTML_DASHBOARD = r"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>PBL6 Online Live Video Captioning — Real-Time Demo</title>
<style>
  :root {
    --bg:#0d1117; --card:#161b22; --border:#30363d; --text:#e6edf3;
    --muted:#8b949e; --accent:#2f81f7; --green:#238636; --teal:#16a085; --amber:#d29922; --red:#da3633;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { display:flex; align-items:center; justify-content:space-between; padding:14px 24px; background:var(--card); border-bottom:1px solid var(--border); }
  header h1 { margin:0; font-size:18px; letter-spacing:0.2px; }
  header .sub { color:var(--muted); font-size:12.5px; margin-top:2px; }
  .badge { padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; background:#1f2937; border:1px solid var(--border); color:#79c0ff; }
  .grid { display:grid; grid-template-columns:1.35fr 1fr; gap:18px; max-width:1440px; margin:18px auto; padding:0 18px 24px; }
  @media (max-width:980px){ .grid { grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .card h2 { margin:0 0 12px; font-size:14.5px; color:#c9d1d9; text-transform:uppercase; letter-spacing:0.5px; }
  .viewport { position:relative; width:100%; background:#010409; border-radius:10px; overflow:hidden; border:1px solid var(--border); min-height:380px; display:flex; align-items:center; justify-content:center; }
  .viewport img { width:100%; height:auto; display:block; }
  .controls { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; align-items:center; }
  select, button, input[type=file] { background:#21262d; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px 12px; font-size:13px; cursor:pointer; }
  button.primary { background:var(--teal); border-color:#1abc9c; font-weight:600; }
  button.secondary { background:#1f6feb; border-color:#388bfd; font-weight:600; }
  button:hover { filter:brightness(1.1); }
  .kpi-row { display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin-bottom:14px; }
  .kpi { background:#0d1117; border:1px solid var(--border); border-radius:10px; padding:10px 12px; }
  .kpi .lbl { font-size:11px; color:var(--muted); text-transform:uppercase; }
  .kpi .val { font-size:20px; font-weight:700; margin-top:4px; color:#79c0ff; }
  .status-box { padding:14px; border-radius:10px; margin-bottom:14px; border:1px solid var(--border); background:#0d1117; }
  .status-box.active { border-left:5px solid #2ea043; }
  .status-box.silence { border-left:5px solid #8b949e; }
  .status-main { font-size:22px; font-weight:700; }
  .status-vi { font-size:13.5px; color:#9ecbff; margin-top:2px; }
  .bar-row { display:flex; align-items:center; gap:8px; margin:6px 0; font-size:12.5px; }
  .bar-name { width:84px; color:#c9d1d9; }
  .bar-track { flex:1; height:10px; background:#21262d; border-radius:99px; overflow:hidden; }
  .bar-fill { height:100%; background:linear-gradient(90deg,#16a085,#2f81f7); border-radius:99px; transition:width 0.2s; }
  .bar-pct { width:44px; text-align:right; color:var(--muted); font-variant-numeric:tabular-nums; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; margin-top:8px; }
  th, td { padding:7px 8px; border-bottom:1px solid var(--border); text-align:left; }
  th { color:var(--muted); font-weight:600; }
  .pill-ok { color:#3fb950; font-weight:700; }
  .pill-miss { color:#f85149; font-weight:700; }
  .log { max-height:150px; overflow-y:auto; font-family:ui-monospace,Consolas,monospace; font-size:12px; background:#0d1117; padding:10px; border-radius:8px; border:1px solid var(--border); margin-top:10px; }
  .log div { padding:2px 0; border-bottom:1px dashed #21262d; }
</style>
</head>
<body>
<header>
  <div>
    <h1>PBL6 — Online Live Video Captioning &amp; CCTV Action Recognition</h1>
    <div class="sub">Khoa CNTT — ĐH Bách Khoa Đà Nẵng (DUT) · Real-Time Streaming Inference Dashboard</div>
  </div>
  <div class="badge" id="hwBadge">GPU Ready</div>
</header>

<div class="grid">
  <div class="card">
    <h2>1. Live Video Stream &amp; Causal Motion-ROI HUD</h2>
    <div class="viewport"><img id="hudImg" alt="Live HUD" /></div>
    <div class="controls">
      <label style="font-size:12.5px;color:var(--muted)">Model:</label>
      <select id="modelSel"></select>
      <label style="font-size:12.5px;color:var(--muted)">Domain:</label>
      <select id="domainSel">
        <option value="all">Tất cả (Trình Cà Phê + CCTV Sentences + CCTV 6-class + Val)</option>
        <option value="Trinh Ca Phe (Real CCTV)">Trình Cà Phê Real CCTV (Đà Nẵng)</option>
        <option value="Unseen CCTV Sentences">Unseen CCTV Full-Sentence (120 clips)</option>
        <option value="Unseen CCTV (UCA)">Unseen CCTV 6-Class (60 clips)</option>
        <option value="Charades Val">Charades Val (48 clips)</option>
      </select>
      <select id="sampleSel" style="max-width:250px"></select>
      <button class="primary" onclick="runCurrentSample()">Chạy Clip</button>
      <button onclick="stepSample(-1)">◀ Trước</button>
      <button onclick="stepSample(1)">Sau ▶</button>
      <button class="secondary" onclick="compareAllModels()">So sánh tất cả Model</button>
    </div>
    <div class="controls" style="border-top:1px solid var(--border);padding-top:10px">
      <label style="display:inline-flex;align-items:center;gap:6px;padding:6px 10px;border-radius:8px;background:#1b2838;border:1px solid #2f81f7;font-size:12.5px;cursor:pointer;color:#79c0ff;font-weight:600">
        <input type="checkbox" id="mpToggle" checked onchange="if(!webcamOn) runCurrentSample()" />
        Multi-Person Tracking &amp; Grouping (FPN-320 + Hungarian)
      </label>
      <input type="file" id="uploadInput" accept="video/*" />
      <button onclick="uploadVideo()">Upload 1 Clip</button>
      <button class="primary" onclick="chapterizeUpload()">Popup Tóm tắt theo Cảnh (~15s)</button>
      <label style="font-size:12px;color:var(--muted)">Min:<input id="chMin" type="number" value="6" min="3" max="15" style="width:48px;background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:3px 5px;margin-left:3px" />s</label>
      <label style="font-size:12px;color:var(--muted)">Target:<input id="chTarget" type="number" value="15" min="6" max="45" style="width:52px;background:#0d1117;color:#79c0ff;font-weight:700;border:1px solid #2f81f7;border-radius:6px;padding:3px 5px;margin-left:3px" />s</label>
      <label style="font-size:12px;color:var(--muted)">Max:<input id="chMax" type="number" value="28" min="12" max="90" style="width:52px;background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:3px 5px;margin-left:3px" />s</label>
      <button onclick="toggleWebcam()" id="camBtn">Bật Webcam Live</button>
      <button onclick="toggleAutoPlay()" id="autoBtn">Tự động chạy Gallery</button>
    </div>
    <div id="popupToast" style="display:none;margin-top:12px;padding:12px 14px;border-radius:10px;background:#0d2330;border:1.5px solid #2dd4bf;border-left:6px solid #2dd4bf">
      <div id="toastHead" style="font-size:12px;font-weight:700;color:#5eead4"></div>
      <div id="toastTitle" style="font-size:16px;font-weight:700;color:#ffffff;margin-top:3px"></div>
      <div id="toastSub" style="font-size:12px;color:#cbd5e1;margin-top:3px"></div>
    </div>
    <div id="chapterBox" style="margin-top:14px;display:none">
      <h2>Dòng thời gian Popup &amp; Tóm tắt Đoạn linh động</h2>
      <div id="chapterList"></div>
    </div>
    <div id="compareBox" style="margin-top:14px;display:none">
      <h2>So sánh trực tiếp tất cả mô hình trên cùng clip</h2>
      <table>
        <thead><tr><th>Mô hình</th><th>Tham số</th><th>Dự đoán Free-Gen</th><th>Closed-6</th><th>Silence Prob</th><th>Latency</th></tr></thead>
        <tbody id="compareBody"></tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>2. Telemetry &amp; Silence Gate Trực tuyến</h2>
    <div class="status-box active" id="statusBox">
      <div class="status-main" id="predMain">—</div>
      <div class="status-vi" id="predVi">Chọn clip hoặc bật webcam để bắt đầu...</div>
      <div style="margin-top:8px;font-size:12.5px;color:var(--muted)" id="gtLine"></div>
    </div>

    <div class="kpi-row">
      <div class="kpi"><div class="lbl">Latency (p50)</div><div class="val" id="kpiLat">—</div></div>
      <div class="kpi"><div class="lbl">Throughput</div><div class="val" id="kpiFps">—</div></div>
      <div class="kpi"><div class="lbl">Active Prob</div><div class="val" id="kpiAct">—</div></div>
    </div>

    <div id="mpBox" style="display:none;margin-bottom:14px">
      <h2>Phân tích Đa đối tượng (Tracks &amp; Interaction Clusters)</h2>
      <div id="mpMeta" style="font-size:12px;color:#79c0ff;margin-bottom:6px"></div>
      <div id="mpClusters"></div>
    </div>

    <h2>Xác suất 6 lớp hành động (Closed-Set)</h2>
    <div id="barsBox"></div>

    <h2 style="margin-top:16px">Nhật ký Online Caption Stream</h2>
    <div class="log" id="eventLog"></div>
  </div>
</div>

<script>
let allSamples = [];
let filteredSamples = [];
let currentFrames = [];
let animTimer = null;
let autoPlayTimer = null;
let webcamOn = false;

async function init() {
  const info = await (await fetch('/api/info')).json();
  document.getElementById('hwBadge').textContent = `${info.device_name} · FP16 ${info.fp16 ? 'ON' : 'OFF'}`;
  const mSel = document.getElementById('modelSel');
  info.models.forEach(m => {
    const opt = document.createElement('option');
    opt.value = m.key;
    opt.textContent = `${m.title} [${m.group}]`;
    mSel.appendChild(opt);
  });
  allSamples = await (await fetch('/api/samples')).json();
  document.getElementById('domainSel').addEventListener('change', filterSamples);
  mSel.addEventListener('change', () => { if (!webcamOn) runCurrentSample(); });
  filterSamples();
  if (filteredSamples.length > 0) runCurrentSample();
}

function filterSamples() {
  const dom = document.getElementById('domainSel').value;
  filteredSamples = dom === 'all' ? allSamples : allSamples.filter(s => s.domain === dom);
  const sSel = document.getElementById('sampleSel');
  sSel.innerHTML = '';
  filteredSamples.forEach(s => {
    const opt = document.createElement('option');
    opt.value = s.id;
    opt.textContent = `[${s.domain.startsWith('Unseen') ? 'CCTV' : 'Val'}] ${s.label.toUpperCase()} — ${s.id}`;
    sSel.appendChild(opt);
  });
}

function stepSample(delta) {
  const sSel = document.getElementById('sampleSel');
  if (!filteredSamples.length) return;
  let idx = (sSel.selectedIndex + delta + filteredSamples.length) % filteredSamples.length;
  sSel.selectedIndex = idx;
  runCurrentSample();
}

function updateTelemetry(res, gtLabel, sampleId) {
  const box = document.getElementById('statusBox');
  box.className = 'status-box ' + (res.is_silence ? 'silence' : 'active');
  document.getElementById('predMain').textContent = res.is_silence ? 'SILENCE (Nền tĩnh)' : res.top_caption.toUpperCase();
  document.getElementById('predVi').textContent = res.caption_vi + ` · Độ tin cậy ${(res.confidence*100).toFixed(1)}%`;
  const gtEl = document.getElementById('gtLine');
  if (gtLabel) {
    const ok = res.top_caption === gtLabel;
    gtEl.innerHTML = `Ground Truth: <b>${gtLabel.toUpperCase()}</b> — <span class="${ok?'pill-ok':'pill-miss'}">${ok?'CHÍNH XÁC':'SAI LỆCH'}</span>`;
  } else {
    gtEl.textContent = 'Nguồn video trực tiếp (không có nhãn đối chứng)';
  }
  document.getElementById('kpiLat').textContent = `${res.latency_ms.toFixed(1)} ms`;
  document.getElementById('kpiFps').textContent = `${res.fps_equiv.toFixed(0)} clips/s`;
  document.getElementById('kpiAct').textContent = `${(res.active_prob*100).toFixed(0)}%`;

  const mp = res.multi_person || {};
  const mpBox = document.getElementById('mpBox');
  if (mp.enabled) {
    mpBox.style.display = 'block';
    document.getElementById('mpMeta').textContent =
      `Phát hiện: ${mp.person_count || 0} người · Gom thành ${mp.cluster_count || 0} cụm hoạt động · Detect+Track: ${(mp.detect_ms || 0).toFixed(1)} ms`;
    const cls = mp.clusters || [];
    document.getElementById('mpClusters').innerHTML = cls.length ? cls.map(c => {
      const ids = c.member_ids.map(i => '#' + i).join(' + ');
      const tag = c.is_interaction ? '<span style="color:#f0883e;font-weight:700">[Tương tác]</span>' : '<span style="color:#3fb950">[Đơn lẻ]</span>';
      return `<div style="padding:7px 10px;margin:5px 0;background:#0d1117;border:1px solid #30363d;border-left:4px solid #2f81f7;border-radius:8px;font-size:12.5px">
        <div><b>Cụm G${c.cluster_id} (${ids})</b> ${tag} · ActP ${(c.active_prob*100).toFixed(0)}%</div>
        <div style="color:#e6edf3;margin-top:3px">${c.caption}</div>
      </div>`;
    }).join('') : '<div style="font-size:12px;color:#8b949e">Không phát hiện người chuyển động trong khung hình.</div>';
  } else {
    mpBox.style.display = 'none';
  }

  const bars = document.getElementById('barsBox');
  bars.innerHTML = res.closed_probs.map(r => `
    <div class="bar-row">
      <div class="bar-name">${r.label}</div>
      <div class="bar-track"><div class="bar-fill" style="width:${(r.prob*100).toFixed(1)}%"></div></div>
      <div class="bar-pct">${(r.prob*100).toFixed(1)}%</div>
    </div>`).join('');

  const log = document.getElementById('eventLog');
  const ts = new Date().toLocaleTimeString('vi-VN');
  const entry = document.createElement('div');
  entry.textContent = `[${ts}] ${sampleId} | ${res.model_key} -> ${res.top_caption.toUpperCase()} (${(res.active_prob*100).toFixed(0)}%, ${res.latency_ms.toFixed(1)}ms)`;
  log.prepend(entry);
}

function playFrames(b64Frames) {
  if (animTimer) clearInterval(animTimer);
  currentFrames = b64Frames;
  let i = 0;
  const img = document.getElementById('hudImg');
  img.src = 'data:image/jpeg;base64,' + currentFrames[0];
  animTimer = setInterval(() => {
    i = (i + 1) % currentFrames.length;
    img.src = 'data:image/jpeg;base64,' + currentFrames[i];
  }, 320);
}

async function runCurrentSample() {
  if (webcamOn) toggleWebcam();
  const sampleId = document.getElementById('sampleSel').value;
  const modelKey = document.getElementById('modelSel').value;
  const mp = document.getElementById('mpToggle').checked ? '1' : '0';
  if (!sampleId || !modelKey) return;
  const data = await (await fetch(`/api/infer_sample?sample_id=${encodeURIComponent(sampleId)}&model_key=${encodeURIComponent(modelKey)}&multi_person=${mp}`)).json();
  playFrames(data.hud_frames_b64);
  updateTelemetry(data.result, data.sample.label, sampleId);
}

async function compareAllModels() {
  const sampleId = document.getElementById('sampleSel').value;
  if (!sampleId) return;
  const data = await (await fetch(`/api/compare_sample?sample_id=${encodeURIComponent(sampleId)}`)).json();
  document.getElementById('compareBox').style.display = 'block';
  const gt = data.sample.label;
  document.getElementById('compareBody').innerHTML = data.results.map(r => {
    const ok = r.top_caption === gt;
    return `<tr>
      <td><b>${r.model_title}</b></td>
      <td>${r.params_m.toFixed(1)}M</td>
      <td class="${ok?'pill-ok':'pill-miss'}">${r.top_caption.toUpperCase()}</td>
      <td>${r.closed_top1}</td>
      <td>${(r.silence_prob*100).toFixed(0)}%</td>
      <td>${r.latency_ms.toFixed(1)} ms</td>
    </tr>`;
  }).join('');
}

async function uploadVideo() {
  const inp = document.getElementById('uploadInput');
  if (!inp.files.length) return alert('Hãy chọn một file video (.mp4/.avi/.mkv) trước.');
  const modelKey = document.getElementById('modelSel').value;
  const mp = document.getElementById('mpToggle').checked ? '1' : '0';
  const fd = new FormData();
  fd.append('file', inp.files[0]);
  const resp = await fetch(`/api/infer_upload?model_key=${encodeURIComponent(modelKey)}&multi_person=${mp}`, { method: 'POST', body: fd });
  const data = await resp.json();
  if (data.error) return alert(data.error);
  playFrames(data.hud_frames_b64);
  updateTelemetry(data.result, null, inp.files[0].name);
}

function showChapterToast(ch) {
  const box = document.getElementById('popupToast');
  box.style.display = 'block';
  document.getElementById('toastHead').textContent = `✓ POPUP TÓM TẮT ĐOẠN #${ch.chapter_id} [${ch.time_range} · ${ch.duration_sec}s] — ${ch.close_reason}`;
  document.getElementById('toastTitle').textContent = ch.title_vi;
  document.getElementById('toastSub').textContent = `EN: ${ch.summary_en} · Người: ${ch.people_min}–${ch.people_max}`;
}

async function chapterizeUpload() {
  const inp = document.getElementById('uploadInput');
  if (!inp.files.length) return alert('Hãy chọn một file video dài (.mp4/.mov/.avi) để phân cảnh & popup tóm tắt linh động ~15s.');
  const modelKey = document.getElementById('modelSel').value;
  const minS = document.getElementById('chMin').value || '6';
  const targetS = document.getElementById('chTarget').value || '15';
  const maxS = document.getElementById('chMax').value || '28';
  const fd = new FormData();
  fd.append('file', inp.files[0]);
  document.getElementById('chapterBox').style.display = 'block';
  document.getElementById('chapterList').innerHTML = '<div style="color:#79c0ff;font-size:13px">Đang phân tích luồng video nhân quả &amp; tóm tắt các cảnh linh động...</div>';
  const resp = await fetch(`/api/chapterize_upload?model_key=${encodeURIComponent(modelKey)}&min_sec=${minS}&target_sec=${targetS}&max_sec=${maxS}`, { method: 'POST', body: fd });
  const data = await resp.json();
  if (data.error) return alert(data.error);
  const chs = data.chapters || [];
  if (chs.length) showChapterToast(chs[chs.length - 1]);
  document.getElementById('chapterList').innerHTML = chs.map(c => `
    <div style="padding:9px 12px;margin:6px 0;background:#0d1117;border:1px solid #30363d;border-left:4px solid ${c.is_quiet ? '#8b949e' : '#2dd4bf'};border-radius:8px;cursor:pointer" onclick='showChapterToast(${JSON.stringify(c).replace(/'/g,"&#39;")})'>
      <div style="font-size:12px;color:#5eead4;font-weight:700">#${c.chapter_id} [${c.time_range}] · ${c.duration_sec}s · ${c.close_reason}</div>
      <div style="font-size:14px;font-weight:700;color:#ffffff;margin-top:2px">${c.title_vi}</div>
      <div style="font-size:12px;color:#94a3b8;margin-top:2px">EN: ${c.summary_en} · Người: ${c.people_min}–${c.people_max}</div>
    </div>`).join('');
}

function toggleWebcam() {
  webcamOn = !webcamOn;
  const btn = document.getElementById('camBtn');
  const img = document.getElementById('hudImg');
  if (webcamOn) {
    if (animTimer) clearInterval(animTimer);
    const modelKey = document.getElementById('modelSel').value;
    const mp = document.getElementById('mpToggle').checked ? '1' : '0';
    img.src = `/api/webcam_mjpeg?model_key=${encodeURIComponent(modelKey)}&multi_person=${mp}&t=${Date.now()}`;
    btn.textContent = 'Tắt Webcam';
  } else {
    img.src = '';
    btn.textContent = 'Bật Webcam Live';
    runCurrentSample();
  }
}

function toggleAutoPlay() {
  const btn = document.getElementById('autoBtn');
  if (autoPlayTimer) {
    clearInterval(autoPlayTimer);
    autoPlayTimer = null;
    btn.textContent = 'Tự động chạy Gallery';
  } else {
    autoPlayTimer = setInterval(() => stepSample(1), 3200);
    btn.textContent = 'Dừng Tự động';
  }
}

init();
</script>
</body>
</html>
"""


def create_fastapi_app(engine: RealtimeInferenceEngine):
    if FastAPI is None:
        raise ImportError("FastAPI is required for --mode web")

    app = FastAPI(title="PBL6 Online Video Captioning Real-Time Demo")

    def _encode_jpg_b64(bgr: np.ndarray) -> str:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return base64.b64encode(buf.tobytes()).decode("ascii")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTML_DASHBOARD

    @app.get("/api/info")
    def api_info():
        dev_name = torch.cuda.get_device_name(0) if engine.device == "cuda" else "CPU"
        return {
            "device": engine.device,
            "device_name": dev_name,
            "fp16": engine.use_fp16,
            "models": engine.available_models(),
            "sample_count": len(engine.gallery),
        }

    @app.get("/api/samples")
    def api_samples():
        return engine.gallery

    @app.get("/api/infer_sample")
    def api_infer_sample(
        sample_id: str = Query(...),
        model_key: str = Query(...),
        multi_person: int = Query(0),
    ):
        frames_u8, meta = engine.load_sample_frames(sample_id)
        res = engine.infer_frames(model_key, frames_u8, multi_person=bool(multi_person), reset_tracker=True)
        hud_b64 = [
            _encode_jpg_b64(
                render_hud_frame(
                    frames_u8[i],
                    res,
                    gt_label=meta["label"],
                    step_text=f"Frame {i+1}/{frames_u8.shape[0]} · {meta['domain'][:11]}",
                )
            )
            for i in range(frames_u8.shape[0])
        ]
        return {"sample": meta, "result": res, "hud_frames_b64": hud_b64}

    @app.get("/api/compare_sample")
    def api_compare_sample(sample_id: str = Query(...)):
        frames_u8, meta = engine.load_sample_frames(sample_id)
        results = [engine.infer_frames(k, frames_u8) for k in engine.specs.keys()]
        return {"sample": meta, "results": results}

    @app.post("/api/infer_upload")
    async def api_infer_upload(
        model_key: str = Query(...),
        multi_person: int = Query(0),
        file: UploadFile = File(...),
    ):
        suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = Path(tmp.name)
        try:
            cap = cv2.VideoCapture(str(tmp_path))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            frames = []
            if total >= engine.cfg.frames_per_segment:
                indices = set(np.linspace(0, total - 1, engine.cfg.frames_per_segment).round().astype(int).tolist())
                idx = 0
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    if idx in indices:
                        frames.append(letterbox_rgb_frame(bgr, 224))
                    idx += 1
            else:
                while True:
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    frames.append(letterbox_rgb_frame(bgr, 224))
            cap.release()
            if not frames:
                return JSONResponse({"error": "Không đọc được khung hình từ video tải lên."}, status_code=400)
            clip = np.stack(frames, axis=0)
            if clip.shape[0] != engine.cfg.frames_per_segment:
                pick = np.linspace(0, clip.shape[0] - 1, engine.cfg.frames_per_segment).round().astype(int)
                clip = clip[pick]
            res = engine.infer_frames(model_key, clip, multi_person=bool(multi_person), reset_tracker=True)
            hud_b64 = [
                _encode_jpg_b64(render_hud_frame(clip[i], res, gt_label=None, step_text=f"Upload {i+1}/8"))
                for i in range(clip.shape[0])
            ]
            return {"result": res, "hud_frames_b64": hud_b64}
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.post("/api/chapterize_upload")
    async def api_chapterize_upload(
        model_key: str = Query(...),
        min_sec: float = Query(6.0),
        target_sec: float = Query(15.0),
        max_sec: float = Query(28.0),
        file: UploadFile = File(...),
    ):
        from online_lvc.event_chapters import ChapterConfig, OnlineEventChapterizer

        suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = Path(tmp.name)
        try:
            cap = cv2.VideoCapture(str(tmp_path))
            src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
            step_f = max(1, int(round(src_fps / 2.0)))  # 2 Hz causal sampling (up to 120s max)
            max_frames = int(round(src_fps * 120.0))
            sampled: list[tuple[float, np.ndarray]] = []
            idx = 0
            while idx <= max_frames:
                ok, bgr = cap.read()
                if not ok:
                    break
                if idx % step_f == 0:
                    sampled.append((idx / src_fps, letterbox_rgb_frame(bgr, 224)))
                idx += 1
            cap.release()
            if len(sampled) < 8:
                return JSONResponse({"error": "Video quá ngắn (< 4 giây) để phân cảnh linh động."}, status_code=400)

            seg = OnlineEventChapterizer(
                ChapterConfig(min_sec=min_sec, target_sec=target_sec, max_sec=max_sec, step_sec=2.0)
            )
            stride = 4  # 2.0s stride at 2 Hz
            for s_i in range(0, len(sampled) - 8 + 1, stride):
                win = sampled[s_i : s_i + 8]
                clip = np.stack([f for _, f in win], axis=0)
                res = engine.infer_frames(model_key, clip, multi_person=True, reset_tracker=(s_i == 0))
                mp = res.get("multi_person") or {}
                obs = {
                    "t_sec": win[-1][0],
                    "people": int(mp.get("person_count", 0)),
                    "global_sentence": res["top_caption"],
                    "global_action": res["closed_top1"] if res.get("closed_probs") else ("silence" if res["is_silence"] else "walking"),
                    "cluster_details": [
                        {"ids": c["member_ids"], "int": c["is_interaction"], "act": c["caption"], "cap": c["caption"]}
                        for c in mp.get("clusters", [])
                    ],
                }
                seg.push(obs)
            seg.flush()
            return {"chapters": seg.completed, "total_sec": round(sampled[-1][0], 1)}
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.get("/api/webcam_mjpeg")
    def api_webcam_mjpeg(model_key: str = Query(...), multi_person: int = Query(0)):
        def _gen():
            cap = cv2.VideoCapture(0)
            buf: deque[np.ndarray] = deque(maxlen=engine.cfg.frames_per_segment)
            last_res: dict[str, Any] | None = None
            last_t = 0.0
            try:
                while cap.isOpened():
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    rgb224 = letterbox_rgb_frame(bgr, 224)
                    now = time.perf_counter()
                    if now - last_t >= 0.35 or len(buf) < engine.cfg.frames_per_segment:
                        buf.append(rgb224)
                        last_t = now
                        if len(buf) == engine.cfg.frames_per_segment:
                            last_res = engine.infer_frames(
                                model_key,
                                np.stack(list(buf), axis=0),
                                multi_person=bool(multi_person),
                                reset_tracker=False,
                            )
                    frame_out = (
                        render_hud_frame(rgb224, last_res, step_text="LIVE WEBCAM")
                        if last_res is not None
                        else bgr
                    )
                    ok_enc, jpg = cv2.imencode(".jpg", frame_out, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                    if ok_enc:
                        yield (
                            b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                            + jpg.tobytes()
                            + b"\r\n"
                        )
                    time.sleep(0.04)
            finally:
                cap.release()

        return StreamingResponse(_gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    return app


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PBL6 Real-Time Online Video Captioning Demo")
    parser.add_argument("--mode", choices=["web", "export-mp4", "opencv"], default="web")
    parser.add_argument("--model", type=str, default="auto", help="Model key or 'auto' for best available.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--source", type=str, default="0", help="Webcam index or video path for opencv/export-mp4.")
    parser.add_argument("--showcase-reel", action="store_true", help="Export curated CCTV + Val showcase reel.")
    parser.add_argument("--multi-person", action="store_true", help="Enable Multi-Person Tracking & Grouping.")
    parser.add_argument("--out", type=str, default="output/pbl6_final_comparison/demo_showcase.mp4")
    parser.add_argument("--no-fp16", action="store_true", help="Disable CUDA FP16 autocast.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    engine = RealtimeInferenceEngine(use_fp16=not args.no_fp16)
    if not engine.specs:
        raise RuntimeError("No trained PBL6 checkpoints found under output/.")
    model_key = next(iter(engine.specs.keys())) if args.model == "auto" else args.model

    if args.mode == "export-mp4":
        summary = export_mp4_demo(
            engine,
            model_key=model_key,
            out_path=(PROJECT / args.out).resolve(),
            source_video=None if args.showcase_reel else args.source,
            showcase_reel=args.showcase_reel,
            multi_person=args.multi_person,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    elif args.mode == "opencv":
        run_opencv_live(engine, model_key=model_key, source=args.source, multi_person=args.multi_person)
    else:
        import uvicorn

        app = create_fastapi_app(engine)
        print(
            f"[PBL6 DEMO] Starting Web Dashboard at http://{args.host}:{args.port} "
            f"(default model={model_key}, device={engine.device}, available={list(engine.specs.keys())})",
            flush=True,
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
