"""Phase 1 (Kaggle 2x T4, 0 CU): Extract 1080p MEVA Train `hands_empty` Tubes + Label via `Qwen/Qwen3-VL-8B-Instruct`.

Two-phase single-session runner:
  - Phase 1 (2x T4 parallel, ~15-20 min):
      Downloads selected `split == "train"` 1080p MEVA videos from public Kitware AWS S3 (`mevadata-public-01`),
      immediately deletes each `.avi` after extracting:
        * `tight_cls` [N, 8, 1024] fp16 (CLIP ViT-L/14)
        * `ctx_cls`   [N, 8, 1024] fp16 (2.5x local context CLIP ViT-L/14)
        * `pose_raw`  [N, 8, 51]   fp16 (Apache-2.0 ViTPose+ Small COCO-17)
        * `traj`      [N, 8, 8]    fp32 + `coco_nearby` (Apache-2.0 D-FINE-M)
        * `448x448` 2x2 chronological storyboard JPEGs in `/tmp`
  - Phase 2 (`Qwen/Qwen3-VL-8B-Instruct` FP16 across 2x T4 via `device_map="auto"`, ~1.5-2.0 hr):
      * Step 2A (MANDATORY): Benchmarks exact end-to-end throughput on the first `200` tubes
        -> saves `THROUGHPUT_200_BENCHMARK_8B.json` (`tubes/hr`, `parse_ok_rate`, `small_obj_rate`, `hands_empty_rate`).
      * Step 2B: Labels all remaining extracted tubes with anti-hallucination zero-example prompt v4
        (explicitly tracking `hands_empty: true|false|unclear`), flushing every batch so budget-bounded runs
        never lose progress.
      * Saves `meva_v4_features.npz`, `meva_v4_manifest.jsonl`, `vlm_v4_8b_silver_raw.jsonl`, and
        `N4_V4_KAGGLE_SUMMARY.json` to `/kaggle/working`.

Standard library only at import time.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

INPUT = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
WORK = Path("/kaggle/tmp") if Path("/kaggle/tmp").is_dir() else Path("/tmp/pbl6_n4_v4")

S3_BASE = "https://mevadata-public-01.s3.amazonaws.com"
TEACHER_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
TEACHER_LICENSE = "Apache-2.0"
BENCHMARK_N = 200
MAX_MINUTES = 520

SYSTEM_PROMPT_V4 = (
    "You are an objective, evidence-grounded, privacy-preserving CCTV surveillance annotator. "
    "Return ONLY one compact JSON object with keys: caption, clarity, hands_empty, objects, clothing."
)

USER_PROMPT_V4 = (
    "This 2x2 grid shows 4 chronological frames (1 to 4) from a 1080p fixed surveillance camera. "
    "Focus ONLY on the person inside the green box. "
    "Nearby detector hints (may be incomplete): {coco_hint}. "
    "Write ONE natural, varied, concise English sentence (8-22 words) starting with 'A person' "
    "describing ONLY their clearly visible posture, movement, clothing color/type, and nearby structure or furniture. "
    "STRICT ANTI-HALLUCINATION & PRIVACY RULES: "
    "(1) NEVER mention gender (man, woman, male, female, boy, girl), age, race, ethnicity, or identity. "
    "(2) Default assumption is EMPTY HANDS. Set hands_empty to true unless you unmistakably see an object being "
    "held or carried by this specific person. NEVER guess small objects (phone, cup, bottle, book, handbag, pen, laptop). "
    "(3) Describe ONLY the person inside the green box; ignore clothing colors or items belonging to neighboring people. "
    "(4) If the person is too blurry, tiny, or occluded to see their action, set clarity to 'unclear' "
    "and caption to 'A person is visible, activity unclear.' "
    "Return ONLY valid JSON: "
    '{{"caption": "...", "clarity": "high|medium|unclear", "hands_empty": true, "objects": [], "clothing": "..."}}'
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def find_file(root: Path, name: str) -> Path | None:
    for dp, _dns, fns in os.walk(root, followlinks=True):
        if name in fns:
            return Path(dp) / name
    return None


def gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False).stdout
        return max(1, sum(1 for line in out.splitlines() if line.startswith("GPU ")))
    except FileNotFoundError:
        return 1


def ensure_deps() -> None:
    need = []
    try:
        from transformers import (  # noqa: F401
            DFineForObjectDetection,
            VitPoseForPoseEstimation,
        )
        from transformers.models.qwen3_vl import (
            Qwen3VLForConditionalGeneration,  # noqa: F401
        )
    except ImportError:
        need.extend(["transformers>=4.57.0", "accelerate", "qwen-vl-utils"])
    if need:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *need], check=True)


def download_s3_video(s3_key: str, dst: Path, retries: int = 3) -> bool:
    url = f"{S3_BASE}/{s3_key.lstrip('/')}"
    for attempt in range(retries):
        try:
            tmp = dst.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            if tmp.stat().st_size > 10000:
                os.replace(tmp, dst)
                return True
        except Exception as exc:  # noqa: BLE001
            log(f"[DL-RETRY {attempt+1}/{retries}] {s3_key}: {exc}")
            time.sleep(2.0 * (attempt + 1))
    return False


def parse_teacher_json(raw_text: str) -> dict[str, Any]:
    txt = raw_text.strip()
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("caption"), str):
                cl = str(obj.get("clarity", "medium")).lower().strip()
                if cl not in ("high", "medium", "unclear"):
                    cl = "unclear" if "unclear" in obj["caption"].lower() else "medium"
                objs = obj.get("objects", [])
                if not isinstance(objs, list):
                    objs = []
                he = obj.get("hands_empty", len(objs) == 0)
                if isinstance(he, str):
                    he_val: bool | str = he.lower() in ("true", "yes")
                else:
                    he_val = bool(he)
                return {
                    "caption": " ".join(obj["caption"].split()).strip(),
                    "clarity": cl,
                    "hands_empty": he_val,
                    "objects": [str(x).lower().strip() for x in objs if str(x).strip()][:6],
                    "clothing": str(obj.get("clothing", "unknown")).lower().strip()[:40],
                    "parse_ok": True,
                }
        except json.JSONDecodeError:
            pass
    clean = " ".join(re.sub(r"```(?:json)?|```", "", txt).split()).strip()
    return {
        "caption": clean[:180] if clean else "A person is visible, activity unclear.",
        "clarity": "unclear" if (not clean or "unclear" in clean.lower()) else "medium",
        "hands_empty": True,
        "objects": [],
        "clothing": "unknown",
        "parse_ok": False,
    }


def extract_shard_worker(shard: int, num_shards: int, cand_gz: Path, code_dir: Path, strips_dir: Path, out_prefix: Path) -> int:
    sys.path.insert(0, str(code_dir))
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F

    from online_lvc_pt.infra.clip_encoder import (
        CLIP_MEAN,
        CLIP_STD,
        FrozenClipImageEncoder,
    )
    from online_lvc_pt.infra.clip_encoder import INPUT_SIZE as CLIP_SIZE
    from online_lvc_pt.infra.detector_dfine import FrozenDFinePersonDetector
    from online_lvc_pt.infra.pose_vitpose import (
        IMAGENET_MEAN,
        IMAGENET_STD,
        FrozenViTPoseEstimator,
        preprocess_pose_crop_gpu,
    )
    from online_lvc_pt.infra.tracker_causal import zone_from_box
    from online_lvc_pt.meva_crops import (
        DEFAULT_PAD_RATIO,
        box_iou,
        square_padded_box,
        trajectory_features,
    )

    ctx_pad = 1.5
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    clip_enc = FrozenClipImageEncoder.from_pretrained(device=device, dtype=dtype, verify=True)
    detector = FrozenDFinePersonDetector.from_pretrained(device=device, dtype=dtype, verify=True)
    pose_est = FrozenViTPoseEstimator.from_pretrained(device=device, dtype=dtype, verify=True)

    c_mean = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    c_std = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    p_mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    p_std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    def _crop_clip(fr_t: torch.Tensor, box: tuple[int, int, int, int]) -> torch.Tensor:
        x1, y1, x2, y2 = box
        crop = fr_t[:, :, y1:y2, x1:x2]
        h, w = crop.shape[-2:]
        sc = CLIP_SIZE / min(h, w)
        nh, nw = max(CLIP_SIZE, round(h * sc)), max(CLIP_SIZE, round(w * sc))
        res = F.interpolate(crop, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
        top, left = (nh - CLIP_SIZE) // 2, (nw - CLIP_SIZE) // 2
        return (res[:, :, top : top + CLIP_SIZE, left : left + CLIP_SIZE] - c_mean) / c_std

    def _render_strip(frames_rgb: list[np.ndarray], boxes: list[list[float]], tile: int = 224) -> bytes:
        tiles = []
        for k, pi in enumerate((0, 2, 5, 7)):
            rgb, box = frames_rgb[pi], boxes[pi]
            hh, ww = rgb.shape[:2]
            cx1, cy1, cx2, cy2 = square_padded_box(box, ww, hh, pad_ratio=ctx_pad)
            crop = rgb[cy1:cy2, cx1:cx2]
            ch, cw = max(1, crop.shape[0]), max(1, crop.shape[1])
            im = cv2.resize(crop, (tile, tile), interpolation=cv2.INTER_AREA)
            sx, sy = tile / float(cw), tile / float(ch)
            tx1 = max(0, min(tile - 1, round((box[0] - cx1) * sx)))
            ty1 = max(0, min(tile - 1, round((box[1] - cy1) * sy)))
            tx2 = max(1, min(tile - 1, round((box[2] - cx1) * sx)))
            ty2 = max(1, min(tile - 1, round((box[3] - cy1) * sy)))
            bgr = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
            cv2.rectangle(bgr, (tx1, ty1), (tx2, ty2), (40, 235, 70), 2)
            cv2.rectangle(bgr, (4, 4), (28, 26), (15, 15, 15), -1)
            cv2.putText(bgr, str(k + 1), (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(bgr)
        grid = np.concatenate([np.concatenate([tiles[0], tiles[1]], axis=1), np.concatenate([tiles[2], tiles[3]], axis=1)], axis=0)
        ok_j, buf_j = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        return buf_j.tobytes() if ok_j else b""

    if cand_gz.suffix == ".gz":
        with gzip.open(cand_gz, "rt", encoding="utf-8") as fh:
            all_vids = json.load(fh)["videos"]
    else:
        all_vids = json.loads(cand_gz.read_text(encoding="utf-8"))["videos"]
    my_vids = all_vids[shard::num_shards]
    strips_dir.mkdir(parents=True, exist_ok=True)
    tmp_dl = WORK / f"dl_s{shard}"
    tmp_dl.mkdir(parents=True, exist_ok=True)

    tight_l, ctx_l, pose_l, traj_l, manifest_l = [], [], [], [], []
    t0 = time.monotonic()
    for vi, v in enumerate(my_vids, start=1):
        vid_path = tmp_dl / f"{v['video_id']}.avi"
        if not download_s3_video(v["s3_key"], vid_path):
            continue
        try:
            needed_frames = sorted({fi for e in v["events"] for fi in e["frame_indices"]})
            need_set = set(needed_frames)
            max_fi = needed_frames[-1]
            cap = cv2.VideoCapture(str(vid_path))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            frame_rgb: dict[int, np.ndarray] = {}
            cur_i = 0
            while cur_i <= max_fi:
                ok = cap.grab()
                if not ok:
                    break
                if cur_i in need_set:
                    okr, bgr = cap.retrieve()
                    if okr and bgr is not None:
                        frame_rgb[cur_i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                cur_i += 1
            cap.release()

            # Run D-FINE once per unique needed frame for nearby COCO objects & box verification
            det_by_fi: dict[int, dict[str, Any]] = {}
            f_keys = sorted(frame_rgb.keys())
            for s in range(0, len(f_keys), 16):
                batch_k = f_keys[s : s + 16]
                batch_arr = np.stack([frame_rgb[k] for k in batch_k], axis=0)
                dets = detector.detect_persons_and_objects(batch_arr)
                for k, d in zip(batch_k, dets, strict=True):
                    det_by_fi[k] = d

            for e in v["events"]:
                fidx = e["frame_indices"]
                if not all(fi in frame_rgb for fi in fidx):
                    continue
                frames_8 = [frame_rgb[fi] for fi in fidx]
                h0, w0 = frames_8[0].shape[:2]
                boxes_8 = e["gt_frame_boxes"]

                # Refine each box with matching D-FINE person detection if IoU >= 0.35 (matches live detector distribution!)
                ref_boxes: list[list[float]] = []
                coco_cnt: Counter[str] = Counter()
                for fi, gb in zip(fidx, boxes_8, strict=True):
                    det = det_by_fi[fi]
                    best_b = gb
                    best_ov = 0.35
                    for pb in det["person_boxes"]:
                        ov = box_iou(gb, pb)
                        if ov > best_ov:
                            best_ov = ov
                            best_b = [float(z) for z in pb]
                    ref_boxes.append(best_b)
                    px1, py1, px2, py2 = best_b
                    pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
                    ph = max(20.0, py2 - py1, px2 - px1)
                    for ob, ol, osc in zip(det["object_boxes"], det["object_labels"], det["object_scores"]):
                        if float(osc) < 0.30:
                            continue
                        ocx, ocy = 0.5 * (float(ob[0]) + float(ob[2])), 0.5 * (float(ob[1]) + float(ob[3]))
                        if float(np.hypot(ocx - pcx, ocy - pcy)) / ph <= 1.6 or box_iou(best_b, ob) > 0.02:
                            coco_cnt[str(ol)] += 1

                # Encode 8 tight + 8 ctx CLIP + 8 ViTPose
                t_seq, c_seq, p_seq = [], [], []
                with torch.no_grad():
                    for rgb, b in zip(frames_8, ref_boxes, strict=True):
                        fr_t = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
                        pix = torch.cat(
                            [
                                _crop_clip(fr_t, square_padded_box(b, w0, h0, DEFAULT_PAD_RATIO)),
                                _crop_clip(fr_t, square_padded_box(b, w0, h0, ctx_pad)),
                            ],
                            dim=0,
                        )
                        enc = clip_enc.encode(pix)["cls"].to(torch.float16).cpu().numpy()
                        pp = pose_est.encode_crops(preprocess_pose_crop_gpu(fr_t, b, p_mean, p_std).to(dtype=dtype)).to(torch.float16).cpu().numpy()[0]
                        t_seq.append(enc[0])
                        c_seq.append(enc[1])
                        p_seq.append(pp)

                jpg = _render_strip(frames_8, ref_boxes, tile=224)
                if not jpg:
                    continue
                tid = e["tube_id"]
                (strips_dir / f"{tid}.jpg").write_bytes(jpg)
                tr_feat = trajectory_features(ref_boxes, w0, h0).astype(np.float32)
                tight_l.append(np.stack(t_seq, axis=0))
                ctx_l.append(np.stack(c_seq, axis=0))
                pose_l.append(np.stack(p_seq, axis=0))
                traj_l.append(tr_feat)
                mid_b = ref_boxes[4]
                manifest_l.append(
                    {
                        "tube_id": tid,
                        "domain": "meva_train_hands_empty",
                        "split": v["n4_split"],
                        "session_key": v["camera"],
                        "video_id": v["video_id"],
                        "camera": v["camera"],
                        "meva_gt_label": e["meva_label"],
                        "median_h_px": e["median_h_px"],
                        "zone": zone_from_box(mid_b, w0, h0),
                        "coco_nearby": [k for k, _ in coco_cnt.most_common(6)],
                        "mean_speed": round(float(np.mean(np.hypot(tr_feat[1:, 4], tr_feat[1:, 5]))), 4),
                        "duration_sec": round((fidx[-1] - fidx[0]) / max(1.0, fps), 2),
                    }
                )
        finally:
            if vid_path.exists():
                vid_path.unlink()
        if vi % 10 == 0 or vi == len(my_vids):
            log(f"[EXT s{shard}] {vi}/{len(my_vids)} vids | tubes={len(manifest_l)} | {(time.monotonic()-t0)/60:.1f}m")

    np.savez(
        out_prefix.with_suffix(".npz"),
        tight_cls=np.stack(tight_l, axis=0) if tight_l else np.zeros((0, 8, 1024), dtype=np.float16),
        ctx_cls=np.stack(ctx_l, axis=0) if ctx_l else np.zeros((0, 8, 1024), dtype=np.float16),
        pose_raw=np.stack(pose_l, axis=0) if pose_l else np.zeros((0, 8, 51), dtype=np.float16),
        traj=np.stack(traj_l, axis=0) if traj_l else np.zeros((0, 8, 8), dtype=np.float32),
    )
    out_prefix.with_suffix(".jsonl").write_text("\n".join(json.dumps(r) for r in manifest_l) + "\n", encoding="utf-8")
    return 0


def run_qwen8b_teacher(manifest_rows: list[dict[str, Any]], strips_dir: Path, out_jsonl: Path, bench_json: Path, max_minutes: float) -> dict[str, Any]:
    """Run `Qwen/Qwen3-VL-8B-Instruct` FP16 across 2x T4 (`device_map='auto'`), benchmarking first 200 tubes."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from transformers.models.qwen3_vl import Qwen3VLForConditionalGeneration

    log(f"[TEACHER-8B] Loading {TEACHER_MODEL} FP16 across 2x T4 (device_map='auto')...")
    t_load = time.monotonic()
    processor = AutoProcessor.from_pretrained(TEACHER_MODEL)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    max_mem = {i: "13GiB" for i in range(torch.cuda.device_count())}
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        TEACHER_MODEL,
        torch_dtype=torch.float16,
        device_map="auto",
        max_memory=max_mem,
    ).eval()
    log(f"[TEACHER-8B] Loaded in {time.monotonic() - t_load:.1f}s | device_map GPUs={torch.cuda.device_count()}")

    small_objs = ("handbag", "phone", "cup", "pen", "book", "laptop", "bottle")
    t0 = time.monotonic()
    batch_size = 6
    done_n = 0
    bench_saved = False
    bench_stats: dict[str, Any] = {}
    parse_ok_n = 0
    hands_empty_n = 0
    small_obj_n = 0

    with out_jsonl.open("w", encoding="utf-8") as fh:
        for s in range(0, len(manifest_rows), batch_size):
            if (time.monotonic() - t0) / 60.0 >= max_minutes:
                log(f"[TEACHER-8B] Hit time budget {max_minutes}m at {done_n}/{len(manifest_rows)}")
                break
            chunk = manifest_rows[s : s + batch_size]
            imgs, texts = [], []
            for r in chunk:
                im = Image.open(strips_dir / f"{r['tube_id']}.jpg").convert("RGB")
                imgs.append(im)
                hint = ", ".join(r.get("coco_nearby", [])) or "none"
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT_V4},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": im},
                            {"type": "text", "text": USER_PROMPT_V4.format(coco_hint=hint)},
                        ],
                    },
                ]
                texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

            inputs = processor(text=texts, images=imgs, padding=True, return_tensors="pt")
            first_dev = next(model.parameters()).device
            inputs = {k: v.to(first_dev) if hasattr(v, "to") else v for k, v in inputs.items()}
            with torch.no_grad():
                gen = model.generate(
                    **inputs,
                    max_new_tokens=96,
                    do_sample=False,
                    pad_token_id=processor.tokenizer.pad_token_id,
                )
            prompt_len = int(inputs["input_ids"].shape[1])
            decoded = processor.batch_decode(gen[:, prompt_len:], skip_special_tokens=True)

            for r, raw in zip(chunk, decoded, strict=True):
                parsed = parse_teacher_json(raw)
                rec = {
                    "tube_id": r["tube_id"],
                    "teacher_model": TEACHER_MODEL,
                    **parsed,
                }
                fh.write(json.dumps(rec) + "\n")
                done_n += 1
                if parsed["parse_ok"]:
                    parse_ok_n += 1
                if parsed["hands_empty"] is True:
                    hands_empty_n += 1
                low = parsed["caption"].lower()
                if any(re.search(rf"\b{w}s?\b", low) for w in small_objs):
                    small_obj_n += 1
            fh.flush()

            if not bench_saved and done_n >= min(BENCHMARK_N, len(manifest_rows)):
                el_b = max(1.0, time.monotonic() - t0)
                bench_stats = {
                    "teacher_model": TEACHER_MODEL,
                    "hardware": f"Kaggle {torch.cuda.device_count()}x T4 (FP16 device_map=auto, 0 CU)",
                    "benchmark_samples": done_n,
                    "elapsed_sec": round(el_b, 2),
                    "tubes_per_hour": round(3600.0 * done_n / el_b, 1),
                    "parse_ok_pct": round(100.0 * parse_ok_n / max(1, done_n), 2),
                    "hands_empty_pct": round(100.0 * hands_empty_n / max(1, done_n), 2),
                    "small_obj_mention_pct": round(100.0 * small_obj_n / max(1, done_n), 2),
                }
                bench_json.write_text(json.dumps(bench_stats, indent=2), encoding="utf-8")
                bench_saved = True
                log(f"[TEACHER-8B 200-TUBE BENCHMARK] {json.dumps(bench_stats)}")

            if done_n % 120 < batch_size or done_n == len(manifest_rows):
                el_m = (time.monotonic() - t0) / 60.0
                rate = 60.0 * done_n / max(0.05, el_m)
                log(f"[TEACHER-8B] {done_n}/{len(manifest_rows)} | {rate:.0f} tubes/hr | hands_empty={100*hands_empty_n/max(1,done_n):.1f}% | small_obj={100*small_obj_n/max(1,done_n):.1f}%")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    el_tot = max(1.0, time.monotonic() - t0)
    return {
        "teacher_model": TEACHER_MODEL,
        "total_labeled": done_n,
        "elapsed_min": round(el_tot / 60.0, 2),
        "effective_tubes_per_hour": round(3600.0 * done_n / el_tot, 1),
        "parse_ok_pct": round(100.0 * parse_ok_n / max(1, done_n), 2),
        "hands_empty_pct": round(100.0 * hands_empty_n / max(1, done_n), 2),
        "small_obj_mention_pct": round(100.0 * small_obj_n / max(1, done_n), 2),
        "benchmark_200": bench_stats,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract-shard", type=int, default=-1)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--cand-gz", type=Path, default=None)
    ap.add_argument("--code-dir", type=Path, default=None)
    ap.add_argument("--strips-dir", type=Path, default=WORK / "strips")
    ap.add_argument("--out-prefix", type=Path, default=None)
    args = ap.parse_args()

    ensure_deps()
    if args.extract_shard >= 0:
        assert args.cand_gz and args.code_dir and args.out_prefix
        return extract_shard_worker(args.extract_shard, args.num_shards, args.cand_gz, args.code_dir, args.strips_dir, args.out_prefix)

    t_all = time.monotonic()
    # Unpack any .tar files if Kaggle mounted raw tars under /kaggle/input/pbl6-n4-v4-code
    import tarfile
    unpack_dir = WORK / "input_unpacked"
    unpack_dir.mkdir(parents=True, exist_ok=True)
    for tp in sorted(INPUT.rglob("*.tar")):
        try:
            with tarfile.open(tp, "r") as tf:
                tf.extractall(unpack_dir)
        except Exception as exc:  # noqa: BLE001
            log(f"[WARN] Could not untar {tp}: {exc}")

    cand_gz = (
        find_file(INPUT, "meva_v4_candidates.json.gz")
        or find_file(INPUT, "meva_v4_candidates.json")
        or find_file(unpack_dir, "meva_v4_candidates.json.gz")
        or find_file(unpack_dir, "meva_v4_candidates.json")
    )
    marker = find_file(INPUT, "clip_encoder.py") or find_file(unpack_dir, "clip_encoder.py")
    if cand_gz is None or marker is None:
        listing = [str(p) for p in list(INPUT.rglob("*"))[:40]]
        raise FileNotFoundError(f"Missing meva_v4_candidates or clip_encoder.py | input_sample={listing}")
    code_root = marker.parents[2]
    strips_dir = WORK / "strips"
    WORK.mkdir(parents=True, exist_ok=True)

    # Phase 1: 2x T4 parallel tube extraction
    n_gpu = gpu_count()
    log(f"[N4-V4] Phase 1: Extracting crisp 1080p MEVA Train hands_empty tubes on {n_gpu}x T4...")
    procs = []
    prefixes = []
    for s in range(n_gpu):
        pref = WORK / f"meva_v4_s{s}"
        prefixes.append(pref)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(s)}
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--extract-shard",
            str(s),
            "--num-shards",
            str(n_gpu),
            "--cand-gz",
            str(cand_gz),
            "--code-dir",
            str(code_root),
            "--strips-dir",
            str(strips_dir),
            "--out-prefix",
            str(pref),
        ]
        procs.append(subprocess.Popen(cmd, env=env))
    rcs = [p.wait() for p in procs]
    if any(rc != 0 for rc in rcs):
        raise RuntimeError(f"Extraction shard failed: rcs={rcs}")

    import numpy as np

    all_rows, t_l, c_l, p_l, tr_l = [], [], [], [], []
    for pref in prefixes:
        rows = [json.loads(ln) for ln in pref.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        with np.load(pref.with_suffix(".npz"), allow_pickle=False) as d:
            if len(rows) > 0:
                t_l.append(d["tight_cls"])
                c_l.append(d["ctx_cls"])
                p_l.append(d["pose_raw"])
                tr_l.append(d["traj"])
                all_rows.extend(rows)

    for idx, r in enumerate(all_rows):
        r["meva_v4_index"] = idx
    np.savez(
        WORKING / "meva_v4_features.npz",
        tight_cls=np.concatenate(t_l, axis=0),
        ctx_cls=np.concatenate(c_l, axis=0),
        pose_raw=np.concatenate(p_l, axis=0),
        traj=np.concatenate(tr_l, axis=0),
    )
    (WORKING / "meva_v4_manifest.jsonl").write_text("\n".join(json.dumps(r) for r in all_rows) + "\n", encoding="utf-8")
    ext_min = round((time.monotonic() - t_all) / 60.0, 2)
    log(f"[N4-V4] Phase 1 DONE: {len(all_rows)} crisp 1080p MEVA tubes in {ext_min}m")

    # Phase 2: Qwen3-VL-8B-Instruct FP16 across 2x T4 (with 200-tube throughput benchmark first)
    rem_min = max(60.0, MAX_MINUTES - ext_min)
    t_info = run_qwen8b_teacher(
        all_rows,
        strips_dir,
        WORKING / "vlm_v4_8b_silver_raw.jsonl",
        WORKING / "THROUGHPUT_200_BENCHMARK_8B.json",
        max_minutes=rem_min,
    )
    summary = {
        "extracted_tubes": len(all_rows),
        "extract_min": ext_min,
        "teacher": t_info,
        "total_elapsed_min": round((time.monotonic() - t_all) / 60.0, 2),
    }
    (WORKING / "N4_V4_KAGGLE_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"[N4-V4 ALL DONE] {json.dumps(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
