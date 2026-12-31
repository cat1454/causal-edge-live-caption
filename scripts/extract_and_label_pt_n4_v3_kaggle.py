"""Kaggle 2x T4 2-Phase Runner for Chặng 3 N4 v3 (`Charades-STA` verified single-person + balanced local leak-free).

Inputs attached on Kaggle:
  - `chrysostomoskoumides/charades-sta` (`Charades_v1_480` `.mp4` videos)
  - `pipilegend/pbl6-n4-v2-strips` (local leak-free N4 v2 storyboards & manifest; 0 Trịnh Café, 0 place_F)
  - `pipilegend/pbl6-n4-v3-code` (online_lvc_pt + scripts + `charades_candidates.json.gz` + `local_balanced_ids.json`)

Phase 1 (2x T4 parallel, ~30-40 min):
  - Extracts up to `7,000` strictly verified single-person (`max_persons_per_frame <= 1`, >=6/8 valid frames)
    8-frame tubes from Charades-STA train videos (strictly 85/15 video-disjoint; Charades test untouched).
  - Computes `tight_cls` [8,1024], `ctx_cls` [8,1024], `pose_raw` [8,51] (Apache-2.0 ViTPose+ Small),
    `traj` [8,8], `coco_nearby`, kinematics, and `448x448` 2x2 storyboards in `/tmp`.

Phase 2 (2x T4 parallel, ~60-75 min):
  - Runs 2 parallel `Qwen/Qwen3-VL-4B-Instruct` FP16 replicas (~6,800 samp/hr) with a FIXED
    zero-example-sentence anti-hallucination prompt (eliminating v2's "with hands on surface" parroting)
    over BOTH all verified Charades tubes AND all 1,373 balanced local leak-free tubes.

Standard library only at import time.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Self

INPUT = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
WORK = Path("/kaggle/tmp") if Path("/kaggle/tmp").is_dir() else Path("/tmp/pbl6_n4_v3")
TEACHER_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
TEACHER_REV = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
TEACHER_LICENSE = "Apache-2.0"

# Fixed anti-hallucination prompt WITHOUT literal example sentences (prevents stock phrase parroting)
SYSTEM_PROMPT_V3 = (
    "You are an objective, evidence-grounded, privacy-preserving video annotator. "
    "Return ONLY one compact JSON object with keys: caption, clarity, objects, clothing."
)

USER_PROMPT_V3 = (
    "This 2x2 grid shows 4 chronological frames (1 to 4) of an indoor or surveillance video. "
    "Focus ONLY on the person inside the green box. "
    "Nearby detector hints (may be incomplete): {coco_hint}. "
    "Write ONE natural, varied, concise English sentence (8-22 words) starting with 'A person' "
    "describing ONLY their clearly visible posture, body movement or action, clothing color/type, and nearby furniture or area. "
    "STRICT RULES: "
    "(1) NEVER mention gender (man, woman, male, female, boy, girl), age, race, ethnicity, or identity. "
    "(2) ONLY name a small object (phone, cup, handbag, pen, book, laptop, bottle, remote, pillow, towel, utensil) "
    "if it is unmistakably visible in the person's hand or directly interacted with. If no object is clearly visible, "
    "omit objects and describe the visible body posture and movement naturally in your own varied words. "
    "(3) If the person is too blurry, tiny, or occluded to see what they are doing, set clarity to 'unclear' "
    "and caption to 'A person is visible, activity unclear.' "
    "Return ONLY valid JSON: "
    '{{"caption": "...", "clarity": "high|medium|unclear", "objects": ["..."], "clothing": "..."}}'
)


def find_file(root: Path, name: str) -> Path | None:
    for dp, _dns, fns in os.walk(root, followlinks=True):
        if name in fns:
            return Path(dp) / name
    return None


def find_strips_source(root: Path) -> Path | None:
    z = find_file(root, "vlm_strips_v2.zip")
    if z is not None:
        return z
    for dp, dns, _fns in os.walk(root, followlinks=True):
        if "strips" in dns:
            return Path(dp)
    return None


class LocalImageStore:
    def __init__(self, zip_or_dir: Path) -> None:
        self._path = zip_or_dir
        self._zf = zipfile.ZipFile(zip_or_dir, "r") if zip_or_dir.is_file() else None

    def read(self, rel_name: str) -> bytes:
        if self._zf is not None:
            return self._zf.read(rel_name)
        p = self._path / rel_name
        if p.exists():
            return p.read_bytes()
        p2 = self._path / Path(rel_name).name
        if p2.exists():
            return p2.read_bytes()
        raise FileNotFoundError(f"Missing strip {rel_name} under {self._path}")

    def close(self) -> None:
        if self._zf is not None:
            self._zf.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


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
                return {
                    "caption": " ".join(obj["caption"].split()).strip(),
                    "clarity": cl,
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
        "objects": [],
        "clothing": "unknown",
        "parse_ok": False,
    }


def index_charades_videos(root: Path) -> dict[str, Path]:
    mp4s: dict[str, Path] = {}
    for dp, _dns, fns in os.walk(root, followlinks=True):
        if "charades" not in dp.lower():
            continue
        for fn in fns:
            if fn.endswith(".mp4"):
                mp4s[fn[:-4]] = Path(dp) / fn
    return mp4s


def run_phase1_extract(
    shard: int,
    num_shards: int,
    cands_path: Path,
    strips_out_dir: Path,
    shard_npz: Path,
    shard_jsonl: Path,
    target_per_shard: int,
    max_minutes: float,
) -> int:
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F

    from online_lvc_pt.infra.clip_encoder import (
        CLIP_MEAN,
        CLIP_STD,
        FrozenClipImageEncoder,
    )
    from online_lvc_pt.infra.clip_encoder import (
        INPUT_SIZE as CLIP_SIZE,
    )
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

    ctx_pad_ratio = 1.5

    def _preprocess_crop_gpu(
        frame_chw_01: torch.Tensor, box: tuple[int, int, int, int], mean: torch.Tensor, std: torch.Tensor
    ) -> torch.Tensor:
        x1, y1, x2, y2 = box
        crop = frame_chw_01[:, :, y1:y2, x1:x2]
        h, w = crop.shape[-2:]
        scale = CLIP_SIZE / min(h, w)
        nh, nw = max(CLIP_SIZE, round(h * scale)), max(CLIP_SIZE, round(w * scale))
        resized = F.interpolate(crop, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
        top, left = (nh - CLIP_SIZE) // 2, (nw - CLIP_SIZE) // 2
        return (resized[:, :, top : top + CLIP_SIZE, left : left + CLIP_SIZE] - mean) / std

    def nearby_coco_objects(person_box: list[float], det_out: dict[str, Any]) -> list[str]:
        px1, py1, px2, py2 = person_box
        pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
        ph = max(20.0, py2 - py1, px2 - px1)
        hits: list[str] = []
        for ob, ol, osc in zip(det_out["object_boxes"], det_out["object_labels"], det_out["object_scores"]):
            if float(osc) < 0.30:
                continue
            ocx, ocy = 0.5 * (float(ob[0]) + float(ob[2])), 0.5 * (float(ob[1]) + float(ob[3]))
            if float(np.hypot(ocx - pcx, ocy - pcy)) / ph <= 1.6 or box_iou(person_box, ob) > 0.02:
                hits.append(str(ol))
        return hits

    def render_tube_storyboard_jpg(frames_rgb_in: list[np.ndarray], boxes_in: list[list[float]], tile_size: int = 224) -> bytes:
        tiles = []
        for k, pi in enumerate((0, 2, 5, 7)):
            rgb, box = frames_rgb_in[pi], boxes_in[pi]
            hh, ww = rgb.shape[:2]
            cx1, cy1, cx2, cy2 = square_padded_box(box, ww, hh, pad_ratio=ctx_pad_ratio)
            crop = rgb[cy1:cy2, cx1:cx2]
            ch, cw = max(1, crop.shape[0]), max(1, crop.shape[1])
            tile = cv2.resize(crop, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
            sx, sy = tile_size / float(cw), tile_size / float(ch)
            tx1 = max(0, min(tile_size - 1, round((box[0] - cx1) * sx)))
            ty1 = max(0, min(tile_size - 1, round((box[1] - cy1) * sy)))
            tx2 = max(1, min(tile_size - 1, round((box[2] - cx1) * sx)))
            ty2 = max(1, min(tile_size - 1, round((box[3] - cy1) * sy)))
            bgr_t = cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)
            cv2.rectangle(bgr_t, (tx1, ty1), (tx2, ty2), (40, 235, 70), 2)
            cv2.rectangle(bgr_t, (4, 4), (28, 26), (15, 15, 15), -1)
            cv2.putText(bgr_t, str(k + 1), (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(bgr_t)
        grid = np.concatenate([np.concatenate([tiles[0], tiles[1]], axis=1), np.concatenate([tiles[2], tiles[3]], axis=1)], axis=0)
        ok_j, buf_j = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return buf_j.tobytes() if ok_j else b""

    t0 = time.monotonic()
    strips_out_dir.mkdir(parents=True, exist_ok=True)
    with (gzip.open(cands_path, "rt", encoding="utf-8") if cands_path.suffix == ".gz" else cands_path.open(encoding="utf-8")) as fh:
        all_cands = json.load(fh)["candidates"]

    vid_map = index_charades_videos(INPUT)
    avail_cands = [c for c in all_cands if c["video_id"] in vid_map]
    # Interleave train/val deterministically before sharding
    my_cands = [c for i, c in enumerate(avail_cands) if i % num_shards == shard]
    print(f"[N4V3-P1 s{shard}] indexed_mp4={len(vid_map)} my_cands={len(my_cands)} target={target_per_shard}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    det = FrozenDFinePersonDetector.from_pretrained(device=device, dtype=dtype, verify=True)
    enc = FrozenClipImageEncoder.from_pretrained(device=device, dtype=dtype, verify=True)
    pose = FrozenViTPoseEstimator.from_pretrained(device=device, dtype=dtype, verify=True)

    clip_mean = torch.tensor(CLIP_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    clip_std = torch.tensor(CLIP_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    pose_mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    pose_std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    tight_list, ctx_list, pose_list, traj_list = [], [], [], []
    kept_rows: list[dict[str, Any]] = []
    rej = Counter()

    for idx_c, c in enumerate(my_cands):
        if len(kept_rows) >= target_per_shard or (time.monotonic() - t0) / 60.0 >= max_minutes:
            break
        vp = vid_map[c["video_id"]]
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            rej["open_fail"] += 1
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        tot_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if tot_f < 8:
            cap.release()
            rej["too_short"] += 1
            continue
        s_f = max(0, min(tot_f - 1, round(c["start_sec"] * fps)))
        e_f = max(s_f + 1, min(tot_f - 1, round(c["end_sec"] * fps)))
        fids = [int(x) for x in np.linspace(s_f, e_f, 8)]
        frames_rgb: list[np.ndarray] = []
        cursor = -1
        for fid in fids:
            if cursor < 0 or fid - cursor > 24:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
            else:
                for _ in range(fid - cursor - 1):
                    cap.grab()
            ok, bgr = cap.read()
            cursor = fid if ok else -1
            if ok and bgr is not None:
                frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        if len(frames_rgb) != 8:
            rej["decode_short"] += 1
            continue

        h0, w0 = frames_rgb[0].shape[:2]
        stack_u8 = np.stack(frames_rgb, axis=0)
        det_outs = det.detect_persons_and_objects(stack_u8, person_threshold=0.25, object_threshold=0.30, batch_size=8)

        # Strict single-person verification across all 8 frames
        multi_person = False
        chosen_boxes: list[list[float] | None] = []
        coco_cnt: Counter[str] = Counter()
        for dout in det_outs:
            p_bx = dout["person_boxes"]
            p_sc = dout["person_scores"]
            clear_idx = [
                j for j in range(len(p_bx))
                if float(p_sc[j]) >= 0.40 and (float(p_bx[j][3]) - float(p_bx[j][1])) >= 36.0
            ]
            if len(clear_idx) >= 2:
                multi_person = True
                break
            if len(clear_idx) == 1:
                b = [float(x) for x in p_bx[clear_idx[0]]]
                chosen_boxes.append(b)
                for ol in nearby_coco_objects(b, dout):
                    coco_cnt[ol] += 1
            else:
                # Fallback to single person >=0.25 & >=36px if unique
                soft_idx = [
                    j for j in range(len(p_bx))
                    if float(p_sc[j]) >= 0.25 and (float(p_bx[j][3]) - float(p_bx[j][1])) >= 36.0
                ]
                if len(soft_idx) == 1:
                    b = [float(x) for x in p_bx[soft_idx[0]]]
                    chosen_boxes.append(b)
                    for ol in nearby_coco_objects(b, dout):
                        coco_cnt[ol] += 1
                else:
                    chosen_boxes.append(None)

        if multi_person:
            rej["multi_person"] += 1
            continue
        valid_f = sum(1 for b in chosen_boxes if b is not None)
        if valid_f < 6 or chosen_boxes[0] is None:
            rej["low_det_coverage"] += 1
            continue

        # Strictly causal forward-fill (`s <= t` only) for any 1-2 missing frames
        filled_boxes: list[list[float]] = []
        last_b = chosen_boxes[0]
        for b in chosen_boxes:
            if b is not None:
                last_b = b
            filled_boxes.append(last_b)

        # Batch all 8 frames on GPU for CLIP tight, CLIP ctx, and ViTPose+ Small
        fr_gpu = torch.from_numpy(stack_u8).to(device).permute(0, 3, 1, 2).float() / 255.0
        t_pix, c_pix, p_pix = [], [], []
        zones = []
        for t in range(8):
            f1 = fr_gpu[t : t + 1]
            b = filled_boxes[t]
            t_pix.append(_preprocess_crop_gpu(f1, square_padded_box(b, w0, h0, DEFAULT_PAD_RATIO), clip_mean, clip_std))
            c_pix.append(_preprocess_crop_gpu(f1, square_padded_box(b, w0, h0, ctx_pad_ratio), clip_mean, clip_std))
            p_pix.append(preprocess_pose_crop_gpu(f1, b, pose_mean, pose_std))
            zones.append(zone_from_box(b, w0, h0))

        with torch.no_grad():
            cls_all = enc.encode(torch.cat(t_pix + c_pix, dim=0).to(dtype=dtype))["cls"].float().cpu().numpy()
            pose_all = pose.encode_crops(torch.cat(p_pix, dim=0).to(dtype=dtype)).float().cpu().numpy()

        tr_arr = trajectory_features(filled_boxes, w0, h0).astype(np.float32)
        disp = float(np.hypot(tr_arr[-1, 0] - tr_arr[0, 0], tr_arr[-1, 1] - tr_arr[0, 1]))
        mean_spd = float(np.sqrt(tr_arr[:, 4] ** 2 + tr_arr[:, 5] ** 2).mean())

        jpg_bytes = render_tube_storyboard_jpg(frames_rgb, filled_boxes, tile_size=224)
        jpg_path = strips_out_dir / f"{c['cand_id']}.jpg"
        jpg_path.write_bytes(jpg_bytes)

        tight_list.append(cls_all[:8].astype(np.float16))
        ctx_list.append(cls_all[8:].astype(np.float16))
        pose_list.append(pose_all.astype(np.float16))
        traj_list.append(tr_arr)
        kept_rows.append(
            {
                "tube_id": c["cand_id"],
                "domain": "charades_sta",
                "split": c["split"],
                "session_key": c["video_id"],
                "video_id": f"{c['video_id']}.mp4",
                "track_id": 1,
                "start_sec": c["start_sec"],
                "end_sec": c["end_sec"],
                "frame_hw": [h0, w0],
                "clothing": "unknown",
                "zone": Counter(zones).most_common(1)[0][0],
                "coco_nearby": [k_o for k_o, _ in coco_cnt.most_common(6)],
                "displacement": round(disp, 4),
                "mean_speed": round(mean_spd, 4),
                "jpg_path": str(jpg_path),
            }
        )
        if (idx_c + 1) % 300 == 0 or len(kept_rows) == target_per_shard:
            print(
                f"[N4V3-P1 s{shard}] scanned={idx_c + 1}/{len(my_cands)} kept={len(kept_rows)} "
                f"rej={dict(rej)} elapsed={(time.monotonic() - t0) / 60.0:.1f}m",
                flush=True,
            )

    if kept_rows:
        np.savez(
            shard_npz,
            tight_cls=np.stack(tight_list, axis=0),
            ctx_cls=np.stack(ctx_list, axis=0),
            pose_raw=np.stack(pose_list, axis=0),
            traj=np.stack(traj_list, axis=0),
        )
    shard_jsonl.write_text("\n".join(json.dumps(r) for r in kept_rows) + ("\n" if kept_rows else ""), encoding="utf-8")
    print(f"[N4V3-P1 s{shard}] DONE kept={len(kept_rows)} rej={dict(rej)} elapsed={(time.monotonic() - t0) / 60.0:.2f}m", flush=True)
    return 0


def run_phase2_label(
    shard: int,
    num_shards: int,
    jobs_jsonl: Path,
    local_strips_src: Path,
    out_jsonl: Path,
    batch_size: int,
    max_minutes: float,
) -> int:
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from transformers.models.qwen3_vl import Qwen3VLForConditionalGeneration

    t0 = time.monotonic()
    all_jobs = [json.loads(ln) for ln in jobs_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    my_jobs = [r for i, r in enumerate(all_jobs) if i % num_shards == shard]

    processor = AutoProcessor.from_pretrained(TEACHER_MODEL, revision=TEACHER_REV)
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        TEACHER_MODEL,
        revision=TEACHER_REV,
        torch_dtype=torch.float16,
        device_map="cuda:0",
    ).eval()
    print(f"[N4V3-P2 s{shard}] Loaded {TEACHER_MODEL} FP16 in {time.monotonic() - t0:.1f}s; jobs={len(my_jobs)}", flush=True)

    done = 0
    t_gen0 = time.monotonic()
    with LocalImageStore(local_strips_src) as lstore, out_jsonl.open("w", encoding="utf-8") as fout:
        for s in range(0, len(my_jobs), batch_size):
            if (time.monotonic() - t0) / 60.0 >= max_minutes:
                break
            batch = my_jobs[s : s + batch_size]
            images = []
            texts = []
            for r in batch:
                if r.get("jpg_path"):
                    raw_b = Path(r["jpg_path"]).read_bytes()
                else:
                    raw_b = lstore.read(r["jpg_name"])
                img = Image.open(io.BytesIO(raw_b)).convert("RGB")
                images.append(img)
                hint = ", ".join(r.get("coco_nearby") or []) or "none"
                msgs = [
                    {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT_V3}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": USER_PROMPT_V3.format(coco_hint=hint)},
                        ],
                    },
                ]
                texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

            inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                gen_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False, use_cache=True)
            plen = inputs["input_ids"].shape[1]
            decoded = processor.batch_decode(gen_ids[:, plen:], skip_special_tokens=True)

            for r, raw_txt in zip(batch, decoded):
                parsed = parse_teacher_json(raw_txt)
                rec = {
                    "tube_id": r["tube_id"],
                    "domain": r["domain"],
                    "split": r["split"],
                    "teacher_model": TEACHER_MODEL,
                    "teacher_rev": TEACHER_REV,
                    **parsed,
                }
                fout.write(json.dumps(rec) + "\n")
                done += 1
            fout.flush()
            if done % 200 < batch_size or done == len(my_jobs):
                dt = max(1e-3, time.monotonic() - t_gen0)
                print(
                    f"[N4V3-P2 s{shard}] {done}/{len(my_jobs)} ({done / dt * 3600.0:.0f} samp/hr/gpu) elapsed={dt / 60.0:.1f}m",
                    flush=True,
                )

    dt_tot = max(1e-3, time.monotonic() - t_gen0)
    print(f"[N4V3-P2 s{shard}] DONE {done}/{len(my_jobs)} in {dt_tot / 60.0:.2f}m ({done / dt_tot * 3600.0:.0f} samp/hr/gpu)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase", choices=("coord", "p1", "p2"), default="coord")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--cands", type=Path, default=None)
    ap.add_argument("--strips-dir", type=Path, default=None)
    ap.add_argument("--shard-npz", type=Path, default=None)
    ap.add_argument("--shard-jsonl", type=Path, default=None)
    ap.add_argument("--jobs-jsonl", type=Path, default=None)
    ap.add_argument("--local-strips", type=Path, default=None)
    ap.add_argument("--out-jsonl", type=Path, default=None)
    ap.add_argument("--target-charades", type=int, default=6500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=300.0)
    args = ap.parse_args()

    if args.phase == "p1":
        assert args.cands and args.strips_dir and args.shard_npz and args.shard_jsonl
        return run_phase1_extract(
            args.shard, args.num_shards, args.cands, args.strips_dir,
            args.shard_npz, args.shard_jsonl, args.target_charades, args.max_minutes,
        )
    if args.phase == "p2":
        assert args.jobs_jsonl and args.local_strips and args.out_jsonl
        return run_phase2_label(
            args.shard, args.num_shards, args.jobs_jsonl, args.local_strips,
            args.out_jsonl, args.batch_size, args.max_minutes,
        )

    # Coordinator mode
    t0 = time.monotonic()
    WORK.mkdir(parents=True, exist_ok=True)
    ensure_deps()

    marker = find_file(INPUT, "charades_candidates.json.gz") or find_file(INPUT, "charades_candidates.json")
    if marker is None:
        raise FileNotFoundError("Code dataset pipilegend/pbl6-n4-v3-code not attached")
    code_dir = WORK / "code"
    if not code_dir.exists():
        shutil.copytree(marker.parents[2], code_dir, ignore=shutil.ignore_patterns("__pycache__"))

    cands_p = find_file(code_dir, "charades_candidates.json.gz") or find_file(code_dir, "charades_candidates.json")
    local_ids_p = find_file(code_dir, "local_balanced_ids.json")
    local_manifest_p = find_file(INPUT, "tubes_manifest_v2.jsonl")
    local_strips_p = find_strips_source(INPUT)
    assert cands_p and local_ids_p and local_manifest_p and local_strips_p

    n_gpus = gpu_count()
    per_shard_target = (args.target_charades + n_gpus - 1) // n_gpus
    strips_tmp = WORK / "charades_strips"
    print(f"[N4V3-COORD] Phase 1: Charades extraction gpus={n_gpus} target={args.target_charades}", flush=True)

    p1_procs = []
    shard_npzs, shard_jsonls = [], []
    for s in range(n_gpus):
        s_npz = WORK / f"ch_s{s}.npz"
        s_js = WORK / f"ch_s{s}.jsonl"
        shard_npzs.append(s_npz)
        shard_jsonls.append(s_js)
        env_s = {**os.environ, "CUDA_VISIBLE_DEVICES": str(s), "PYTHONPATH": str(code_dir)}
        cmd = [
            sys.executable, "-u", __file__,
            "--phase", "p1", "--shard", str(s), "--num-shards", str(n_gpus),
            "--cands", str(cands_p), "--strips-dir", str(strips_tmp),
            "--shard-npz", str(s_npz), "--shard-jsonl", str(s_js),
            "--target-charades", str(per_shard_target), "--max-minutes", "180",
        ]
        p1_procs.append(subprocess.Popen(cmd, cwd=code_dir, env=env_s))
    rcs1 = [p.wait() for p in p1_procs]
    if not all(rc == 0 for rc in rcs1):
        raise RuntimeError(f"Phase 1 failed: rcs={rcs1}")

    # Merge Phase 1 Charades features + manifest
    import numpy as np

    merged_t, merged_c, merged_p, merged_tr = [], [], [], []
    charades_rows: list[dict[str, Any]] = []
    for s_npz, s_js in zip(shard_npzs, shard_jsonls):
        rows_s = [json.loads(ln) for ln in s_js.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not rows_s:
            continue
        with np.load(s_npz, allow_pickle=False) as d:
            merged_t.append(d["tight_cls"])
            merged_c.append(d["ctx_cls"])
            merged_p.append(d["pose_raw"])
            merged_tr.append(d["traj"])
        for r in rows_s:
            r["charades_index"] = len(charades_rows)
            charades_rows.append(r)
        s_npz.unlink(missing_ok=True)

    np.savez(
        WORKING / "charades_v3_features.npz",
        tight_cls=np.concatenate(merged_t, axis=0),
        ctx_cls=np.concatenate(merged_c, axis=0),
        pose_raw=np.concatenate(merged_p, axis=0),
        traj=np.concatenate(merged_tr, axis=0),
    )
    # Strip temp jpg_path before saving final manifest
    clean_ch_rows = [{k: v for k, v in r.items() if k != "jpg_path"} for r in charades_rows]
    (WORKING / "charades_v3_manifest.jsonl").write_text(
        "\n".join(json.dumps(r) for r in clean_ch_rows) + "\n", encoding="utf-8"
    )
    t_p1 = round((time.monotonic() - t0) / 60.0, 2)
    print(f"[N4V3-COORD] Phase 1 DONE: {len(charades_rows)} verified single-person Charades tubes in {t_p1}m", flush=True)

    # Build Phase 2 combined job list: all verified Charades + 1,373 balanced local leak-free tubes
    keep_local = set(json.loads(local_ids_p.read_text(encoding="utf-8"))["tube_ids"])
    local_rows = [
        json.loads(ln)
        for ln in local_manifest_p.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    local_jobs = [r for r in local_rows if r["tube_id"] in keep_local]
    all_jobs = charades_rows + local_jobs
    jobs_path = WORK / "phase2_jobs.jsonl"
    jobs_path.write_text("\n".join(json.dumps(r) for r in all_jobs) + "\n", encoding="utf-8")
    print(
        f"[N4V3-COORD] Phase 2: Labeling {len(all_jobs)} tubes (charades={len(charades_rows)} + local={len(local_jobs)}) "
        f"with {TEACHER_MODEL} FP16 across {n_gpus} GPUs",
        flush=True,
    )

    p2_procs = []
    out_shards = []
    for s in range(n_gpus):
        o_s = WORK / f"vlm_v3_s{s}.jsonl"
        out_shards.append(o_s)
        env_s = {**os.environ, "CUDA_VISIBLE_DEVICES": str(s), "PYTHONPATH": str(code_dir)}
        cmd = [
            sys.executable, "-u", __file__,
            "--phase", "p2", "--shard", str(s), "--num-shards", str(n_gpus),
            "--jobs-jsonl", str(jobs_path), "--local-strips", str(local_strips_p),
            "--out-jsonl", str(o_s), "--batch-size", str(args.batch_size), "--max-minutes", "360",
        ]
        p2_procs.append(subprocess.Popen(cmd, cwd=code_dir, env=env_s))
    rcs2 = [p.wait() for p in p2_procs]
    if not all(rc == 0 for rc in rcs2):
        raise RuntimeError(f"Phase 2 failed: rcs={rcs2}")

    merged_silver = []
    for o_s in out_shards:
        if o_s.exists():
            merged_silver.extend([ln for ln in o_s.read_text(encoding="utf-8").splitlines() if ln.strip()])
    (WORKING / "vlm_v3_silver_raw.jsonl").write_text("\n".join(merged_silver) + "\n", encoding="utf-8")

    # Pack 120 random Charades storyboards for local visual audit gallery
    audit_zip = WORKING / "charades_audit_sample.zip"
    with zipfile.ZipFile(audit_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for r in charades_rows[:120]:
            p = Path(r["jpg_path"])
            if p.exists():
                zf.write(p, arcname=f"strips/{r['tube_id']}.jpg")

    elapsed_tot = round((time.monotonic() - t0) / 60.0, 2)
    summary = {
        "teacher_model": TEACHER_MODEL,
        "teacher_rev": TEACHER_REV,
        "charades_verified_tubes": len(charades_rows),
        "local_balanced_tubes": len(local_jobs),
        "total_labeled": len(merged_silver),
        "phase1_min": t_p1,
        "total_elapsed_min": elapsed_tot,
        "rcs1": rcs1,
        "rcs2": rcs2,
    }
    (WORKING / "N4_V3_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[N4V3-COORD] ALL DONE: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
