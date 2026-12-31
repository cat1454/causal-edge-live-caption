"""Multi-source open dataset preparation and loader for Online Live Video Captioning."""

import csv
import hashlib
import json
import re
import shutil
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import av
except ImportError:  # pragma: no cover
    av = None
import numpy as np
import torch
from PIL import Image

from qwen_retrain.data import frame_indices
from scratch_caption.common import atomic_json, digest, file_hash, read_json
from scratch_caption.data import Vocabulary
from scratch_charades.data import pack_frames

from .config import LABELS

MEVA_S3_BASE = "https://mevadata-public-01.s3.amazonaws.com"

# Public CC0 example clips from Kitware MEVA dataset mapped to target actions.
MEVA_CLIP_MAP = {
    "examples/videos/ex039-open-facility-door.mp4": ("opening", "train"),
    "examples/videos/ex040-open-facility-door.mp4": ("opening", "train"),
    "examples/videos/ex041-open-facility-door.mp4": ("opening", "train"),
    "examples/videos/ex047-open-vehicle-door.mp4": ("opening", "train"),
    "examples/videos/ex042-open-facility-door.mp4": ("opening", "meva_probe"),
    "examples/videos/ex004-close-vehicle-door.mp4": ("closing", "train"),
    "examples/videos/ex005-close-vehicle-door.mp4": ("closing", "train"),
    "examples/videos/ex006-close-vehicle-door.mp4": ("closing", "train"),
    "examples/videos/ex001-close-trunk.mp4": ("closing", "meva_probe"),
    "examples/videos/ex069-sit-down.mp4": ("sitting", "train"),
    "examples/videos/ex070-sit-down.mp4": ("sitting", "train"),
    "examples/videos/ex071-sit-down.mp4": ("sitting", "train"),
    "examples/videos/ex072-sit-down.mp4": ("sitting", "meva_probe"),
    "examples/videos/ex010-enter-through-structure.mp4": ("walking", "train"),
    "examples/videos/ex011-enter-through-structure.mp4": ("walking", "train"),
    "examples/videos/ex016-exit-through-structure.mp4": ("walking", "train"),
    "examples/videos/ex017-exit-through-structure.mp4": ("walking", "train"),
    "examples/videos/ex012-enter-through-structure.mp4": ("walking", "meva_probe"),
}

MEVA_SAMPLE_ANNOTATIONS = [
    "examples/annotations/2018-03-07/16/2018-03-07.16-50-00.16-55-00.admin.G329.activities.yml",
    "examples/annotations/2018-03-07/16/2018-03-07.16-50-01.16-55-01.school.G328.activities.yml",
]

ACTION_PATTERNS = {
    "walking": re.compile(r"\b(walk|walking|walks)\b"),
    "drinking": re.compile(r"\b(drink|drinking|drinks)\b"),
    "sitting": re.compile(r"\b(sit|sitting|sits)\b"),
    "eating": re.compile(r"\b(eat|eating|eats)\b"),
    "opening": re.compile(r"\b(open|opening|opens)\b"),
    "closing": re.compile(r"\b(close|closing|closes)\b"),
}
HUMAN_PATTERN = re.compile(
    r"\b(person|people|man|men|woman|women|boy|girl|lady|guy|child|kid)\b"
)


def decode_segment_frames(
    video_path: str | Path,
    start: float | None = None,
    end: float | None = None,
    num_frames: int = 8,
) -> tuple[list[Image.Image], list[float], float]:
    """Decode num_frames RGB images from [start, end] (or centered window up to 4s)."""
    if av is None:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video with cv2: {video_path}")
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            if fps <= 1e-3:
                fps = 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration = total_frames / fps if total_frames > 0 else 0.0
            if start is None or end is None:
                if duration > 4.5:
                    mid = duration * 0.5
                    s, e = max(0.0, mid - 2.0), min(duration, mid + 2.0)
                else:
                    s, e = 0.0, max(0.5, duration)
            else:
                s, e = float(start), float(end)
            start_idx = max(0, int(s * fps)) if total_frames > 0 else 0
            end_idx = min(total_frames - 1, max(start_idx, int(e * fps))) if total_frames > 0 else start_idx + 120
            sample_ids = [
                round(start_idx + i * (end_idx - start_idx) / max(1, num_frames - 1))
                for i in range(num_frames)
            ]
            imgs, out_times = [], []
            for fidx in sample_ids:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                imgs.append(Image.fromarray(rgb))
                out_times.append(float(fidx / fps))
            if not imgs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    raise ValueError(f"Decoded 0 frames from {video_path}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                imgs = [Image.fromarray(rgb)] * num_frames
                out_times = [0.0] * num_frames
            while len(imgs) < num_frames:
                imgs.append(imgs[-1])
                out_times.append(out_times[-1])
            return imgs[:num_frames], out_times[:num_frames], float(duration)
        finally:
            cap.release()

    frames, times = [], []
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        duration = float(stream.duration * stream.time_base) if stream.duration else 0.0
        if duration <= 0.0 and container.duration:
            duration = float(container.duration) / 1_000_000.0
        if start is None or end is None:
            if duration > 4.5:
                mid = duration * 0.5
                s, e = max(0.0, mid - 2.0), min(duration, mid + 2.0)
            else:
                s, e = 0.0, max(0.5, duration)
        else:
            s, e = float(start), float(end)
        if s > 0.0:
            container.seek(int(s / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * frame.time_base)
            if t > e + 0.05:
                break
            if t >= s - 0.05:
                frames.append(frame.to_image())
                times.append(t)
        if not frames:
            container.seek(0)
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                frames.append(frame.to_image())
                times.append(float(frame.pts * frame.time_base))
    if not frames:
        raise ValueError(f"Decoded 0 frames from {video_path}")
    if start is None or end is None or not any(s <= t <= e for t in times):
        s, e = times[0], times[-1]
    ix = frame_indices(times, s, e, num_frames)
    return [frames[i] for i in ix], [float(times[i]) for i in ix], float(duration)


def _download_file(url: str, dest: Path, timeout: int = 30) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(dest)
    return dest


def _relative_event_span(
    clip_start: float,
    clip_end: float,
    ann_interval: list[float] | None,
) -> tuple[float, float]:
    dur = max(1e-3, clip_end - clip_start)
    if not ann_interval or len(ann_interval) != 2:
        return 0.05, 0.95
    a0, a1 = float(ann_interval[0]), float(ann_interval[1])
    rel0 = max(0.0, min(0.85, (a0 - clip_start) / dur))
    rel1 = max(rel0 + 0.15, min(1.0, (a1 - clip_start) / dur))
    return round(rel0, 4), round(rel1, 4)


def _save_pixel_cache(
    cache_path: Path, frames: list[Image.Image]
) -> tuple[str, dict, list[str]]:
    pixels, audit = pack_frames(frames)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".writing")
    with tmp.open("wb") as f:
        np.savez_compressed(f, pixels=pixels)
    tmp.replace(cache_path)
    frame_hashes = [hashlib.sha256(f.tobytes()).hexdigest() for f in frames]
    return file_hash(cache_path), audit, frame_hashes


def _collect_charades_records(
    project: Path,
    excl_vids: set[str],
    excl_subjs: set[str],
    train_per_class: int = 40,
    train_silence_count: int = 36,
    val_silence_count: int = 12,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Collect disjoint Charades train actions, baseline 36 val actions, and silence segments."""
    m10 = read_json(project / "output/scratch_charades_010_context_pair/manifest.json")
    val_actions = [dict(r) for r in m10["records"] if r["split"] == "validation"]

    pool = read_json(
        project / "output/scratch_charades_009_short_actions/candidate_pool.json"
    )["records"]
    filtered = [
        r
        for r in pool
        if r["split"] == "train"
        and r["video_id"] not in excl_vids
        and r["subject"] not in excl_subjs
    ]
    by_label = defaultdict(list)
    for r in filtered:
        by_label[r["label"]].append(r)

    train_actions = []
    used_train_vids = set()
    used_train_subjs = set()
    for label in LABELS:
        candidates = sorted(
            by_label[label],
            key=lambda x: digest(["lvc011_charades", x["video_id"], x["start"], x["end"]]),
        )
        picked = []
        for cand in candidates:
            if cand["video_id"] in used_train_vids:
                continue
            picked.append(cand)
            used_train_vids.add(cand["video_id"])
            used_train_subjs.add(cand["subject"])
            if len(picked) == train_per_class:
                break
        if len(picked) < train_per_class:
            raise ValueError(f"Insufficient disjoint Charades train for {label}: {len(picked)}")
        train_actions.extend(picked)

    # Extract silence/background intervals from Charades_v1_train.csv
    q_splits = {}
    for line in (project / "output/qwen_retrain/charades_manifest.jsonl").read_text(
        encoding="utf-8"
    ).splitlines():
        if line.strip():
            row = json.loads(line)
            q_splits[row["video_id"]] = row["split"]

    train_silence_pool = []
    val_silence_pool = []
    with (project / "data/charades_sta/annotations/Charades_v1_train.csv").open(
        encoding="utf-8"
    ) as f:
        for row in csv.DictReader(f):
            vid = row["id"]
            sp = q_splits.get(vid)
            if sp not in ("train", "validation") or vid in excl_vids:
                continue
            dur = float(row["length"])
            acts = []
            for t in row["actions"].split(";"):
                if t.strip():
                    _, s, e = t.split()
                    acts.append((max(0.0, float(s) - 0.8), min(dur, float(e) + 0.8)))
            acts.sort()
            cur = 0.5
            gaps = []
            for s, e in acts:
                if s - cur >= 4.0:
                    gaps.append((round(cur, 3), round(min(cur + 4.0, s), 3)))
                cur = max(cur, e)
            if dur - 0.5 - cur >= 4.0:
                gaps.append((round(cur, 3), round(cur + 4.0, 3)))
            if not gaps:
                continue
            s0, e0 = gaps[0]
            rec = {
                "video_id": vid,
                "start": s0,
                "end": e0,
                "label": "silence",
                "captions": [],
                "split": sp,
                "subject": row["subject"],
                "dataset": "charades_silence",
            }
            if sp == "train" and vid not in used_train_vids and row["subject"] not in excl_subjs:
                train_silence_pool.append(rec)
            elif sp == "validation" and row["subject"] not in used_train_subjs:
                val_silence_pool.append(rec)

    train_silence_pool.sort(key=lambda x: digest(["lvc011_sil", x["video_id"]]))
    val_silence_pool.sort(key=lambda x: digest(["lvc011_sil_val", x["video_id"]]))
    if len(train_silence_pool) < train_silence_count or len(val_silence_pool) < val_silence_count:
        raise ValueError(
            f"Insufficient Charades silence clips: train={len(train_silence_pool)}, val={len(val_silence_pool)}"
        )
    return (
        train_actions + train_silence_pool[:train_silence_count],
        val_actions,
        val_silence_pool[:val_silence_count],
    )


def _collect_msrvtt_records(project: Path, per_class: int = 15) -> list[dict]:
    manifest = read_json(project / "data/scratch_msrvtt/manifest.json")["records"]
    by_label = defaultdict(list)
    for r in manifest:
        if r["split"] != "train" or not r.get("eligible"):
            continue
        text = " ".join(r["captions"]).lower()
        if not HUMAN_PATTERN.search(text):
            continue
        matched = [lbl for lbl, pat in ACTION_PATTERNS.items() if pat.search(text)]
        if len(matched) == 1:
            vpath = project / "data/scratch_msrvtt" / r["video"]
            if vpath.exists():
                by_label[matched[0]].append(
                    {
                        "video_id": r["video_id"],
                        "path": str(vpath.resolve()),
                        "start": None,
                        "end": None,
                        "label": matched[0],
                        "captions": [matched[0]],
                        "split": "train",
                        "subject": f"msrvtt_{r['video_id']}",
                        "dataset": "msrvtt_open",
                        "source_caption": r["captions"][0],
                    }
                )
    selected = []
    for label in LABELS:
        cands = sorted(by_label[label], key=lambda x: digest(["msrvtt", x["video_id"]]))
        selected.extend(cands[:per_class])
    return selected


def _collect_activitynet_records(project: Path, per_class: int = 10) -> list[dict]:
    h_dir = Path("H:/PBL6_SELECTED/videos")
    if not h_dir.exists():
        return []
    rows = [
        json.loads(line)
        for line in (project / "data/public_scene_captions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    by_label = defaultdict(list)
    seen_vids = set()
    for r in rows:
        if r["split"] != "train":
            continue
        dur = float(r["end_sec"]) - float(r["start_sec"])
        if dur < 2.0:
            continue
        text = r["caption"].lower()
        if not HUMAN_PATTERN.search(text):
            continue
        matched = [lbl for lbl, pat in ACTION_PATTERNS.items() if pat.search(text)]
        if len(matched) != 1:
            continue
        vpath = h_dir / f"{r['source_id']}.mp4"
        if not vpath.exists():
            continue
        center = 0.5 * (float(r["start_sec"]) + float(r["end_sec"]))
        win = min(4.0, dur)
        by_label[matched[0]].append(
            {
                "video_id": f"anet_{r['source_id']}_{int(round(r['start_sec']*10))}",
                "source_id": r["source_id"],
                "path": str(vpath),
                "start": round(max(0.0, center - 0.5 * win), 3),
                "end": round(center + 0.5 * win, 3),
                "label": matched[0],
                "captions": [matched[0]],
                "split": "train",
                "subject": f"anet_{r['source_id']}",
                "dataset": "activitynet_open",
                "source_caption": r["caption"],
            }
        )
    selected = []
    for label in LABELS:
        cands = sorted(by_label[label], key=lambda x: digest(["anet", x["video_id"]]))
        picked = []
        for c in cands:
            if c["source_id"] in seen_vids:
                continue
            picked.append(c)
            seen_vids.add(c["source_id"])
            if len(picked) == per_class:
                break
        selected.extend(picked)
    return selected


def _download_and_collect_meva(project: Path) -> tuple[list[dict], list[dict], dict]:
    meva_root = project / "data/meva_open"
    meva_root.mkdir(parents=True, exist_ok=True)
    records_train, records_probe = [], []
    provenance_files = []

    for ann_key in MEVA_SAMPLE_ANNOTATIONS:
        local_ann = meva_root / "annotations" / Path(ann_key).name
        try:
            _download_file(f"{MEVA_S3_BASE}/{ann_key}", local_ann, timeout=20)
            provenance_files.append(
                {
                    "key": ann_key,
                    "url": f"{MEVA_S3_BASE}/{ann_key}",
                    "local": str(local_ann.relative_to(project)),
                    "sha256": file_hash(local_ann),
                    "bytes": local_ann.stat().st_size,
                }
            )
        except Exception as exc:
            provenance_files.append({"key": ann_key, "error": repr(exc)})

    for s3_key, (label, target_split) in MEVA_CLIP_MAP.items():
        local_vid = meva_root / "videos" / Path(s3_key).name
        try:
            _download_file(f"{MEVA_S3_BASE}/{s3_key}", local_vid, timeout=30)
            rec = {
                "video_id": f"meva_{local_vid.stem}",
                "path": str(local_vid.resolve()),
                "start": None,
                "end": None,
                "label": label,
                "captions": [label],
                "split": target_split,
                "subject": f"meva_{local_vid.stem}",
                "dataset": "meva_open_surveillance",
                "s3_key": s3_key,
            }
            if target_split == "train":
                records_train.append(rec)
            else:
                records_probe.append(rec)
            provenance_files.append(
                {
                    "key": s3_key,
                    "url": f"{MEVA_S3_BASE}/{s3_key}",
                    "local": str(local_vid.relative_to(project)),
                    "sha256": file_hash(local_vid),
                    "bytes": local_vid.stat().st_size,
                    "label": label,
                    "split": target_split,
                }
            )
        except Exception as exc:
            provenance_files.append({"key": s3_key, "error": repr(exc)})

    meva_manifest = {
        "source": "Kitware MEVA Public Dataset (CC0, AWS Open Data S3)",
        "bucket_url": MEVA_S3_BASE,
        "train_count": len(records_train),
        "probe_count": len(records_probe),
        "files": provenance_files,
    }
    atomic_json(meva_root / "meva_manifest.json", meva_manifest)
    return records_train, records_probe, meva_manifest


def prepare_open_datasets(project: str | Path, output: str | Path) -> dict:
    """Prepare sealed multi-source dataset manifest and pixel caches for Online LVC."""
    project = Path(project).resolve()
    output = Path(output).resolve()
    data_root = output / "data"
    manifest_path = data_root / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        expected = digest({k: v for k, v in manifest.items() if k != "fingerprint"})
        if manifest.get("fingerprint") != expected:
            raise ValueError("Existing online_lvc_011 manifest fingerprint mismatch")
        return manifest

    data_root.mkdir(parents=True, exist_ok=True)
    vocab_dst = data_root / "vocabulary.json"
    vocab_src = project / "output/scratch_charades_006/data/vocabulary.json"
    shutil.copyfile(vocab_src, vocab_dst)
    vocab = Vocabulary(read_json(vocab_dst)["words"])
    for lbl in LABELS:
        if vocab.encode(lbl, 32) != [1, vocab.lookup[lbl], 2]:
            raise ValueError(f"Action label {lbl} is not a single vocabulary token")

    m10 = read_json(project / "output/scratch_charades_010_context_pair/manifest.json")
    ht10 = read_json(project / "output/scratch_charades_010_context_pair/heldout_test.json")
    val_action_rows = [r for r in m10["records"] if r["split"] == "validation"]
    excl_vids = {r["video_id"] for r in val_action_rows} | {r["video_id"] for r in ht10["records"]}
    excl_subjs = {r["subject"] for r in val_action_rows} | {r["subject"] for r in ht10["records"]}

    ch_train, ch_val_actions, ch_val_silence = _collect_charades_records(
        project, excl_vids, excl_subjs, train_per_class=40, train_silence_count=36, val_silence_count=12
    )
    msrvtt_train = _collect_msrvtt_records(project, per_class=15)
    anet_train = _collect_activitynet_records(project, per_class=10)
    meva_train, meva_probe, meva_manifest = _download_and_collect_meva(project)

    # Reuse exact cached pixels for the 36 validation action clips from 010_context_pair
    pixels_dir = data_root / "pixels"
    pixels_dir.mkdir(exist_ok=True)
    final_records = []

    val_src_dir = project / "output/scratch_charades_010_context_pair/full/data"
    for r in ch_val_actions:
        src_npz = val_src_dir / r["full"]["cache"]
        if file_hash(src_npz) != r["full"]["cache_sha256"]:
            raise ValueError(f"Validation source cache mismatch: {src_npz}")
        dst_name = f"val_{r['case_id']}.npz"
        dst_npz = pixels_dir / dst_name
        shutil.copyfile(src_npz, dst_npz)
        rel_s, rel_e = _relative_event_span(r["start"], r["end"], r.get("annotated_action_interval"))
        final_records.append(
            {
                "case_id": r["case_id"],
                "video_id": r["video_id"],
                "subject": r["subject"],
                "split": "validation",
                "dataset": r["dataset"],
                "label": r["label"],
                "events": [{"start": rel_s, "end": rel_e, "caption": r["label"]}],
                "source_start": r["start"],
                "source_end": r["end"],
                "timestamps": r["timestamps"],
                "path": r["path"],
                "cache": f"pixels/{dst_name}",
                "cache_sha256": file_hash(dst_npz),
                "frame_sha256": r["frame_sha256"],
            }
        )

    # Extract missing Charades .mp4 files needed for ch_train and ch_val_silence
    charades_vid_dir = data_root / "charades_videos"
    charades_vid_dir.mkdir(exist_ok=True)
    need_charades = ch_train + ch_val_silence
    with zipfile.ZipFile(project / "data/charades_sta/Charades_v1_480.zip") as zf:
        members = {Path(n).stem: n for n in zf.namelist() if n.endswith(".mp4")}
        for r in need_charades:
            vpath = charades_vid_dir / f"{r['video_id']}.mp4"
            if not vpath.exists():
                tmp = vpath.with_suffix(".writing")
                with zf.open(members[r["video_id"]]) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                tmp.replace(vpath)
            r["path"] = str(vpath.resolve())

    to_decode = []
    for idx, r in enumerate(ch_train):
        to_decode.append((f"TR_CH_{idx:04d}", r, "train"))
    for idx, r in enumerate(ch_val_silence):
        to_decode.append((f"VAL_SIL_{idx:03d}", r, "validation"))
    for idx, r in enumerate(msrvtt_train):
        to_decode.append((f"TR_MS_{idx:04d}", r, "train"))
    for idx, r in enumerate(anet_train):
        to_decode.append((f"TR_AN_{idx:04d}", r, "train"))
    for idx, r in enumerate(meva_train):
        to_decode.append((f"TR_MV_{idx:04d}", r, "train"))
    for idx, r in enumerate(meva_probe):
        to_decode.append((f"PR_MV_{idx:04d}", r, "meva_probe"))

    def _process_item(job):
        case_id, row, split_name = job
        frames, times, dur = decode_segment_frames(
            row["path"], row.get("start"), row.get("end"), num_frames=8
        )
        key = digest([case_id, row["video_id"], row.get("start"), row.get("end")])[:16]
        npz_name = f"{case_id}_{key}.npz"
        npz_path = pixels_dir / npz_name
        sha, audit, fhashes = _save_pixel_cache(npz_path, frames)
        if row["label"] == "silence":
            events = []
        else:
            s_t = row.get("start") if row.get("start") is not None else times[0]
            e_t = row.get("end") if row.get("end") is not None else times[-1]
            rel_s, rel_e = _relative_event_span(
                float(s_t), float(e_t), row.get("annotated_action_interval")
            )
            events = [{"start": rel_s, "end": rel_e, "caption": row["label"]}]
        return {
            "case_id": case_id,
            "video_id": row["video_id"],
            "subject": row["subject"],
            "split": split_name,
            "dataset": row["dataset"],
            "label": row["label"],
            "events": events,
            "source_start": float(times[0]),
            "source_end": float(times[-1]),
            "timestamps": times,
            "path": row["path"],
            "cache": f"pixels/{npz_name}",
            "cache_sha256": sha,
            "frame_sha256": fhashes,
            "preprocessing": audit,
        }

    print(f"Decoding & caching {len(to_decode)} segments across 4 open datasets...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as ex:
        decoded = list(ex.map(_process_item, to_decode))
    final_records.extend(decoded)

    # Verify zero overlap between train and validation video_ids or Charades subjects
    train_vids = {r["video_id"] for r in final_records if r["split"] == "train"}
    val_vids = {r["video_id"] for r in final_records if r["split"] == "validation"}
    if train_vids & val_vids:
        raise ValueError(f"Video ID overlap detected: {train_vids & val_vids}")

    source_stats = {
        "by_split_dataset": dict(
            Counter(f"{r['split']}:{r['dataset']}" for r in final_records)
        ),
        "by_split_label": dict(Counter(f"{r['split']}:{r['label']}" for r in final_records)),
        "train_total": sum(1 for r in final_records if r["split"] == "train"),
        "validation_total": sum(1 for r in final_records if r["split"] == "validation"),
        "validation_active": sum(
            1 for r in final_records if r["split"] == "validation" and r["label"] != "silence"
        ),
        "validation_silence": sum(
            1 for r in final_records if r["split"] == "validation" and r["label"] == "silence"
        ),
        "meva_probe_total": sum(1 for r in final_records if r["split"] == "meva_probe"),
    }

    manifest = {
        "format": "online-lvc-011-v1",
        "sources": [
            "charades_short_action_diagnostic",
            "charades_silence",
            "msrvtt_open",
            "activitynet_open",
            "meva_open_surveillance",
        ],
        "vocabulary_sha256": file_hash(vocab_dst),
        "heldout_test_sha256": m10["test_sha256"],
        "source_stats": source_stats,
        "meva_manifest": meva_manifest,
        "records": final_records,
    }
    manifest["fingerprint"] = digest(manifest)
    atomic_json(manifest_path, manifest)
    atomic_json(data_root / "source_stats.json", source_stats)
    return manifest


def _collect_charades_large_records(
    project: Path,
    excl_vids: set[str],
    excl_subjs: set[str],
    val_actions: list[dict],
    val_silence_existing_vids: set[str],
    train_per_class: int = 300,
    train_silence_count: int = 300,
    val_silence_count: int = 12,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Collect scaled disjoint Charades train actions (candidate_pool + charades_sta_train) & silence."""
    q_splits = {}
    for line in (project / "output/qwen_retrain/charades_manifest.jsonl").read_text(
        encoding="utf-8"
    ).splitlines():
        if line.strip():
            row = json.loads(line)
            q_splits[row["video_id"]] = row["split"]

    csv_meta = {}
    with (project / "data/charades_sta/annotations/Charades_v1_train.csv").open(
        encoding="utf-8"
    ) as f:
        for row in csv.DictReader(f):
            csv_meta[row["id"]] = row

    by_label_vid: dict[str, dict[str, dict]] = defaultdict(dict)
    pool = read_json(
        project / "output/scratch_charades_009_short_actions/candidate_pool.json"
    )["records"]
    for r in pool:
        vid = r["video_id"]
        if (
            r["split"] != "train"
            or vid in excl_vids
            or r["subject"] in excl_subjs
            or vid in val_silence_existing_vids
            or q_splits.get(vid) == "validation"
        ):
            continue
        rec = dict(r)
        rec["dataset"] = "charades_short_action_diagnostic"
        by_label_vid[r["label"]].setdefault(vid, rec)

    sta_path = project / "data/charades_sta/annotations/charades_sta_train.txt"
    if sta_path.exists():
        for line in sta_path.read_text(encoding="utf-8").splitlines():
            if "##" not in line:
                continue
            meta, sent = line.split("##", 1)
            parts = meta.strip().split()
            vid, s, e = parts[0], float(parts[1]), float(parts[2])
            row = csv_meta.get(vid)
            if (
                row is None
                or vid in excl_vids
                or row["subject"] in excl_subjs
                or vid in val_silence_existing_vids
                or q_splits.get(vid) == "validation"
            ):
                continue
            dur = float(row["length"])
            if e > dur + 0.5 or (e - s) < 1.2:
                continue
            matched = [lbl for lbl, pat in ACTION_PATTERNS.items() if pat.search(sent.lower())]
            if len(matched) == 1:
                lbl = matched[0]
                mid = 0.5 * (s + min(dur, e))
                c_s = round(max(0.0, mid - 2.0), 3)
                c_e = round(min(dur, c_s + 4.0), 3)
                if c_e - c_s >= 2.0:
                    by_label_vid[lbl].setdefault(
                        vid,
                        {
                            "video_id": vid,
                            "start": c_s,
                            "end": c_e,
                            "label": lbl,
                            "split": "train",
                            "subject": row["subject"],
                            "dataset": "charades_sta_open",
                            "annotated_action_interval": [s, min(dur, e)],
                        },
                    )

    train_actions = []
    used_train_vids = set()
    used_train_subjs = set()
    sorted_pools = {
        label: sorted(
            by_label_vid[label].values(),
            key=lambda x: digest(["lvc_large_ch", x["video_id"], x["start"], x["end"]]),
        )
        for label in LABELS
    }
    pointers = {label: 0 for label in LABELS}
    picked_by_label = {label: [] for label in LABELS}
    # Round-robin from rarest class first so common classes never starve rare classes
    rarest_order = sorted(LABELS, key=lambda lbl: len(sorted_pools[lbl]))
    for _ in range(train_per_class):
        for label in rarest_order:
            cands = sorted_pools[label]
            idx = pointers[label]
            while idx < len(cands) and cands[idx]["video_id"] in used_train_vids:
                idx += 1
            if idx < len(cands):
                cand = cands[idx]
                picked_by_label[label].append(cand)
                used_train_vids.add(cand["video_id"])
                used_train_subjs.add(cand["subject"])
                idx += 1
            pointers[label] = idx
    for label in LABELS:
        if len(picked_by_label[label]) < train_per_class:
            raise ValueError(
                f"Insufficient large Charades train for {label}: {len(picked_by_label[label])}"
            )
        train_actions.extend(picked_by_label[label])

    train_silence_pool = []
    val_silence_pool = []
    for vid, row in csv_meta.items():
        sp = q_splits.get(vid)
        if sp not in ("train", "validation") or vid in excl_vids:
            continue
        dur = float(row["length"])
        acts = []
        for t in row["actions"].split(";"):
            if t.strip():
                _, s, e = t.split()
                acts.append((max(0.0, float(s) - 0.8), min(dur, float(e) + 0.8)))
        acts.sort()
        cur = 0.5
        gaps = []
        for s, e in acts:
            if s - cur >= 4.0:
                gaps.append((round(cur, 3), round(min(cur + 4.0, s), 3)))
            cur = max(cur, e)
        if dur - 0.5 - cur >= 4.0:
            gaps.append((round(cur, 3), round(cur + 4.0, 3)))
        if not gaps:
            continue
        s0, e0 = gaps[0]
        rec = {
            "video_id": vid,
            "start": s0,
            "end": e0,
            "label": "silence",
            "captions": [],
            "split": sp,
            "subject": row["subject"],
            "dataset": "charades_silence",
        }
        if (
            sp == "train"
            and vid not in used_train_vids
            and row["subject"] not in excl_subjs
            and vid not in val_silence_existing_vids
        ):
            train_silence_pool.append(rec)
        elif sp == "validation" and row["subject"] not in used_train_subjs:
            val_silence_pool.append(rec)

    train_silence_pool.sort(key=lambda x: digest(["lvc_large_sil", x["video_id"]]))
    val_silence_pool.sort(key=lambda x: digest(["lvc011_sil_val", x["video_id"]]))
    if len(train_silence_pool) < train_silence_count or len(val_silence_pool) < val_silence_count:
        raise ValueError(
            f"Insufficient large Charades silence: train={len(train_silence_pool)}, val={len(val_silence_pool)}"
        )
    return (
        train_actions + train_silence_pool[:train_silence_count],
        val_actions,
        val_silence_pool[:val_silence_count],
    )


def prepare_large_open_datasets(project: str | Path, output: str | Path) -> dict:
    """Prepare scaled multi-source dataset (~3,250+ train clips) preserving exact 010/011 validation."""
    project = Path(project).resolve()
    output = Path(output).resolve()
    data_root = output / "data"
    manifest_path = data_root / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        expected = digest({k: v for k, v in manifest.items() if k != "fingerprint"})
        if manifest.get("fingerprint") != expected:
            raise ValueError("Existing large manifest fingerprint mismatch")
        return manifest

    data_root.mkdir(parents=True, exist_ok=True)
    vocab_dst = data_root / "vocabulary.json"
    vocab_src = project / "output/scratch_charades_006/data/vocabulary.json"
    shutil.copyfile(vocab_src, vocab_dst)
    vocab = Vocabulary(read_json(vocab_dst)["words"])
    for lbl in LABELS:
        if vocab.encode(lbl, 32) != [1, vocab.lookup[lbl], 2]:
            raise ValueError(f"Action label {lbl} is not a single vocabulary token")

    m10 = read_json(project / "output/scratch_charades_010_context_pair/manifest.json")
    ht10 = read_json(project / "output/scratch_charades_010_context_pair/heldout_test.json")
    val_action_rows = [dict(r) for r in m10["records"] if r["split"] == "validation"]
    excl_vids = {r["video_id"] for r in val_action_rows} | {r["video_id"] for r in ht10["records"]}
    excl_subjs = {r["subject"] for r in val_action_rows} | {r["subject"] for r in ht10["records"]}

    m11_path = project / "output/online_lvc_011/data/manifest.json"
    val_sil_existing_vids: set[str] = set()
    if m11_path.exists():
        m11 = read_json(m11_path)
        for r in m11["records"]:
            if r["split"] == "validation" and r["label"] == "silence":
                val_sil_existing_vids.add(r["video_id"])
                excl_subjs.add(r["subject"])

    ch_train, ch_val_actions, ch_val_silence = _collect_charades_large_records(
        project,
        excl_vids,
        excl_subjs,
        val_action_rows,
        val_sil_existing_vids,
        train_per_class=230,
        train_silence_count=260,
        val_silence_count=12,
    )
    msrvtt_train = _collect_msrvtt_records(project, per_class=250)
    anet_train = _collect_activitynet_records(project, per_class=120)
    meva_train, meva_probe, meva_manifest = _download_and_collect_meva(project)

    pixels_dir = data_root / "pixels"
    pixels_dir.mkdir(exist_ok=True)
    final_records = []

    val_src_dir = project / "output/scratch_charades_010_context_pair/full/data"
    for r in ch_val_actions:
        src_npz = val_src_dir / r["full"]["cache"]
        if file_hash(src_npz) != r["full"]["cache_sha256"]:
            raise ValueError(f"Validation source cache mismatch: {src_npz}")
        dst_name = f"val_{r['case_id']}.npz"
        dst_npz = pixels_dir / dst_name
        shutil.copyfile(src_npz, dst_npz)
        rel_s, rel_e = _relative_event_span(r["start"], r["end"], r.get("annotated_action_interval"))
        final_records.append(
            {
                "case_id": r["case_id"],
                "video_id": r["video_id"],
                "subject": r["subject"],
                "split": "validation",
                "dataset": r["dataset"],
                "label": r["label"],
                "events": [{"start": rel_s, "end": rel_e, "caption": r["label"]}],
                "source_start": r["start"],
                "source_end": r["end"],
                "timestamps": r["timestamps"],
                "path": r["path"],
                "cache": f"pixels/{dst_name}",
                "cache_sha256": file_hash(dst_npz),
                "frame_sha256": r["frame_sha256"],
            }
        )

    existing_charades_dir = project / "output/online_lvc_011/data/charades_videos"
    charades_vid_dir = data_root / "charades_videos"
    charades_vid_dir.mkdir(exist_ok=True)
    need_charades = ch_train + ch_val_silence
    with zipfile.ZipFile(project / "data/charades_sta/Charades_v1_480.zip") as zf:
        members = {Path(n).stem: n for n in zf.namelist() if n.endswith(".mp4")}
        for r in need_charades:
            existing_v = existing_charades_dir / f"{r['video_id']}.mp4"
            if existing_v.exists() and existing_v.stat().st_size > 0:
                r["path"] = str(existing_v.resolve())
                continue
            vpath = charades_vid_dir / f"{r['video_id']}.mp4"
            if not vpath.exists():
                tmp = vpath.with_suffix(".writing")
                with zf.open(members[r["video_id"]]) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                tmp.replace(vpath)
            r["path"] = str(vpath.resolve())

    to_decode = []
    for idx, r in enumerate(ch_train):
        to_decode.append((f"TR_CH_{idx:04d}", r, "train"))
    for idx, r in enumerate(ch_val_silence):
        to_decode.append((f"VAL_SIL_{idx:03d}", r, "validation"))
    for idx, r in enumerate(msrvtt_train):
        to_decode.append((f"TR_MS_{idx:04d}", r, "train"))
    for idx, r in enumerate(anet_train):
        to_decode.append((f"TR_AN_{idx:04d}", r, "train"))
    for idx, r in enumerate(meva_train):
        to_decode.append((f"TR_MV_{idx:04d}", r, "train"))
    for idx, r in enumerate(meva_probe):
        to_decode.append((f"PR_MV_{idx:04d}", r, "meva_probe"))

    def _process_large_item(job):
        case_id, row, split_name = job
        try:
            frames, times, _ = decode_segment_frames(
                row["path"], row.get("start"), row.get("end"), num_frames=8
            )
        except Exception:
            return None
        key = digest([case_id, row["video_id"], row.get("start"), row.get("end")])[:16]
        npz_name = f"{case_id}_{key}.npz"
        npz_path = pixels_dir / npz_name
        sha, audit, fhashes = _save_pixel_cache(npz_path, frames)
        if row["label"] == "silence":
            events = []
        else:
            s_t = row.get("start") if row.get("start") is not None else times[0]
            e_t = row.get("end") if row.get("end") is not None else times[-1]
            rel_s, rel_e = _relative_event_span(
                float(s_t), float(e_t), row.get("annotated_action_interval")
            )
            events = [{"start": rel_s, "end": rel_e, "caption": row["label"]}]
        return {
            "case_id": case_id,
            "video_id": row["video_id"],
            "subject": row["subject"],
            "split": split_name,
            "dataset": row["dataset"],
            "label": row["label"],
            "events": events,
            "source_start": float(times[0]),
            "source_end": float(times[-1]),
            "timestamps": times,
            "path": row["path"],
            "cache": f"pixels/{npz_name}",
            "cache_sha256": sha,
            "frame_sha256": fhashes,
            "preprocessing": audit,
        }

    print(f"Decoding & caching {len(to_decode)} scaled segments across 4 open datasets...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        decoded_raw = list(ex.map(_process_large_item, to_decode))
    decoded = [item for item in decoded_raw if item is not None]
    if len(decoded) < len(decoded_raw):
        print(f"Skipped {len(decoded_raw) - len(decoded)} unreadable segments.", flush=True)
    final_records.extend(decoded)

    train_vids = {r["video_id"] for r in final_records if r["split"] == "train"}
    val_vids = {r["video_id"] for r in final_records if r["split"] == "validation"}
    if train_vids & val_vids:
        raise ValueError(f"Video ID overlap detected: {train_vids & val_vids}")

    source_stats = {
        "by_split_dataset": dict(
            Counter(f"{r['split']}:{r['dataset']}" for r in final_records)
        ),
        "by_split_label": dict(Counter(f"{r['split']}:{r['label']}" for r in final_records)),
        "train_total": sum(1 for r in final_records if r["split"] == "train"),
        "validation_total": sum(1 for r in final_records if r["split"] == "validation"),
        "validation_active": sum(
            1 for r in final_records if r["split"] == "validation" and r["label"] != "silence"
        ),
        "validation_silence": sum(
            1 for r in final_records if r["split"] == "validation" and r["label"] == "silence"
        ),
        "meva_probe_total": sum(1 for r in final_records if r["split"] == "meva_probe"),
    }

    manifest = {
        "format": "online-lvc-large-v1",
        "sources": [
            "charades_short_action_diagnostic",
            "charades_sta_open",
            "charades_silence",
            "msrvtt_open",
            "activitynet_open",
            "meva_open_surveillance",
        ],
        "vocabulary_sha256": file_hash(vocab_dst),
        "heldout_test_sha256": m10["test_sha256"],
        "source_stats": source_stats,
        "meva_manifest": meva_manifest,
        "records": final_records,
    }
    manifest["fingerprint"] = digest(manifest)
    atomic_json(manifest_path, manifest)
    atomic_json(data_root / "source_stats.json", source_stats)
    return manifest


class OnlineLVCDataset:
    """In-memory verified dataset returning (frames_tensor, event_targets)."""

    def __init__(self, data_root: str | Path, records: list[dict], vocab: Vocabulary, seed: int = 17):
        self.root = Path(data_root)
        self.records = records
        self.vocab = vocab
        self.seed = seed
        self._pixel_cache: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.records)

    def load_pixels(self, idx: int) -> np.ndarray:
        if idx not in self._pixel_cache:
            row = self.records[idx]
            path = self.root / row["cache"]
            if file_hash(path) != row["cache_sha256"]:
                raise ValueError(f"Cache SHA-256 mismatch at {path}")
            with np.load(path, allow_pickle=False) as z:
                arr = z["pixels"].copy()
            if arr.shape != (8, 224, 224, 3) or arr.dtype != np.uint8:
                raise ValueError(f"Unexpected cache shape/dtype: {arr.shape} {arr.dtype}")
            self._pixel_cache[idx] = arr
        return self._pixel_cache[idx]

    def order(self, epoch: int) -> list[int]:
        idx = list(range(len(self.records)))
        rng = np.random.default_rng(self.seed + epoch * 1009)
        rng.shuffle(idx)
        return idx.tolist() if hasattr(idx, "tolist") else idx

    def collate(self, indices: list[int]) -> tuple[torch.Tensor, list[list[dict]]]:
        frames_list = []
        targets_list = []
        for idx in indices:
            arr = self.load_pixels(idx)
            ten = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            frames_list.append(ten)
            evs = []
            for ev in self.records[idx]["events"]:
                toks = torch.tensor(self.vocab.encode(ev["caption"], 32), dtype=torch.long)
                evs.append({"start": float(ev["start"]), "end": float(ev["end"]), "tokens": toks})
            targets_list.append(evs)
        return torch.stack(frames_list, dim=0), targets_list
