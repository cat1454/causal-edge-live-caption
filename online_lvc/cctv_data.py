"""Extended CCTV Surveillance (MEVA + UCA/UCF-Crime) & HMDB51 Dataset Collectors."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scratch_caption.common import atomic_json, digest, file_hash, read_json

from .config import LABELS
from .data import (
    MEVA_CLIP_MAP,
    MEVA_S3_BASE,
    _download_file,
    _relative_event_span,
    _save_pixel_cache,
    decode_segment_frames,
)

# Strictly preserves ex042, ex001, ex072, ex012 as held-out `meva_probe`.
MEVA_EXTRA_MAP: dict[str, tuple[str, str]] = {
    "examples/videos/ex002-close-trunk.mp4": ("closing", "train"),
    "examples/videos/ex003-close-trunk.mp4": ("closing", "train"),
    "examples/videos/ex018-exit-through-structure.mp4": ("walking", "train"),
    "examples/videos/ex019-exit-through-structure.mp4": ("walking", "train"),
    "examples/videos/ex043-open-trunk.mp4": ("opening", "train"),
    "examples/videos/ex044-open-trunk.mp4": ("opening", "train"),
    "examples/videos/ex045-open-trunk.mp4": ("opening", "train"),
    "examples/videos/ex046-open-trunk.mp4": ("opening", "train"),
    "examples/videos/ex048-open-vehicle-door.mp4": ("opening", "train"),
    "examples/videos/ex049-open-vehicle-door.mp4": ("opening", "train"),
    "examples/videos/ex073-sit-down.mp4": ("sitting", "train"),
    # Pure vehicle CCTV background clips with zero human target actions -> `silence`
    "examples/videos/ex097-vehicle-reversing.mp4": ("silence", "train"),
    "examples/videos/ex098-vehicle-reversing.mp4": ("silence", "train"),
    "examples/videos/ex099-vehicle-reversing.mp4": ("silence", "train"),
    "examples/videos/ex100-vehicle-reversing.mp4": ("silence", "train"),
    "examples/videos/ex101-vehicle-starting.mp4": ("silence", "train"),
    "examples/videos/ex102-vehicle-starting.mp4": ("silence", "train"),
    "examples/videos/ex103-vehicle-starting.mp4": ("silence", "train"),
    "examples/videos/ex104-vehicle-starting.mp4": ("silence", "train"),
    "examples/videos/ex105-vehicle-stopping.mp4": ("silence", "train"),
    "examples/videos/ex106-vehicle-stopping.mp4": ("silence", "train"),
    "examples/videos/ex107-vehicle-stopping.mp4": ("silence", "train"),
    "examples/videos/ex108-vehicle-stopping.mp4": ("silence", "train"),
    "examples/videos/ex109-vehicle-turning-left.mp4": ("silence", "train"),
    "examples/videos/ex110-vehicle-turning-left.mp4": ("silence", "train"),
    "examples/videos/ex111-vehicle-turning-left.mp4": ("silence", "train"),
    "examples/videos/ex112-vehicle-turning-left.mp4": ("silence", "train"),
    "examples/videos/ex113-vehicle-turning-right.mp4": ("silence", "train"),
    "examples/videos/ex114-vehicle-turning-right.mp4": ("silence", "train"),
    "examples/videos/ex115-vehicle-turning-right.mp4": ("silence", "train"),
    "examples/videos/ex116-vehicle-turning-right.mp4": ("silence", "train"),
    "examples/videos/ex117-vehicle-uturn.mp4": ("silence", "train"),
    "examples/videos/ex118-vehicle-uturn.mp4": ("silence", "train"),
    "examples/videos/ex119-vehicle-uturn.mp4": ("silence", "train"),
    "examples/videos/ex120-vehicle-uturn.mp4": ("silence", "train"),
}

UCA_ACTION_PATTERNS = {
    "walking": re.compile(r"\b(walk|walking|walks|walked)\b"),
    "drinking": re.compile(r"\b(drink|drinking|drinks|drank)\b"),
    "sitting": re.compile(r"\b(sit|sitting|sits|sat)\b"),
    "eating": re.compile(r"\b(eat|eating|eats|ate)\b"),
    "opening": re.compile(r"\b(open|opening|opens|opened)\b"),
    "closing": re.compile(r"\b(close|closing|closes|closed)\b"),
}

UCA_HUMAN_PATTERN = re.compile(
    r"\b(person|people|man|men|woman|women|boy|girl|lady|guy|child|kid|"
    r"pedestrian|customer|clerk|employee|staff|suspect|thief|victim|driver|passenger)\b"
)

HMDB51_CLASS_MAP = {
    "walk": "walking",
    "drink": "drinking",
    "sit": "sitting",
    "eat": "eating",
}


def download_and_decode_meva_extra(project: Path, data_root: Path) -> list[dict]:
    """Download remaining MEVA public CCTV example clips and decode into `data_root/pixels`."""
    meva_root = project / "data/meva_open"
    pixels_dir = data_root / "pixels"
    pixels_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for idx, (s3_key, (label, split_name)) in enumerate(MEVA_EXTRA_MAP.items()):
        if s3_key in MEVA_CLIP_MAP:
            continue
        local_vid = meva_root / "videos" / Path(s3_key).name
        try:
            _download_file(f"{MEVA_S3_BASE}/{s3_key}", local_vid, timeout=30)
            jobs.append((f"TR_MVX_{idx:03d}", str(local_vid.resolve()), label, split_name, s3_key))
        except Exception as exc:
            print(f"MEVA extra skip {s3_key}: {exc}", flush=True)

    def _decode(job):
        case_id, path_str, label, split_name, s3_key = job
        vid_id = f"mevax_{Path(path_str).stem}"
        try:
            frames, times, _ = decode_segment_frames(path_str, None, None, num_frames=8)
        except Exception:
            return None
        key = digest([case_id, vid_id, s3_key])[:16]
        npz_name = f"{case_id}_{key}.npz"
        sha, audit, fhashes = _save_pixel_cache(pixels_dir / npz_name, frames)
        if label == "silence":
            events = []
        else:
            rel_s, rel_e = _relative_event_span(float(times[0]), float(times[-1]), None)
            events = [{"start": rel_s, "end": rel_e, "caption": label}]
        return {
            "case_id": case_id,
            "video_id": vid_id,
            "subject": vid_id,
            "split": split_name,
            "dataset": "meva_open_surveillance",
            "label": label,
            "events": events,
            "source_start": float(times[0]),
            "source_end": float(times[-1]),
            "timestamps": times,
            "path": path_str,
            "cache": f"pixels/{npz_name}",
            "cache_sha256": sha,
            "frame_sha256": fhashes,
            "preprocessing": audit,
        }

    with ThreadPoolExecutor(max_workers=6) as ex:
        res = [r for r in ex.map(_decode, jobs) if r is not None]
    print(f"MEVA extra CCTV decoded: {len(res)} segments", flush=True)
    return res


def _index_video_tree(root: Path, extensions: tuple[str, ...]) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    if not root.exists():
        return mapping
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in extensions:
            mapping[p.stem] = p
    return mapping


def _collect_uca_jobs(
    uca_dir: Path,
    ucf_video_root: Path,
    train_caps: dict[str, int] | None = None,
    train_silence_cap: int = 400,
    val_active_cap: int = 36,
    val_silence_cap: int = 24,
) -> list[tuple]:
    """Collect balanced real-CCTV active and silence jobs from UCA + UCF-Crime videos."""
    video_map = _index_video_tree(ucf_video_root, (".mp4", ".avi"))
    if not video_map:
        print(f"No UCF-Crime videos found under {ucf_video_root}", flush=True)
        return []

    if train_caps is None:
        train_caps = {
            "walking": 260,
            "opening": 220,
            "sitting": 130,
            "closing": 60,
            "eating": 30,
            "drinking": 30,
        }

    def _gather_from_json(json_path: Path, is_val: bool):
        data = read_json(json_path)
        active_by_lbl: dict[str, list[tuple]] = defaultdict(list)
        silence_cands: list[tuple] = []
        for vid, info in data.items():
            vpath = video_map.get(vid)
            if vpath is None:
                continue
            dur = float(info.get("duration") or 0.0)
            for seg_idx, (ts, sent) in enumerate(
                zip(info.get("timestamps", []), info.get("sentences", []))
            ):
                s0, e0 = float(ts[0]), float(ts[1])
                if e0 - s0 < 1.2 or (dur > 0 and s0 >= dur):
                    continue
                low = sent.lower()
                matched = [lbl for lbl, pat in UCA_ACTION_PATTERNS.items() if pat.search(low)]
                mid = 0.5 * (s0 + e0)
                win_s = round(max(0.0, mid - 2.0), 3)
                win_e = round(min(dur if dur > 0 else mid + 2.0, win_s + 4.0), 3)
                if win_e - win_s < 1.2:
                    continue
                if len(matched) == 1 and UCA_HUMAN_PATTERN.search(low):
                    active_by_lbl[matched[0]].append(
                        (
                            f"UCA_{'VAL' if is_val else 'TR'}_{vid}_{seg_idx:02d}",
                            vid,
                            str(vpath),
                            win_s,
                            win_e,
                            [s0, e0],
                            matched[0],
                            "cctv_val" if is_val else "train",
                            "uca_cctv_surveillance",
                        )
                    )
                elif len(matched) == 0:
                    silence_cands.append(
                        (
                            f"UCA_{'VSIL' if is_val else 'TSIL'}_{vid}_{seg_idx:02d}",
                            vid,
                            str(vpath),
                            win_s,
                            win_e,
                            None,
                            "silence",
                            "cctv_val" if is_val else "train",
                            "uca_cctv_silence",
                        )
                    )
        return active_by_lbl, silence_cands

    jobs: list[tuple] = []
    used_train_vids: set[str] = set()
    used_val_vids: set[str] = set()

    # Reserve UCFCrime_Val videos strictly for cctv_val first
    val_path = uca_dir / "UCFCrime_Val.json"
    if val_path.exists():
        val_act, val_sil = _gather_from_json(val_path, is_val=True)
        for vlist in val_act.values():
            for row in vlist:
                used_val_vids.add(row[1])
        for row in val_sil:
            used_val_vids.add(row[1])

        picked_val_act = []
        round_idx = 0
        while len(picked_val_act) < val_active_cap:
            added = False
            for lbl in LABELS:
                cands = sorted(val_act[lbl], key=lambda x: digest(["uca_val", x[0]]))
                if round_idx < len(cands):
                    picked_val_act.append(cands[round_idx])
                    added = True
                    if len(picked_val_act) >= val_active_cap:
                        break
            if not added:
                break
            round_idx += 1
        jobs.extend(picked_val_act)

        sil_picked = []
        seen_sv: set[str] = set()
        for row in sorted(val_sil, key=lambda x: digest(["uca_vsil", x[0]])):
            if row[1] not in seen_sv:
                sil_picked.append(row)
                seen_sv.add(row[1])
                if len(sil_picked) >= val_silence_cap:
                    break
        jobs.extend(sil_picked)

    # Train CCTV segments from UCFCrime_Train.json + UCFCrime_Test.json (disjoint from Val)
    train_act_all: dict[str, list[tuple]] = defaultdict(list)
    train_sil_all: list[tuple] = []
    for jname in ("UCFCrime_Train.json", "UCFCrime_Test.json"):
        jp = uca_dir / jname
        if not jp.exists():
            continue
        act_m, sil_m = _gather_from_json(jp, is_val=False)
        for lbl, rows in act_m.items():
            for row in rows:
                if row[1] not in used_val_vids:
                    train_act_all[lbl].append(row)
        for row in sil_m:
            if row[1] not in used_val_vids:
                train_sil_all.append(row)

    for lbl in LABELS:
        cands = sorted(train_act_all[lbl], key=lambda x: digest(["uca_tr", x[0]]))
        taken = 0
        vid_cnt: Counter = Counter()
        # Allow up to 3 segments per video for common classes, unlimited for rare classes
        max_per_vid = 6 if lbl in ("drinking", "eating", "closing") else 3
        for row in cands:
            if vid_cnt[row[1]] >= max_per_vid:
                continue
            jobs.append(row)
            vid_cnt[row[1]] += 1
            used_train_vids.add(row[1])
            taken += 1
            if taken >= train_caps.get(lbl, 200):
                break

    # Real Normal_Videos_for_Event_Recognition clips + UCA empty CCTV intervals for silence
    norm_vids = [p for stem, p in sorted(video_map.items()) if stem.startswith("Normal_Videos")]
    for idx, vp in enumerate(norm_vids):
        jobs.append(
            (
                f"UCF_NORM_{idx:03d}",
                vp.stem,
                str(vp),
                None,
                None,
                None,
                "silence",
                "train",
                "uca_cctv_silence",
            )
        )

    sil_taken = len(norm_vids)
    sil_vid_cnt: Counter = Counter()
    for row in sorted(train_sil_all, key=lambda x: digest(["uca_tsil", x[0]])):
        if sil_taken >= train_silence_cap:
            break
        if sil_vid_cnt[row[1]] >= 2:
            continue
        jobs.append(row)
        sil_vid_cnt[row[1]] += 1
        sil_taken += 1

    return jobs


def _collect_hmdb51_jobs(hmdb_root: Path, per_class: int = 100) -> list[tuple]:
    """Collect HMDB51 clips for walk, drink, sit, eat (especially boosting rare drinking/eating)."""
    if not hmdb_root.exists():
        return []
    jobs = []
    # Find directory named `hmdb51_org` or direct class dirs
    base = hmdb_root / "hmdb51_org"
    if not base.exists():
        candidates = list(hmdb_root.rglob("drink"))
        if candidates:
            base = candidates[0].parent
        else:
            return []

    for hmdb_cls, target_lbl in HMDB51_CLASS_MAP.items():
        cls_dir = base / hmdb_cls
        if not cls_dir.exists():
            continue
        vids = sorted(
            [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in (".avi", ".mp4")],
            key=lambda p: digest(["hmdb51", p.name]),
        )
        for idx, vp in enumerate(vids[:per_class]):
            jobs.append(
                (
                    f"HMDB_{hmdb_cls}_{idx:03d}",
                    f"hmdb_{vp.stem}",
                    str(vp),
                    None,
                    None,
                    None,
                    target_lbl,
                    "train",
                    "hmdb51_open",
                )
            )
    return jobs


def augment_manifest_with_kaggle_sources(
    data_root: Path,
    uca_dir: Path | None = None,
    ucf_video_root: Path | None = None,
    hmdb_root: Path | None = None,
) -> dict:
    """Append Kaggle-mounted UCA CCTV + HMDB51 decoded `.npz` records to an existing manifest."""
    manifest_path = data_root / "manifest.json"
    manifest = read_json(manifest_path)
    existing_cases = {r["case_id"] for r in manifest["records"]}
    pixels_dir = data_root / "pixels"
    pixels_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple] = []
    if uca_dir and ucf_video_root and uca_dir.exists() and ucf_video_root.exists():
        jobs.extend(_collect_uca_jobs(uca_dir, ucf_video_root))
    if hmdb_root and hmdb_root.exists():
        jobs.extend(_collect_hmdb51_jobs(hmdb_root, per_class=100))

    jobs = [j for j in jobs if j[0] not in existing_cases]
    print(f"Decoding {len(jobs)} new Kaggle CCTV + HMDB51 segments...", flush=True)

    def _decode_job(job):
        case_id, vid_id, path_str, s_t, e_t, ann_iv, label, split_name, ds_name = job
        try:
            frames, times, _ = decode_segment_frames(path_str, s_t, e_t, num_frames=8)
        except Exception:
            return None
        key = digest([case_id, vid_id, s_t, e_t])[:16]
        npz_name = f"{case_id}_{key}.npz"
        sha, audit, fhashes = _save_pixel_cache(pixels_dir / npz_name, frames)
        if label == "silence":
            events = []
        else:
            st = float(s_t) if s_t is not None else float(times[0])
            en = float(e_t) if e_t is not None else float(times[-1])
            rel_s, rel_e = _relative_event_span(st, en, ann_iv)
            events = [{"start": rel_s, "end": rel_e, "caption": label}]
        return {
            "case_id": case_id,
            "video_id": vid_id,
            "subject": vid_id,
            "split": split_name,
            "dataset": ds_name,
            "label": label,
            "events": events,
            "source_start": float(times[0]),
            "source_end": float(times[-1]),
            "timestamps": times,
            "path": path_str,
            "cache": f"pixels/{npz_name}",
            "cache_sha256": sha,
            "frame_sha256": fhashes,
            "preprocessing": audit,
        }

    if jobs:
        with ThreadPoolExecutor(max_workers=8) as ex:
            new_recs = [r for r in ex.map(_decode_job, jobs) if r is not None]
        manifest["records"].extend(new_recs)

    recs = manifest["records"]
    source_stats = {
        "by_split_dataset": dict(Counter(f"{r['split']}:{r['dataset']}" for r in recs)),
        "by_split_label": dict(Counter(f"{r['split']}:{r['label']}" for r in recs)),
        "train_total": sum(1 for r in recs if r["split"] == "train"),
        "validation_total": sum(1 for r in recs if r["split"] == "validation"),
        "validation_active": sum(
            1 for r in recs if r["split"] == "validation" and r["label"] != "silence"
        ),
        "validation_silence": sum(
            1 for r in recs if r["split"] == "validation" and r["label"] == "silence"
        ),
        "cctv_val_total": sum(1 for r in recs if r["split"] == "cctv_val"),
        "meva_probe_total": sum(1 for r in recs if r["split"] == "meva_probe"),
    }
    manifest["source_stats"] = source_stats
    manifest["sources"] = sorted({r["dataset"] for r in recs})
    manifest["fingerprint"] = digest({k: v for k, v in manifest.items() if k != "fingerprint"})
    atomic_json(manifest_path, manifest)
    atomic_json(data_root / "source_stats.json", source_stats)
    print(f"Mega dataset finalized: {json.dumps(source_stats, indent=2)}", flush=True)
    return manifest
