"""Full-Sentence Online Live Video Captioning Dataset Builder (Charades-STA + MSR-VTT + ActivityNet + MEVA + UCA CCTV).

Builds a unified, zero-leakage multi-source dataset where every active segment carries
full natural-language English descriptions (5..28 words) and every background segment
carries `events = []` (`silence`) for training & evaluating Online LVC with BLEU-1..4,
METEOR, ROUGE-L, CIDEr, and Online Live Score (LS / wLS).
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from scratch_caption.common import atomic_json, digest, read_json

from .cctv_data import _index_video_tree
from .data import _relative_event_span, _save_pixel_cache, decode_segment_frames
from .metrics import tokenize_caption

MEVA_SENTENCE_MAP: dict[str, str] = {
    "open-facility-door": "a person opens a facility door outside a building",
    "close-facility-door": "a person closes a facility door outside a building",
    "open-vehicle-door": "a person opens the door of a parked vehicle outdoors",
    "close-vehicle-door": "a person closes the door of a parked vehicle outdoors",
    "open-trunk": "a person opens the trunk of a parked car",
    "close-trunk": "a person closes the trunk of a parked car",
    "exit-through-structure": "a person walks out through the entrance of a building",
    "enter-through-structure": "a person walks through the doorway into a building",
    "sit-down": "a person sits down outdoors near a building",
    "stand-up": "a person stands up and starts walking outdoors",
    "walk": "a person walks across an outdoor parking area",
}

_SPACE_RE = re.compile(r"\s+")
_DOTS_RE = re.compile(r"\.{2,}")


def clean_sentence(text: str, max_words: int = 28) -> str:
    """Normalize raw dataset annotation into a clean English caption sentence."""
    s = str(text or "").strip()
    s = _DOTS_RE.sub(".", s)
    s = s.replace("\n", " ").replace("\r", " ")
    s = _SPACE_RE.sub(" ", s).strip(" .;,")
    if not s:
        return ""
    words = s.split()
    if len(words) > max_words:
        # Prefer cutting at sentence boundary if present within budget
        first_sent = s.split(". ")[0].strip(" .;,")
        if 4 <= len(first_sent.split()) <= max_words:
            s = first_sent
        else:
            s = " ".join(words[:max_words]).rstrip(",;:")
    return s.lower()


def _meva_sentence_from_path(path_str: str, fallback_label: str) -> str:
    stem = Path(path_str).stem.lower()
    for slug, sent in MEVA_SENTENCE_MAP.items():
        if slug in stem:
            return sent
    if fallback_label == "silence":
        return ""
    return f"a person is {fallback_label} in an outdoor surveillance area"


def build_base_sentence_map(project_root: Path, out_json: Path) -> dict[str, Any]:
    """Recover original full-sentence references for all pre-decoded base clips (`pbl6_large_data`)."""
    manifest = read_json(project_root / "output/pbl6_large_data/data/manifest.json")

    # 1. Charades-STA timestamped sentences
    csta_map: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    for fn in ("charades_sta_train.txt", "charades_sta_test.txt"):
        p = project_root / "data/charades_sta/annotations" / fn
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "##" not in line:
                continue
            head, sent = line.split("##", 1)
            parts = head.strip().split()
            if len(parts) == 3:
                cs = clean_sentence(sent)
                if len(cs.split()) >= 3:
                    csta_map[parts[0]].append((float(parts[1]), float(parts[2]), cs))

    # 2. Charades v1 CSV descriptions fallback
    ch_desc: dict[str, list[str]] = {}
    for fn in ("Charades_v1_train.csv", "Charades_v1_test.csv"):
        p = project_root / "data/charades_sta/annotations" / fn
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for row in csv.DictReader(f):
                vid = row.get("id", "").strip()
                desc = row.get("descriptions", "").strip()
                if vid and desc:
                    sents = [clean_sentence(x) for x in desc.split(";")]
                    sents = [x for x in sents if len(x.split()) >= 4]
                    if sents:
                        ch_desc[vid] = sents[:4]

    # 3. ActivityNet timestamped captions from public_scene_captions.jsonl
    anet_map: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    psc_path = project_root / "data/public_scene_captions.jsonl"
    if psc_path.exists():
        for line in psc_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            sid = str(d.get("source_id") or "")
            cap = clean_sentence(d.get("caption") or "")
            if sid and len(cap.split()) >= 4:
                anet_map[sid].append(
                    (float(d.get("start_sec") or 0.0), float(d.get("end_sec") or 0.0), cap)
                )

    msrvtt_dir = project_root / "data/scratch_msrvtt/audit"

    case_to_sents: dict[str, list[str]] = {}
    stats: Counter = Counter()
    for rec in manifest["records"]:
        cid = rec["case_id"]
        ds = rec["dataset"]
        vid = rec["video_id"]
        lbl = rec["label"]
        if lbl == "silence":
            case_to_sents[cid] = []
            stats[f"{ds}:silence"] += 1
            continue

        s0 = float(rec.get("source_start") or 0.0)
        e0 = float(rec.get("source_end") or 0.0)
        sents: list[str] = []

        if ds in ("charades_short_action_diagnostic", "charades_sta_open"):
            if vid in csta_map:
                # Pick sentences with best temporal overlap with [s0, e0]
                ranked = sorted(
                    csta_map[vid],
                    key=lambda x: (
                        max(0.0, min(e0, x[1]) - max(s0, x[0])),
                        -abs(0.5 * (x[0] + x[1]) - 0.5 * (s0 + e0)),
                    ),
                    reverse=True,
                )
                for _rs, _re, txt in ranked:
                    if txt not in sents:
                        sents.append(txt)
                    if len(sents) >= 3:
                        break
            if not sents and vid in ch_desc:
                sents = list(ch_desc[vid][:3])
        elif ds == "msrvtt_open":
            mp = msrvtt_dir / f"{vid}.json"
            if mp.exists():
                d = json.loads(mp.read_text(encoding="utf-8", errors="ignore"))
                raw_caps = d.get("captions") or d.get("sentences") or []
                for c in raw_caps:
                    cs = clean_sentence(c)
                    if len(cs.split()) >= 4 and cs not in sents:
                        sents.append(cs)
                    if len(sents) >= 5:
                        break
        elif ds == "activitynet_open":
            # vid format: anet_v_<11chars>_<idx> -> extract v_<11chars>
            raw_id = vid[5:] if vid.startswith("anet_") else vid
            base_sid = raw_id.rsplit("_", 1)[0] if "_" in raw_id else raw_id
            cands = anet_map.get(base_sid) or anet_map.get(raw_id) or []
            if cands:
                ranked = sorted(
                    cands,
                    key=lambda x: (
                        max(0.0, min(e0, x[1]) - max(s0, x[0])),
                        -abs(0.5 * (x[0] + x[1]) - 0.5 * (s0 + e0)),
                    ),
                    reverse=True,
                )
                for _rs, _re, txt in ranked:
                    if txt not in sents:
                        sents.append(txt)
                    if len(sents) >= 2:
                        break
        elif ds == "meva_open_surveillance":
            sents = [_meva_sentence_from_path(rec.get("path", ""), lbl)]

        if not sents:
            sents = [f"a person is {lbl} in the scene"]
            stats[f"{ds}:fallback"] += 1
        else:
            stats[f"{ds}:recovered"] += 1
        case_to_sents[cid] = sents

    payload = {
        "format": "pbl6-base-sentence-map-v1",
        "total_cases": len(case_to_sents),
        "stats": dict(stats),
        "cases": case_to_sents,
    }
    atomic_json(out_json, payload)
    return payload


def _find_non_event_gaps(duration: float, timestamps: list[list[float]], min_gap: float = 4.2) -> list[tuple[float, float]]:
    """Find quiet non-overlapping intervals >= min_gap seconds outside all annotated UCA events."""
    if duration < min_gap:
        return []
    spans = sorted((max(0.0, float(a)), min(duration, float(b))) for a, b in timestamps if float(b) > float(a))
    merged: list[tuple[float, float]] = []
    for s, e in spans:
        if not merged or s > merged[-1][1]:
            merged.append((s, e))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))

    gaps: list[tuple[float, float]] = []
    cur = 0.0
    for s, e in merged:
        if s - cur >= min_gap:
            gaps.append((cur, s))
        cur = max(cur, e)
    if duration - cur >= min_gap:
        gaps.append((cur, duration))
    return gaps


def collect_uca_full_sentence_jobs(
    uca_dir: Path,
    ucf_video_root: Path,
    train_active_cap: int = 2400,
    train_silence_cap: int = 300,
    val_active_cap: int = 96,
    val_silence_cap: int = 24,
    max_train_per_vid: int = 4,
    max_train_sil_per_vid: int = 1,
) -> list[tuple]:
    """Collect diverse full-sentence CCTV active + quiet-gap silence jobs from UCA + UCF-Crime."""
    video_map = _index_video_tree(ucf_video_root, (".mp4", ".avi"))
    if not video_map:
        print(f"[SENT] No UCF-Crime videos found under {ucf_video_root}", flush=True)
        return []

    def _gather(json_path: Path, split_name: str, blocked_vids: set[str]):
        data = read_json(json_path)
        by_video: dict[str, list[tuple]] = defaultdict(list)
        sil_by_video: dict[str, list[tuple]] = defaultdict(list)

        for vid, info in data.items():
            if vid in blocked_vids:
                continue
            vpath = video_map.get(vid)
            if vpath is None:
                continue
            dur = float(info.get("duration") or 0.0)
            ts_list = info.get("timestamps", [])
            sent_list = info.get("sentences", [])

            for seg_idx, (ts, raw_sent) in enumerate(zip(ts_list, sent_list)):
                s0, e0 = float(ts[0]), float(ts[1])
                if e0 - s0 < 1.4 or (dur > 0 and s0 >= dur):
                    continue
                sent = clean_sentence(raw_sent, max_words=28)
                n_w = len(sent.split())
                if n_w < 5 or n_w > 28:
                    continue
                mid = 0.5 * (s0 + e0)
                win_s = round(max(0.0, mid - 2.0), 3)
                win_e = round(min(dur if dur > 0 else mid + 2.0, win_s + 4.0), 3)
                if win_e - win_s < 1.4:
                    continue
                by_video[vid].append(
                    (
                        f"UCAS_{split_name}_{vid}_{seg_idx:03d}",
                        vid,
                        str(vpath),
                        win_s,
                        win_e,
                        [s0, e0],
                        [sent],
                        split_name,
                        "uca_cctv_sentences",
                    )
                )

            for g_i, (gs, ge) in enumerate(_find_non_event_gaps(dur, ts_list, min_gap=4.2)):
                mid = 0.5 * (gs + ge)
                ws = round(max(gs, mid - 2.0), 3)
                we = round(min(ge, ws + 4.0), 3)
                if we - ws >= 2.0:
                    sil_by_video[vid].append(
                        (
                            f"UCAS_SIL_{split_name}_{vid}_{g_i:02d}",
                            vid,
                            str(vpath),
                            ws,
                            we,
                            None,
                            [],
                            split_name,
                            "uca_cctv_silence",
                        )
                    )
        return by_video, sil_by_video

    def _round_robin_pick(by_vid: dict[str, list[tuple]], cap: int, max_per_vid: int, salt: str) -> list[tuple]:
        ordered_vids = sorted(by_vid.keys(), key=lambda v: digest([salt, v]))
        picked: list[tuple] = []
        for r_idx in range(max_per_vid):
            for vid in ordered_vids:
                cands = sorted(by_vid[vid], key=lambda x: digest([salt, x[0]]))
                if r_idx < len(cands):
                    picked.append(cands[r_idx])
                    if len(picked) >= cap:
                        return picked
        return picked

    jobs: list[tuple] = []
    val_vids: set[str] = set()

    # 1. Strictly reserve UCFCrime_Val videos for unseen CCTV full-sentence validation
    val_json = uca_dir / "UCFCrime_Val.json"
    if val_json.exists():
        v_act, v_sil = _gather(val_json, "cctv_sent_val", blocked_vids=set())
        val_vids.update(v_act.keys())
        val_vids.update(v_sil.keys())
        picked_va = _round_robin_pick(v_act, val_active_cap, max_per_vid=1, salt="uca_sent_val_act")
        picked_vs = _round_robin_pick(v_sil, val_silence_cap, max_per_vid=1, salt="uca_sent_val_sil")
        jobs.extend(picked_va)
        jobs.extend(picked_vs)
        print(f"[SENT] Selected UCA cctv_sent_val: {len(picked_va)} active + {len(picked_vs)} silence", flush=True)

    # 2. Collect diverse full-sentence CCTV train clips strictly disjoint from val videos
    tr_json = uca_dir / "UCFCrime_Train.json"
    if tr_json.exists():
        t_act, t_sil = _gather(tr_json, "train", blocked_vids=val_vids)
        picked_ta = _round_robin_pick(
            t_act, train_active_cap, max_per_vid=max_train_per_vid, salt="uca_sent_tr_act"
        )
        picked_ts = _round_robin_pick(
            t_sil, train_silence_cap, max_per_vid=max_train_sil_per_vid, salt="uca_sent_tr_sil"
        )
        jobs.extend(picked_ta)
        jobs.extend(picked_ts)
        print(f"[SENT] Selected UCA train: {len(picked_ta)} active + {len(picked_ts)} silence", flush=True)

    return jobs


def decode_sentence_jobs(jobs: list[tuple], data_root: Path, max_workers: int = 8) -> list[dict]:
    pixels_dir = data_root / "pixels"
    pixels_dir.mkdir(parents=True, exist_ok=True)

    def _run(job):
        case_id, vid_id, path_str, win_s, win_e, ev_span, sentences, split_name, ds_name = job
        try:
            frames, times, _ = decode_segment_frames(path_str, win_s, win_e, num_frames=8)
        except Exception:
            return None
        key = digest([case_id, vid_id, ds_name])[:16]
        npz_name = f"{case_id}_{key}.npz"
        sha, audit, fhashes = _save_pixel_cache(pixels_dir / npz_name, frames)
        if not sentences:
            events = []
            lbl = "silence"
        else:
            rel_s, rel_e = _relative_event_span(float(times[0]), float(times[-1]), tuple(ev_span) if ev_span else None)
            events = [{"start": rel_s, "end": rel_e, "caption": sentences[0]}]
            lbl = "active"
        return {
            "case_id": case_id,
            "video_id": vid_id,
            "subject": vid_id,
            "split": split_name,
            "dataset": ds_name,
            "label": lbl,
            "sentences": sentences,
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

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        rows = [r for r in ex.map(_run, jobs) if r is not None]
    print(f"[SENT] Decoded {len(rows)}/{len(jobs)} UCA full-sentence clips.", flush=True)
    return rows


def build_sentence_vocabulary(train_records: list[dict], min_freq: int = 2, max_vocab: int = 3500) -> dict:
    """Build word vocabulary strictly from train-split full sentences (zero val leakage)."""
    counts: Counter = Counter()
    for rec in train_records:
        for sent in rec.get("sentences", []):
            counts.update(tokenize_caption(sent))
    specials = ["<pad>", "<bos>", "<eos>", "<unk>"]
    kept = [w for w, c in counts.most_common(max_vocab - len(specials)) if c >= min_freq and w not in specials]
    words = specials + sorted(kept)
    return {"words": words, "size": len(words), "min_freq": min_freq}


def prepare_full_sentence_manifest(
    base_manifest: dict,
    data_root: Path,
    base_sentence_map_path: Path,
    uca_dir: Path | None = None,
    ucf_video_root: Path | None = None,
    train_uca_active_cap: int = 2400,
    train_uca_silence_cap: int = 300,
    val_uca_active_cap: int = 96,
    val_uca_silence_cap: int = 24,
    max_train_per_vid: int = 4,
    max_train_sil_per_vid: int = 1,
    max_vocab: int = 3500,
) -> tuple[dict, dict]:
    """Assemble full-sentence manifest + train-only vocabulary JSON."""
    smap = read_json(base_sentence_map_path)["cases"]
    records: list[dict] = []

    for rec in base_manifest["records"]:
        r = dict(rec)
        cid = r["case_id"]
        if r["label"] == "silence":
            r["sentences"] = []
            r["events"] = []
            records.append(r)
            continue

        sents = smap.get(cid)
        if not sents:
            if r["dataset"] == "meva_open_surveillance":
                sents = [_meva_sentence_from_path(r.get("path", ""), r["label"])]
            else:
                sents = [f"a person is {r['label']} in the scene"]
        sents = [clean_sentence(s) for s in sents if clean_sentence(s)]
        if not sents:
            continue
        r["sentences"] = sents
        r["events"] = [
            {
                "start": float(r["events"][0]["start"]) if r.get("events") else 0.05,
                "end": float(r["events"][0]["end"]) if r.get("events") else 0.95,
                "caption": sents[0],
            }
        ]
        records.append(r)

    # Append decoded UCA CCTV full-sentence train & unseen cctv_sent_val clips when mounted
    if uca_dir and ucf_video_root and uca_dir.exists() and ucf_video_root.exists():
        uca_jobs = collect_uca_full_sentence_jobs(
            uca_dir=uca_dir,
            ucf_video_root=ucf_video_root,
            train_active_cap=train_uca_active_cap,
            train_silence_cap=train_uca_silence_cap,
            val_active_cap=val_uca_active_cap,
            val_silence_cap=val_uca_silence_cap,
            max_train_per_vid=max_train_per_vid,
            max_train_sil_per_vid=max_train_sil_per_vid,
        )
        records.extend(decode_sentence_jobs(uca_jobs, data_root, max_workers=8))

    # Recompute stats & build train-only vocabulary
    by_split_ds: Counter = Counter()
    for r in records:
        kind = "silence" if not r.get("sentences") else "active"
        by_split_ds[f"{r['split']}:{r['dataset']}:{kind}"] += 1

    train_rows = [r for r in records if r["split"] == "train"]
    vocab_dict = build_sentence_vocabulary(train_rows, min_freq=2, max_vocab=max_vocab)
    atomic_json(data_root / "sentence_vocabulary.json", vocab_dict)

    manifest_out = {
        "format": "online-lvc-full-sentence-v1",
        "vocab_size": vocab_dict["size"],
        "source_stats": {
            "by_split_dataset": dict(by_split_ds),
            "train_total": len(train_rows),
            "train_active": sum(1 for r in train_rows if r.get("sentences")),
            "train_silence": sum(1 for r in train_rows if not r.get("sentences")),
            "val_charades_total": sum(1 for r in records if r["split"] == "validation"),
            "val_cctv_total": sum(1 for r in records if r["split"] == "cctv_sent_val"),
        },
        "records": records,
    }
    atomic_json(data_root / "sentence_manifest.json", manifest_out)
    return manifest_out, vocab_dict
