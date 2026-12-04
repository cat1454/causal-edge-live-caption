"""Run 020 — Hierarchical OnlineLVC-Chapter-Scratch (100% From-Scratch, 0 Pretrain) Trainer & Evaluator.

Trains `OnlineLVCChapterScratch` (Modules 2-4: GroupNorm ResNet-18 + CausalTSM + FrameDiffStem +
2D-NMS Multi-Peak ROI + Causal Temporal Transformer + OnlineTokenMemory + Learned Event Boundary
Head + 3-Layer Weight-Tied Chapter Title Transformer Decoder + Symmetric InfoNCE + Visual BoW)
jointly on ALL 6 real data sources (UCA + ActivityNet + MSR-VTT + Charades-STA + MEVA + HMDB51)
with maximally expanded train-only vocabulary and real multi-event boundary labels.

Evaluates:
  - Event Boundary F1 (`±2s, ±4s, ±6s`) & Chapter Segment F1 (`tIoU=0.3, 0.5, 0.7`) vs Heuristic Baseline
  - Full-Sentence & Chapter Captioning: BLEU-1..4, METEOR, ROUGE-L, CIDEr
  - Online Streaming Metrics: LS, wLS, hLS, hwLS, Silence Specificity, Latency p50/p95, Peak VRAM
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import numpy as np
import torch
from torch import nn

from online_lvc.chapter_data import (
    decode_jpeg_pack_to_frames,
    encode_frames_to_jpeg_pack,
    load_clip_npz_as_rgb,
)
from online_lvc.chapter_scratch import (
    OnlineLVCChapterScratch,
    build_chapter_scratch_model,
)
from online_lvc.config import LVCConfig
from online_lvc.metrics import (
    LiveScoreEvaluator,
    compute_boundary_f1,
    compute_caption_corpus_metrics,
    compute_chapter_localization_metrics,
    tokenize_caption,
)
from online_lvc.pbl6_models import VideoAugmentor
from online_lvc.run020_hard_pairs import colocate_pairs, hard_mask, load_fixed_camera, review_pairs
from online_lvc.run020_cafe import (
    load_cafe_overlay,
    mix_cafe_into_batches,
    mix_supplemental_balanced,
    require_original_run020,
)
from scratch_caption.common import atomic_checkpoint, atomic_json, file_hash, read_json, seed_everything
from scratch_caption.data import Vocabulary


class CompactMediaStore:
    """Memory-efficient RAM cache holding JPEG-compressed byte packs (~55 KB/clip, ~1.5 GB for 25k clips)."""

    def __init__(self, data_root: Path, records: list[dict], preload: bool = True, workers: int = 8):
        self.data_root = data_root
        self.records = records
        self._packs: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(records)
        if preload and records:
            t0 = time.monotonic()

            def _load_pack(idx: int) -> tuple[int, tuple[np.ndarray, np.ndarray]]:
                p = self.data_root / self.records[idx]["cache"]
                with np.load(p, allow_pickle=False) as d:
                    if "jpeg_bytes" in d.files and "jpeg_offsets" in d.files:
                        return idx, (np.array(d["jpeg_bytes"], dtype=np.uint8), np.array(d["jpeg_offsets"], dtype=np.int32))
                    key = "pixels" if "pixels" in d.files else d.files[0]
                    arr = np.array(d[key], dtype=np.uint8)
                return idx, encode_frames_to_jpeg_pack(arr, quality=90)

            with ThreadPoolExecutor(max_workers=workers) as ex:
                for idx, pack in ex.map(_load_pack, range(len(records))):
                    self._packs[idx] = pack
            total_mb = sum(p[0].nbytes for p in self._packs if p is not None) / (1024 * 1024)
            print(
                f"[STORE] Preloaded {len(records)} items as compact JPEG packs ({total_mb:.1f} MB RAM) in {time.monotonic() - t0:.1f}s",
                flush=True,
            )

    def __len__(self) -> int:
        return len(self.records)

    def get_frames(self, idx: int) -> np.ndarray:
        pack = self._packs[idx]
        if pack is not None:
            return decode_jpeg_pack_to_frames(pack[0], pack[1], size=224)
        return load_clip_npz_as_rgb(self.data_root / self.records[idx]["cache"], size=224)

    def get_batch_frames(self, indices: list[int], executor: ThreadPoolExecutor | None = None) -> np.ndarray:
        if executor is not None and len(indices) >= 4:
            arrs = list(executor.map(self.get_frames, indices))
        else:
            arrs = [self.get_frames(i) for i in indices]
        return np.stack(arrs, axis=0)


def _encode_sentence_batch(sentences: list[str | None], vocab: Vocabulary, max_len: int = 32) -> torch.Tensor:
    rows = []
    lookup = vocab.lookup
    for s in sentences:
        if not s:
            rows.append([0] * max_len)
        else:
            toks = [1] + [lookup.get(w, 3) for w in tokenize_caption(s)[: max_len - 2]] + [2]
            toks += [0] * (max_len - len(toks))
            rows.append(toks)
    return torch.tensor(rows, dtype=torch.long)


def _encode_bow_batch(sentences: list[str | None], bow_lookup: dict[str, int], bow_size: int) -> torch.Tensor:
    mat = torch.zeros((len(sentences), bow_size), dtype=torch.float32)
    if bow_size <= 0:
        return mat
    for i, s in enumerate(sentences):
        if not s:
            continue
        for w in tokenize_caption(s):
            idx = bow_lookup.get(w)
            if idx is not None:
                mat[i, idx] = 1.0
    return mat


def _lr_factor(step: int, total_steps: int, warm_ratio: float = 0.06) -> float:
    warm = max(1, int(math.ceil(total_steps * warm_ratio)))
    if step < warm:
        return float(step + 1) / float(warm)
    prog = min(1.0, float(step - warm) / float(max(1, total_steps - warm)))
    return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))


def make_run020_clip_batches(
    records: list[dict],
    batch_size: int,
    epoch: int,
    seed: int,
    epoch_samples: int = 8000,
    silence_ratio: float = 0.13,
    synth_silence_ratio: float = 0.05,
    debiased: bool = True,
) -> list[tuple[list[int], list[bool]]]:
    """Domain-balanced + opening-3gram debiased mini-batches across ALL 6 Run 020 sources."""
    rng = np.random.default_rng(seed + epoch * 1307)
    pools: dict[str, list[int]] = {
        "cctv_act": [],
        "anet_act": [],
        "char_act": [],
        "msrvtt_act": [],
        "hmdb_act": [],
        "cctv_sil": [],
        "other_sil": [],
    }

    for i, r in enumerate(records):
        ds = str(r.get("dataset", ""))
        sents = r.get("sentences") or []
        if not sents:
            if ds.startswith(("uca_", "meva_")):
                pools["cctv_sil"].append(i)
            else:
                pools["other_sil"].append(i)
        else:
            if ds.startswith(("uca_", "meva_")):
                pools["cctv_act"].append(i)
            elif ds.startswith("activitynet"):
                pools["anet_act"].append(i)
            elif ds.startswith("charades"):
                pools["char_act"].append(i)
            elif ds.startswith("msrvtt"):
                pools["msrvtt_act"].append(i)
            else:
                pools["hmdb_act"].append(i)

    def _take(pool: list[int], n: int, salt: int, use_debias: bool = False) -> list[int]:
        if not pool or n <= 0:
            return []
        if use_debias and len(pool) > 32:
            open_cnt: Counter = Counter()
            open_keys: list[str] = []
            for idx in pool:
                s0 = (records[idx].get("sentences") or [""])[0].strip().lower()
                key = " ".join(s0.split()[:3])
                open_keys.append(key)
                open_cnt[key] += 1
            weights = np.array([1.0 / (float(open_cnt[k]) ** 0.45) for k in open_keys], dtype=np.float64)
            weights /= weights.sum()
            prng = np.random.default_rng(seed + salt + epoch * 7919)
            picked = prng.choice(len(pool), size=n, replace=(n > len(pool)), p=weights)
            return [pool[int(j)] for j in picked]
        arr = list(pool)
        prng = np.random.default_rng(seed + salt + (epoch * n // len(arr)) * 7919)
        prng.shuffle(arr)
        off = (epoch * n) % len(arr)
        return [arr[(off + j) % len(arr)] for j in range(n)]

    sil_total = max(1, round(epoch_samples * silence_ratio))
    synth_total = max(1, round(epoch_samples * synth_silence_ratio))
    act_total = max(batch_size, epoch_samples - sil_total - synth_total)

    # Balanced weights across all 5 active domain groups (CCTV prioritized for PBL6 surveillance)
    # Debias opening 3-grams on CCTV, Charades, and HMDB51 to prevent template collapse
    act_specs = [
        ("cctv_act", 0.34, 101, debiased),
        ("anet_act", 0.22, 202, False),
        ("char_act", 0.20, 303, debiased),
        ("msrvtt_act", 0.18, 404, False),
        ("hmdb_act", 0.06, 505, debiased),
    ]
    avail = [(pools[k], w, s, db) for k, w, s, db in act_specs if pools[k]]
    avail_w = sum(w for _, w, _, _ in avail)
    active_picked: list[int] = []
    rem = act_total
    for gi, (pool, w, salt, db_flag) in enumerate(avail):
        n_pick = max(1, rem) if gi == len(avail) - 1 else max(1, round(act_total * (w / avail_w)))
        rem -= n_pick
        active_picked.extend(_take(pool, n_pick, salt, use_debias=db_flag))

    real_sil: list[int] = []
    if pools["cctv_sil"] and pools["other_sil"]:
        n_cs = max(1, round(sil_total * 0.50))
        real_sil.extend(_take(pools["cctv_sil"], n_cs, 606))
        real_sil.extend(_take(pools["other_sil"], max(1, sil_total - n_cs), 707))
    else:
        all_sil = pools["cctv_sil"] + pools["other_sil"]
        if all_sil:
            real_sil.extend(_take(all_sil, min(sil_total, len(all_sil) * 2), 606))

    synth_src = (
        rng.choice(active_picked, size=min(synth_total, len(active_picked)), replace=False).tolist()
        if active_picked
        else []
    )
    picked = [(i, False) for i in active_picked] + [(i, False) for i in real_sil] + [(i, True) for i in synth_src]
    rng.shuffle(picked)

    batches = []
    for s in range(0, len(picked) - batch_size + 1, batch_size):
        chunk = picked[s : s + batch_size]
        batches.append(([c[0] for c in chunk], [c[1] for c in chunk]))
    return batches


@torch.no_grad()
def _synthesize_realistic_silence(clip: torch.Tensor) -> torch.Tensor:
    """Create realistic non-trivial silence clip (T, C, H, W) in [-1, 1] with drift/jitter/noise."""
    t, c, h, w = clip.shape
    device = clip.device
    t0_idx = int(torch.randint(0, t, ()))
    base = clip[t0_idx : t0_idx + 1].expand(t, -1, -1, -1).clone()
    mode = int(torch.randint(0, 3, ()))
    if mode == 0:
        # Static scene + slow illumination flicker + sensor noise
        drift = torch.linspace(-0.04, 0.04, t, device=device, dtype=base.dtype).view(t, 1, 1, 1)
        if float(torch.rand(())) < 0.5:
            drift = -drift
        base = base + drift + torch.randn_like(base) * 0.020
    elif mode == 1:
        # Subtle +/- 2px camera micro-jitter + mild noise
        for fi in range(1, t):
            dy = int(torch.randint(-2, 3, ()))
            dx = int(torch.randint(-2, 3, ()))
            base[fi] = torch.roll(base[fi], shifts=(dy, dx), dims=(-2, -1))
        base = base + torch.randn_like(base) * 0.015
    else:
        # Random sub-crop resized back + mild temporal noise (simulates static background zoom)
        crop_s = float(torch.empty(()).uniform_(0.60, 0.88))
        ch = max(32, int(round(h * crop_s)))
        cw = max(32, int(round(w * crop_s)))
        top = int(torch.randint(0, max(1, h - ch + 1), ()))
        left = int(torch.randint(0, max(1, w - cw + 1), ()))
        patch = base[:, :, top : top + ch, left : left + cw]
        base = torch.nn.functional.interpolate(
            patch.float(), size=(h, w), mode="bilinear", align_corners=False
        ).to(base.dtype)
        base = base + torch.randn_like(base) * 0.018
    return base.clamp(-1.0, 1.0)


@torch.no_grad()
def _apply_person_crop_and_repeat_aug(
    frames: torch.Tensor,
    active_flags: list[bool],
    crop_sim_prob: float = 0.20,
    repeat_frame_prob: float = 0.12,
) -> torch.Tensor:
    """Simulate tracked person-crop framing and 3-4 frame linear resampling seen in live inference."""
    if crop_sim_prob <= 0.0 and repeat_frame_prob <= 0.0:
        return frames
    b, t, c, h, w = frames.shape
    out = frames.clone()
    device = frames.device
    for bi, is_act in enumerate(active_flags):
        if not is_act:
            continue
        if crop_sim_prob > 0.0 and t > 1 and float(torch.rand(())) < crop_sim_prob:
            diff = (out[bi, 1:] - out[bi, :-1]).abs().float().mean(dim=(0, 1))  # (H, W)
            m14 = torch.nn.functional.adaptive_avg_pool2d(diff.view(1, 1, h, w), (14, 14)).view(-1)
            peak = int(m14.argmax().item())
            py = (peak // 14 + 0.5) / 14.0
            px = (peak % 14 + 0.5) / 14.0
            frac = float(torch.empty(()).uniform_(0.42, 0.68))
            ch = max(48, int(round(h * frac)))
            cw = max(48, int(round(w * frac)))
            top = max(0, min(h - ch, int(round(py * h - ch * 0.5))))
            left = max(0, min(w - cw, int(round(px * w - cw * 0.5))))
            crop = out[bi, :, :, top : top + ch, left : left + cw]
            out[bi] = torch.nn.functional.interpolate(
                crop.float(), size=(h, w), mode="bilinear", align_corners=False
            ).to(out.dtype)
        if repeat_frame_prob > 0.0 and t >= 6 and float(torch.rand(())) < repeat_frame_prob:
            k = int(torch.randint(3, 5, ()))  # 3 or 4 unique observations stretched to T frames
            src_idx = torch.linspace(0, t - 1, k, device=device).round().long()
            stretch = torch.linspace(0, k - 1, t, device=device).round().long()
            out[bi] = out[bi, src_idx[stretch]]
    return out


def compose_synthetic_multi_event_stream(
    clip_store: CompactMediaStore,
    active_indices: list[int],
    silence_indices: list[int],
    vocab: Vocabulary,
    rng: np.random.Generator,
    num_segments: int = 8,
    max_len: int = 32,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, torch.Tensor]]]:
    """Compose a realistic 8-segment multi-chapter stream with exact hard-cut event & silence boundaries.

    Augments real multi-event timelines by combining 2-3 distinct real events (spanning 2-4 segments each)
    plus optional silence gaps so Module 3 learns crisp domain-agnostic shift boundaries across all datasets.
    """
    # Partition 8 segments into 2-4 contiguous blocks (each block = 1 active event or 1 silence gap)
    blocks: list[tuple[int, int, bool]] = []
    cur = 0
    while cur < num_segments:
        rem = num_segments - cur
        if rem <= 2:
            blen = rem
        else:
            blen = int(rng.integers(2, min(4, rem) + 1))
        is_sil = bool(silence_indices and (rng.random() < 0.22) and len(blocks) > 0)
        blocks.append((cur, cur + blen - 1, is_sil))
        cur += blen

    # Ensure at least 1 active block
    if all(b[2] for b in blocks):
        s0, e0, _ = blocks[0]
        blocks[0] = (s0, e0, False)

    segs = np.zeros((num_segments, 8, 224, 224, 3), dtype=np.uint8)
    targets = np.zeros((num_segments, 4), dtype=np.float32)  # [active, start, end, shift]
    chap_spans: list[tuple[int, int, torch.Tensor]] = []
    prev_kind_id = -1

    for b_idx, (s_i, e_i, is_sil) in enumerate(blocks):
        if is_sil:
            c_idx = int(silence_indices[int(rng.integers(0, len(silence_indices)))])
            base_fr = clip_store.get_frames(c_idx)
            for si in range(s_i, e_i + 1):
                segs[si] = base_fr
                targets[si, 0] = 0.0
                if si > 0 and prev_kind_id != -1 and si == s_i:
                    targets[si, 3] = 1.0  # shift from active -> silence
            prev_kind_id = -1
        else:
            c_idx = int(active_indices[int(rng.integers(0, len(active_indices)))])
            base_fr = clip_store.get_frames(c_idx)
            sents = clip_store.records[c_idx].get("sentences") or [""]
            sent = sents[int(rng.integers(0, len(sents)))]
            tok_1d = _encode_sentence_batch([sent], vocab, max_len=max_len)[0]
            chap_spans.append((s_i, e_i, tok_1d))

            for si in range(s_i, e_i + 1):
                # Subtle temporal jitter between repeated segments of the same clip to simulate continuation
                if si == s_i:
                    segs[si] = base_fr
                else:
                    roll_k = int(rng.integers(0, 3))
                    segs[si] = np.roll(base_fr, shift=roll_k, axis=0)
                targets[si, 0] = 1.0
            targets[s_i, 1] = 1.0  # start
            targets[e_i, 2] = 1.0  # end
            if s_i > 0:
                targets[s_i, 3] = 1.0  # shift into new event
            prev_kind_id = b_idx + 1

    return segs, targets, chap_spans


def _heuristic_timeline_boundaries(stream_u8: np.ndarray, segment_times: list[tuple[float, float]]) -> list[float]:
    """Simple zero-pretrain motion-delta heuristic baseline on the exact same timelines for Boundary F1 comparison."""
    s = stream_u8.shape[0]
    energies = []
    for si in range(s):
        fr = stream_u8[si].astype(np.float32) / 255.0
        energies.append(float(np.abs(fr[1:] - fr[:-1]).mean()))
    med = float(np.median(energies)) if energies else 0.02
    thr = max(0.015, med * 1.45)

    bounds: list[float] = []
    last_b = float(segment_times[0][0])
    prev_active = energies[0] >= thr * 0.65
    for si in range(1, s):
        t_cur = float(segment_times[si][0])
        cur_active = energies[si] >= thr * 0.65
        jump = abs(energies[si] - energies[si - 1]) >= thr * 0.7
        if (cur_active != prev_active or jump or (t_cur - last_b >= 15.0)) and (t_cur - last_b >= 4.0):
            bounds.append(round(t_cur, 2))
            last_b = t_cur
        prev_active = cur_active
    return bounds


@torch.inference_mode()
def evaluate_clip_split(
    model: OnlineLVCChapterScratch,
    store: CompactMediaStore,
    vocab: Vocabulary,
    device: str = "cuda",
    beam_size: int = 1,
    batch_size: int = 16,
    measure_latency: bool = False,
    measure_grounding: bool = False,
) -> dict[str, Any]:
    """Evaluate clip-level full-sentence captioning + Silence Gate + Diversity + Grounding + Online Live Score."""
    model.eval()
    use_amp = device == "cuda"

    all_preds: list[dict[str, Any]] = []
    for start in range(0, len(store), batch_size):
        end = min(len(store), start + batch_size)
        u8 = torch.from_numpy(store.get_batch_frames(list(range(start, end)))).to(device)
        frames = u8.permute(0, 1, 4, 2, 3).float() / 127.5 - 1.0
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model.predict_sentences(frames, vocab, beam_size=beam_size, max_words=28)
        all_preds.extend(out)

    act_preds, act_refs = [], []
    act_total = act_non_sil = sil_total = sil_ok = 0
    qualitative: list[dict[str, Any]] = []
    act_steps, sil_steps = [], []

    for rec, pr in zip(store.records, all_preds):
        sents = rec.get("sentences") or []
        pred_cap = pr["caption"]
        if not sents:
            sil_total += 1
            if pr["is_silence"]:
                sil_ok += 1
            sil_steps.append(
                {
                    "gt_events": [],
                    "predictions": [] if pr["is_silence"] else [{"start": pr["span"][0], "end": pr["span"][1], "caption": pred_cap}],
                }
            )
            if len([q for q in qualitative if q["is_silence"]]) < 6:
                qualitative.append(
                    {
                        "case_id": rec["case_id"],
                        "dataset": rec["dataset"],
                        "is_silence": True,
                        "refs": ["<silence>"],
                        "pred": pred_cap,
                        "active_prob": round(pr["active_prob"], 3),
                    }
                )
        else:
            act_total += 1
            if not pr["is_silence"]:
                act_non_sil += 1
            act_preds.append("" if pr["is_silence"] else pred_cap)
            act_refs.append(sents)
            gt_ev = rec["events"][0] if rec.get("events") else {"start": 0.05, "end": 0.95, "caption": sents[0]}
            act_steps.append(
                {
                    "gt_events": [{"start": float(gt_ev["start"]), "end": float(gt_ev["end"]), "caption": sents[0]}],
                    "predictions": [] if pr["is_silence"] else [{"start": pr["span"][0], "end": pr["span"][1], "caption": pred_cap}],
                }
            )
            if len([q for q in qualitative if not q["is_silence"]]) < 20:
                qualitative.append(
                    {
                        "case_id": rec["case_id"],
                        "dataset": rec["dataset"],
                        "is_silence": False,
                        "refs": sents[:2],
                        "pred": pred_cap,
                        "active_prob": round(pr["active_prob"], 3),
                    }
                )

    stream_steps = []
    si = 0
    for ai, st in enumerate(act_steps):
        stream_steps.append(st)
        if (ai + 1) % 3 == 0 and si < len(sil_steps):
            stream_steps.append(sil_steps[si])
            si += 1
    while si < len(sil_steps):
        stream_steps.append(sil_steps[si])
        si += 1

    corpus = compute_caption_corpus_metrics(act_preds, act_refs)
    ev = LiveScoreEvaluator(history_window=5)
    ls_rouge = ev.evaluate_stream(stream_steps, scorer="rouge_l")
    ls_meteor = ev.evaluate_stream(stream_steps, scorer="meteor")

    non_empty_caps = [p.strip().lower() for p in act_preds if p.strip()]
    cap_counts = Counter(non_empty_caps)
    unique_caption_ratio = len(cap_counts) / max(1, len(non_empty_caps)) if non_empty_caps else 0.0
    top1_caption_share = (cap_counts.most_common(1)[0][1] / max(1, len(non_empty_caps))) if cap_counts else 1.0

    grounding: dict[str, Any] = {}
    if measure_grounding:
        act_store_indices = [i for i, r in enumerate(store.records) if r.get("sentences")]
        if len(act_store_indices) >= 2:
            mems_list: list[torch.Tensor] = []
            sents_first: list[str] = []
            for start in range(0, len(act_store_indices), batch_size):
                sub_idx = act_store_indices[start : start + batch_size]
                u8 = torch.from_numpy(store.get_batch_frames(sub_idx)).to(device)
                fr = u8.permute(0, 1, 4, 2, 3).float() / 127.5 - 1.0
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    mems_list.append(model.encoder(fr)["rich_tokens"])
                sents_first.extend((store.records[i].get("sentences") or [""])[0] for i in sub_idx)
            all_mems = torch.cat(mems_list, dim=0)
            n_g = len(sents_first)
            norm_sents = [s.strip().lower() for s in sents_first]
            neg_idx: list[int] = []
            for i in range(n_g):
                picked_j = (i + 1) % n_g
                for step_off in range(1, n_g):
                    cand = (i + step_off) % n_g
                    if norm_sents[cand] != norm_sents[i]:
                        picked_j = cand
                        break
                neg_idx.append(picked_j)

            black_fr = torch.full((1, model.cfg.frames_per_segment, 3, 224, 224), -1.0, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                black_mem = model.encoder(black_fr)["rich_tokens"]

            real_nlls, other_nlls, black_nlls = [], [], []
            for start in range(0, n_g, batch_size):
                end = min(n_g, start + batch_size)
                tok_b = _encode_sentence_batch(sents_first[start:end], vocab, max_len=32).to(device)
                tgt_b = tok_b[:, 1:]
                cnt_b = tgt_b.ne(0).sum(dim=1).clamp_min(1)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    r_lg = model.decoder.forward_logits(all_mems[start:end], tok_b[:, :-1], mode_id=0).float()
                    o_lg = model.decoder.forward_logits(all_mems[neg_idx[start:end]], tok_b[:, :-1], mode_id=0).float()
                    b_lg = model.decoder.forward_logits(
                        black_mem.expand(end - start, -1, -1), tok_b[:, :-1], mode_id=0
                    ).float()
                real_nlls.extend((torch.nn.functional.cross_entropy(r_lg.transpose(1, 2), tgt_b, ignore_index=0, reduction="none").sum(dim=1) / cnt_b).tolist())
                other_nlls.extend((torch.nn.functional.cross_entropy(o_lg.transpose(1, 2), tgt_b, ignore_index=0, reduction="none").sum(dim=1) / cnt_b).tolist())
                black_nlls.extend((torch.nn.functional.cross_entropy(b_lg.transpose(1, 2), tgt_b, ignore_index=0, reduction="none").sum(dim=1) / cnt_b).tolist())

            grounding = {
                "evaluated": n_g,
                "real_better_than_other_rate": sum(r < o for r, o in zip(real_nlls, other_nlls)) / max(1, n_g),
                "real_better_than_black_rate": sum(r < b for r, b in zip(real_nlls, black_nlls)) / max(1, n_g),
                "mean_other_margin": sum(o - r for r, o in zip(real_nlls, other_nlls)) / max(1, n_g),
                "mean_black_margin": sum(b - r for r, b in zip(real_nlls, black_nlls)) / max(1, n_g),
            }

    runtime = {}
    if measure_latency and len(store) > 0:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        act_idxs = [i for i, r in enumerate(store.records) if r.get("sentences")][:12]
        sil_idxs = [i for i, r in enumerate(store.records) if not r.get("sentences")][:6]
        if act_idxs:
            w_u8 = torch.from_numpy(store.get_frames(act_idxs[0])).unsqueeze(0).to(device)
            w_f = w_u8.permute(0, 1, 4, 2, 3).float() / 127.5 - 1.0
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                _ = model.predict_sentences(w_f, vocab, beam_size=beam_size)
            if device == "cuda":
                torch.cuda.synchronize()

            lat_act, lat_sil = [], []
            for idx in act_idxs:
                u8 = torch.from_numpy(store.get_frames(idx)).unsqueeze(0).to(device)
                fr = u8.permute(0, 1, 4, 2, 3).float() / 127.5 - 1.0
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    _ = model.predict_sentences(fr, vocab, beam_size=beam_size)
                if device == "cuda":
                    torch.cuda.synchronize()
                lat_act.append((time.perf_counter() - t0) * 1000.0)
            for idx in sil_idxs:
                u8 = torch.from_numpy(store.get_frames(idx)).unsqueeze(0).to(device)
                fr = u8.permute(0, 1, 4, 2, 3).float() / 127.5 - 1.0
                if device == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    _ = model.predict_sentences(fr, vocab, beam_size=beam_size)
                if device == "cuda":
                    torch.cuda.synchronize()
                lat_sil.append((time.perf_counter() - t0) * 1000.0)

            peak_mib = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if device == "cuda" else 0.0
            runtime = {
                "latency_p50_ms": float(np.median(lat_act)) if lat_act else 0.0,
                "latency_p95_ms": float(np.percentile(lat_act, 95)) if lat_act else 0.0,
                "silence_latency_p50_ms": float(np.median(lat_sil)) if lat_sil else 0.0,
                "peak_vram_mib": peak_mib,
            }

    return {
        "active_total": act_total,
        "active_emitted": act_non_sil,
        "silence_total": sil_total,
        "silence_correct": sil_ok,
        "silence_specificity": sil_ok / max(1, sil_total),
        "unique_caption_ratio": unique_caption_ratio,
        "top1_caption_share": top1_caption_share,
        "grounding": grounding,
        "metrics": corpus,
        "live_score_rouge": {k: ls_rouge[k] for k in ("LS", "wLS", "hLS", "hwLS", "false_positive_rate")},
        "live_score_meteor": {k: ls_meteor[k] for k in ("LS", "wLS", "hLS", "hwLS", "false_positive_rate")},
        "runtime": runtime,
        "qualitative": qualitative,
    }


@torch.inference_mode()
def evaluate_multi_event_timelines(
    model: OnlineLVCChapterScratch,
    tl_store: CompactMediaStore,
    vocab: Vocabulary,
    device: str = "cuda",
    boundary_thresh: float = 0.42,
    beam_size: int = 1,
) -> dict[str, Any]:
    """Evaluate Module 3 Boundary F1 + Chapter Localization + Module 4 Chapter Captioning on real timelines."""
    model.eval()
    if len(tl_store) == 0:
        return {}
    use_amp = device == "cuda"

    pred_b_all: list[list[float]] = []
    heur_b_all: list[list[float]] = []
    gt_b_all: list[list[float]] = []
    pred_ch_all: list[list[dict]] = []
    gt_ch_all: list[list[dict]] = []

    # Also evaluate Oracle-Span Chapter Decoding (decouples Module 4 caption quality from Module 3 boundaries)
    oracle_preds: list[str] = []
    oracle_refs: list[list[str]] = []
    qualitative: list[dict[str, Any]] = []

    for idx in range(len(tl_store)):
        rec = tl_store.records[idx]
        n_seg = int(rec["num_segments"])
        f_per = int(rec.get("frames_per_segment", 8))
        raw_fr = tl_store.get_frames(idx)  # (S*8, 224, 224, 3)
        if raw_fr.shape[0] < n_seg * f_per:
            continue
        segs_u8 = raw_fr[: n_seg * f_per].reshape(n_seg, f_per, 224, 224, 3)
        stream_t = torch.from_numpy(segs_u8).to(device).permute(0, 1, 4, 2, 3).float() / 127.5 - 1.0
        seg_times = [(float(a), float(b)) for a, b in rec["segment_times"]]

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model.predict_stream_chapters(
                stream_t, seg_times, vocab, boundary_thresh=boundary_thresh, beam_size=beam_size
            )
            # Oracle-span Chapter Title decoding using ground-truth segment spans
            enc = model.encoder(stream_t, fast_roi=True)
            bnd = model.stream_boundary(enc["seg_embed"].unsqueeze(0), enc["motion_stats"].unsqueeze(0))
            mem_toks = enc["mem_tokens"]
            s_ctx = bnd["stream_ctx"][0]
            for gch in rec.get("gt_chapters", []):
                ss = max(0, min(n_seg - 1, int(gch["seg_start"])))
                se = max(ss, min(n_seg - 1, int(gch["seg_end"])))
                pooled = model._pool_chapter_memory(
                    [mem_toks[k] for k in range(ss, se + 1)], s_ctx[ss : se + 1], capacity=16
                ).unsqueeze(0)
                ocap = model.decoder.generate(pooled, vocab, mode_id=1, beam_size=beam_size, max_words=28)[0]
                oracle_preds.append(ocap)
                refs = gch.get("references") or [gch.get("caption", "")]
                oracle_refs.append([str(r) for r in refs if str(r).strip()] or [""])

        pred_b_all.append(out["boundaries"])
        heur_b_all.append(_heuristic_timeline_boundaries(segs_u8, seg_times))
        gt_b_all.append([float(x) for x in rec.get("gt_boundaries", [])])
        pred_ch_all.append(out["chapters"])
        gt_ch_all.append(rec.get("gt_chapters", []))

        if len(qualitative) < 12:
            qualitative.append(
                {
                    "timeline_id": rec["timeline_id"],
                    "dataset": rec["dataset"],
                    "gt_boundaries": rec.get("gt_boundaries", []),
                    "pred_boundaries": out["boundaries"],
                    "gt_chapters": [{"start": c["start"], "end": c["end"], "caption": c["caption"]} for c in rec.get("gt_chapters", [])[:4]],
                    "pred_chapters": [{"start": c["start"], "end": c["end"], "caption": c["caption"]} for c in out["chapters"][:4]],
                }
            )

    bnd_learned = compute_boundary_f1(pred_b_all, gt_b_all, tolerances=(2.0, 4.0, 6.0))
    bnd_heur = compute_boundary_f1(heur_b_all, gt_b_all, tolerances=(2.0, 4.0, 6.0))
    ch_loc = compute_chapter_localization_metrics(pred_ch_all, gt_ch_all, tiou_thresholds=(0.3, 0.5, 0.7))
    oracle_cap = compute_caption_corpus_metrics(oracle_preds, oracle_refs) if oracle_preds else compute_caption_corpus_metrics([], [])

    return {
        "num_timelines": len(pred_b_all),
        "boundary_learned": bnd_learned,
        "boundary_heuristic_baseline": bnd_heur,
        "chapter_localization": ch_loc,
        "oracle_chapter_caption_metrics": oracle_cap,
        "qualitative": qualitative,
    }


def composite_run020_score(
    val_char: dict[str, Any],
    val_tl: dict[str, Any] | None = None,
    val_cctv: dict[str, Any] | None = None,
) -> float:
    m = val_char["metrics"]
    sc = (
        0.45 * float(m["cider"])
        + 1.20 * float(m["meteor"])
        + 0.95 * float(m["rouge_l"])
        + 0.95 * float(m["bleu4"])
        + 0.70 * float(val_char["live_score_rouge"]["wLS"])
        + 0.45 * float(val_char["silence_specificity"])
    )
    # Anti-collapse diversity + visual-grounding terms on Charades val
    uniq_char = float(val_char.get("unique_caption_ratio", 0.5))
    top1_char = float(val_char.get("top1_caption_share", 0.0))
    sc += 0.40 * uniq_char - 0.75 * max(0.0, top1_char - 0.35)
    g_char = val_char.get("grounding") or {}
    if g_char.get("evaluated"):
        sc += 0.50 * float(g_char["real_better_than_other_rate"])
        sc += 0.40 * float(g_char["real_better_than_black_rate"])

    # Unseen CCTV val metrics (prevents template datasets from degrading real surveillance captioning)
    if val_cctv and val_cctv.get("metrics"):
        mc = val_cctv["metrics"]
        sc += (
            0.55 * float(mc["cider"])
            + 1.35 * float(mc["rouge_l"])
            + 1.00 * float(mc["meteor"])
            + 0.55 * float(val_cctv["silence_specificity"])
        )
        uniq_cctv = float(val_cctv.get("unique_caption_ratio", 0.5))
        top1_cctv = float(val_cctv.get("top1_caption_share", 0.0))
        sc += 0.50 * uniq_cctv - 0.85 * max(0.0, top1_cctv - 0.30)
        g_cctv = val_cctv.get("grounding") or {}
        if g_cctv.get("evaluated"):
            sc += 0.65 * float(g_cctv["real_better_than_other_rate"])
            sc += 0.50 * float(g_cctv["real_better_than_black_rate"])

    if val_tl and val_tl.get("boundary_learned"):
        sc += 0.85 * float(val_tl["boundary_learned"]["f1_primary"])
        sc += 0.45 * float(val_tl["oracle_chapter_caption_metrics"]["rouge_l"])
    return sc


def build_run020_report(
    result: dict[str, Any],
    manifest: dict[str, Any],
    out_dir: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = result["epoch_history"]
    eps = [r["epoch"] for r in hist]

    # Plot 1: Learning Curves (Clip Loss, Boundary Loss, Boundary F1, Val CIDEr / ROUGE-L)
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.4), layout="constrained")
    axes[0].plot(eps, [r["train_cap_loss"] for r in hist], label="Clip Cap Loss", color="#2563eb", lw=2)
    axes[0].plot(eps, [r["train_bnd_loss"] for r in hist], label="Boundary Loss", color="#dc2626", lw=2)
    axes[0].plot(eps, [r["train_nce_loss"] for r in hist], label="InfoNCE Loss", color="#0d9488", lw=2)
    axes[0].set_title("Run 020 Training Losses (0% Pretrain)")
    axes[0].legend(fontsize=8)

    axes[1].plot(eps, [r["val_bnd_f1_4s"] * 100 for r in hist], label="Learned Boundary F1 (±4s)", color="#dc2626", lw=2.2)
    axes[1].set_title("Unseen Multi-Event Boundary F1 (%)")
    axes[1].legend(fontsize=8)

    axes[2].plot(eps, [r["val_rouge_l"] * 100 for r in hist], label="Charades ROUGE-L", color="#2563eb", lw=2)
    axes[2].plot(eps, [r["val_meteor"] * 100 for r in hist], label="Charades METEOR", color="#16a34a", lw=2)
    axes[2].plot(eps, [r["val_wls_rouge"] * 100 for r in hist], label="Online wLS", color="#9333ea", lw=2)
    axes[2].set_title("Val Captioning & Online wLS (%)")
    axes[2].legend(fontsize=8)

    axes[3].plot(eps, [r["val_cider"] for r in hist], label="Val CIDEr", color="#ea580c", lw=2.2)
    axes[3].set_title("Validation CIDEr")
    axes[3].legend(fontsize=8)

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.25)
    fig.savefig(out_dir / "run020_learning_curves.png", dpi=160)
    plt.close(fig)

    # Plot 2: Boundary F1 (Learned vs Heuristic) + Captioning Metrics Summary
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), layout="constrained")
    tl_all = result.get("timelines_all_unseen") or {}
    if tl_all.get("boundary_learned"):
        tols = ["tol_2s", "tol_4s", "tol_6s"]
        lbls = ["±2s", "±4s", "±6s"]
        x = np.arange(len(lbls))
        w = 0.34
        l_vals = [tl_all["boundary_learned"]["by_tol"][k]["f1"] * 100 for k in tols]
        h_vals = [tl_all["boundary_heuristic_baseline"]["by_tol"][k]["f1"] * 100 for k in tols]
        b1 = axes[0].bar(x - w / 2, l_vals, w, label="Run 020 Learned Boundary Head", color="#2563eb")
        b2 = axes[0].bar(x + w / 2, h_vals, w, label="Heuristic Motion Baseline", color="#94a3b8")
        for bars in (b1, b2):
            for rect in bars:
                axes[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.0, f"{rect.get_height():.1f}", ha="center", fontsize=8.5)
        axes[0].set_xticks(x, lbls)
        axes[0].set_ylim(0, 100)
        axes[0].set_ylabel("Boundary F1 (%)")
        axes[0].set_title("Event Boundary Detection F1 (Unseen Multi-Event Streams)")
        axes[0].legend(fontsize=8.5)
        axes[0].grid(True, axis="y", alpha=0.25)

    m_lbls = ["BLEU-1", "BLEU-4", "METEOR", "ROUGE-L", "wLS"]
    x2 = np.arange(len(m_lbls))
    w2 = 0.34
    for i, (sk, sname, col) in enumerate(
        (("charades_val", "Charades Val (48)", "#2563eb"), ("cctv_sent_val", "Unseen Real CCTV (120)", "#0d9488"))
    ):
        ev = result.get(sk)
        if not ev:
            continue
        m = ev["metrics"]
        vals = [m["bleu1"] * 100, m["bleu4"] * 100, m["meteor"] * 100, m["rouge_l"] * 100, ev["live_score_rouge"]["wLS"] * 100]
        off = (i - 0.5) * w2
        bars = axes[1].bar(x2 + off, vals, w2, label=sname, color=col)
        for rect in bars:
            axes[1].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.8, f"{rect.get_height():.1f}", ha="center", fontsize=8)
    axes[1].set_xticks(x2, m_lbls)
    axes[1].set_ylim(0, 75)
    axes[1].set_ylabel("Score (%)")
    axes[1].set_title("Run 020 100% From-Scratch Captioning & Online wLS")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.savefig(out_dir / "run020_boundary_and_caption_metrics.png", dpi=160)
    plt.close(fig)

    # Markdown Report
    st = manifest["source_stats"]
    rt = result["charades_val"]["runtime"]
    lines = [
        "# BÁO CÁO THỰC NGHIỆM RUN 020 — HIERARCHICAL ONLINELVC-CHAPTER-SCRATCH (100% FROM-SCRATCH, 0% PRETRAIN)",
        "",
        f"- **Cam kết học thuật**: `zero_pretrain = True`, `initialization = random_100pct_zero_pretrain` (0% ImageNet/Kinetics/CLIP/GPT-2/COCO).",
        f"- **Quy mô tập dữ liệu mở rộng tối đa**: **{st['train_clips_total']:,}** train clips ({st['train_clips_active']:,} active + {st['train_clips_silence']:,} silence) · **{st['train_timelines_total']:,}** real multi-event boundary timelines · **{manifest['total_train_sentences']:,}** training sentences.",
        f"- **Từ điển mở rộng tối đa (train-only, 0 leakage)**: **`{manifest['vocab_size']:,}`** words (`min_freq >= 2`, weight-tied embeddings) + **`{manifest['bow_size']}`** Visual Content-Word BoW targets.",
        f"- **Tham số / Độ trễ / VRAM**: **{result['parameters']/1e6:.2f}M** params · Latency p50 **`{rt.get('latency_p50_ms', 0.0):.1f} ms`** · Peak VRAM **`{rt.get('peak_vram_mib', 0.0):.0f} MiB`**.",
        "",
        "## 1. Kết quả Captioning & Online Live Score (Charades Val 48 & Unseen Real CCTV 120)",
        "",
        "| Tập đánh giá | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr | LS (ROUGE) | wLS (ROUGE) | Silence Spec. | Độ dài TB |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sk, sname in (("charades_val", "Charades Val (48)"), ("cctv_sent_val", "Unseen Real CCTV (120)")):
        ev = result.get(sk)
        if not ev:
            continue
        m = ev["metrics"]
        ls = ev["live_score_rouge"]
        lines.append(
            f"| **{sname}** | {m['bleu1']*100:.1f}% | **{m['bleu4']*100:.1f}%** | **{m['meteor']*100:.1f}%** | "
            f"**{m['rouge_l']*100:.1f}%** | **{m['cider']:.3f}** | {ls['LS']:.3f} | **{ls['wLS']:.3f}** | "
            f"{ev['silence_correct']}/{ev['silence_total']} ({ev['silence_specificity']*100:.0f}%) | {m['avg_pred_words']:.1f}w |"
        )

    lines.extend(
        [
            "",
            "## 2. Kết quả Phát hiện Biên Sự kiện (Boundary F1) & Tóm tắt Chương (Unseen Multi-Event Timelines)",
            "",
            "| Tập Multi-Event Unseen | Số luồng | Learned F1 (±2s) | Learned F1 (±4s) | Learned F1 (±6s) | Heuristic F1 (±4s) | Seg F1 @0.3 | Seg F1 @0.5 | Chapter ROUGE-L | Chapter CIDEr |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for tk, tname in (
        ("timelines_val_uca", "Unseen UCA CCTV Timelines"),
        ("timelines_val_anet", "Unseen ActivityNet Timelines"),
        ("timelines_val_charades", "Unseen Charades-STA Timelines"),
        ("timelines_all_unseen", "**Tổng hợp Tất cả Unseen**"),
    ):
        tev = result.get(tk)
        if not tev or not tev.get("boundary_learned"):
            continue
        bl = tev["boundary_learned"]["by_tol"]
        bh = tev["boundary_heuristic_baseline"]["by_tol"]
        cl = tev["chapter_localization"]["by_tiou"]
        oc = tev["oracle_chapter_caption_metrics"]
        lines.append(
            f"| {tname} | {tev['num_timelines']} | {bl['tol_2s']['f1']*100:.1f}% | **{bl['tol_4s']['f1']*100:.1f}%** | "
            f"{bl['tol_6s']['f1']*100:.1f}% | {bh['tol_4s']['f1']*100:.1f}% | {cl['tiou_0.3']['f1']*100:.1f}% | "
            f"{cl['tiou_0.5']['f1']*100:.1f}% | **{oc['rouge_l']*100:.1f}%** | **{oc['cider']:.3f}** |"
        )

    lines.extend(["", "## 3. Ví dụ Sinh câu & Cắt cảnh thực tế (Unseen Val)", ""])
    for sk, sname in (("cctv_sent_val", "Unseen Real CCTV (120)"), ("charades_val", "Charades Val (48)")):
        ev = result.get(sk)
        if not ev:
            continue
        lines.append(f"### {sname}")
        for q in ev["qualitative"][:10]:
            ref0 = q["refs"][0] if q["refs"] else ""
            lines.append(f"- `{q['case_id']}` | **GT**: _{ref0}_ → **Pred**: **{q['pred']}** (`act_p={q['active_prob']:.2f}`)")
        lines.append("")

    (out_dir / "REPORT_RUN020_CHAPTER_SCRATCH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("RUN020_REPORT_GENERATED_OK", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run 020 — Hierarchical OnlineLVC-Chapter-Scratch Trainer (100% Zero-Pretrain)")
    p.add_argument("--fixed-camera-manifest", action="append", type=Path, default=[])
    p.add_argument("--hard-pairs", type=Path, help="Visually approved pairs from fixed camera training clips")
    p.add_argument("--hard-negative-weight", type=float, default=None, help="Defaults to 3.5 when --hard-pairs is set, else 1.0")
    p.add_argument("--cafe-overlay", type=Path, help="Add public cafe labels to a complete Run 020 corpus")
    p.add_argument("--data-dir", type=str, default="/tmp/pbl6_work")
    p.add_argument("--output-dir", type=str, default="/kaggle/working/pbl6_chapter_scratch_020")
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--dec-layers", type=int, default=3)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--stream-batch-size", type=int, default=4)
    p.add_argument("--epoch-samples", type=int, default=8000)
    p.add_argument("--stream-every", type=int, default=3, help="Run 1 multi-event stream step every N clip steps")
    p.add_argument("--silence-ratio", type=float, default=0.13)
    p.add_argument("--synth-silence-ratio", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--decoder-lr-scale", type=float, default=0.45, help="Scale decoder LR relative to visual encoder LR")
    p.add_argument("--encoder-warmup-epochs", type=int, default=2, help="Ramp caption & grounding losses over early epochs")
    p.add_argument("--weight-decay", type=float, default=2e-2)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--word-dropout", type=float, default=0.15, help="Decoder prefix word dropout rate during training")
    p.add_argument("--label-smoothing", type=float, default=0.04)
    p.add_argument("--grounding-weight", type=float, default=0.85, help="Weight of decoder visual-grounding margin loss")
    p.add_argument("--grounding-margin", type=float, default=0.25, help="Margin for NLL(real) < NLL(swapped)")
    p.add_argument("--black-margin", type=float, default=0.35, help="Margin for NLL(real) < NLL(black)")
    p.add_argument("--silence-class-weight", type=float, default=2.8, help="Silence class weight in counter_head CE")
    p.add_argument("--max-fixed-ratio", type=float, default=0.14, help="Cap fixed-camera share of active slots per epoch (0=all)")
    p.add_argument("--fixed-debias-power", type=float, default=0.70, help="Inverse caption-frequency exponent for fixed-camera sampling")
    p.add_argument("--crop-sim-prob", type=float, default=0.20, help="Probability of motion-peak person-crop simulation on active clips")
    p.add_argument("--repeat-frame-prob", type=float, default=0.12, help="Probability of 3-4 frame linear resampling augmentation")
    p.add_argument("--beam-size", type=int, default=3)
    p.add_argument("--boundary-thresh", type=float, default=0.42)
    p.add_argument("--max-train-minutes", type=float, default=74.0, help="Graceful time budget cap for Kaggle T4")
    p.add_argument("--seed", type=int, default=17)
    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.hard_negative_weight is None:
        args.hard_negative_weight = 3.5 if args.hard_pairs else 1.0
    else:
        if args.hard_negative_weight != 1 and not args.hard_pairs:
            parser.error("A hard-negative weight requires --hard-pairs")
    if not math.isfinite(args.hard_negative_weight) or args.hard_negative_weight < 1:
        parser.error("--hard-negative-weight must be finite and at least 1")
    if args.hard_pairs and not args.fixed_camera_manifest:
        parser.error("--hard-pairs needs --fixed-camera-manifest")
    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_cuda = device == "cuda"

    data_root = Path(args.data_dir) / "data"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_dir = out_dir / "online_lvc_chapter_scratch"
    arm_dir.mkdir(parents=True, exist_ok=True)

    manifest = read_json(data_root / "chapter_manifest.json")
    vocab_json = read_json(data_root / "chapter_vocabulary.json")
    cafe_info = None
    cafe_clips = []
    if args.cafe_overlay:
        require_original_run020(manifest)
        cafe_clips, vocab_json, cafe_info = load_cafe_overlay(args.cafe_overlay, vocab_json)
        cafe_info["original_manifest_sha256"] = file_hash(data_root / "chapter_manifest.json")
        atomic_json(out_dir / "joint_training_data.json", cafe_info)
    fixed_clips = []
    if args.fixed_camera_manifest:
        require_original_run020(manifest)
        fixed_clips = [row for path in args.fixed_camera_manifest for row in load_fixed_camera(path)]
        ids = [row["case_id"] for row in fixed_clips]
        if len(set(ids)) != len(ids):
            raise ValueError("Fixed-camera manifests contain duplicate clips")
        counts = Counter(w for row in fixed_clips for sentence in row["sentences"] for w in tokenize_caption(sentence))
        words = vocab_json["words"]
        added = sorted(w for w in counts.keys() - set(words) if counts[w] >= vocab_json.get("min_freq", 2))
        vocab_json = dict(vocab_json, words=words + added, size=len(words) + len(added))
        atomic_json(out_dir / "fixed_camera_training_data.json", dict(
            manifests=[dict(path=str(path), sha256=file_hash(path)) for path in args.fixed_camera_manifest],
            clips=len(fixed_clips), added_words=added, hard_negative_weight=args.hard_negative_weight,
            hard_pairs_sha256=file_hash(args.hard_pairs) if args.hard_pairs else None))
    supplemental_clips = cafe_clips + fixed_clips
    vocab = Vocabulary(vocab_json["words"])
    bow_words: list[str] = vocab_json.get("bow_words", [])
    bow_lookup = {w: i for i, w in enumerate(bow_words)}
    bow_size = len(bow_words)

    train_clips = [r for r in manifest["records"] if r["split"] == "train"]
    val_char_clips = [r for r in manifest["records"] if r["split"] == "validation"]
    val_cctv_clips = [r for r in manifest["records"] if r["split"] == "cctv_sent_val"]

    train_tls = [t for t in manifest.get("timelines", []) if t["split"] == "train"]
    val_tl_uca = [t for t in manifest.get("timelines", []) if t["split"] == "val_uca"]
    val_tl_anet = [t for t in manifest.get("timelines", []) if t["split"] == "val_anet"]
    val_tl_char = [t for t in manifest.get("timelines", []) if t["split"] == "val_charades"]
    val_tl_all = val_tl_uca + val_tl_anet + val_tl_char

    print(
        f"[RUN020] Loaded manifest: train_clips={len(train_clips)}, train_timelines={len(train_tls)}, "
        f"val_char={len(val_char_clips)}, val_cctv={len(val_cctv_clips)}, "
        f"val_timelines={len(val_tl_all)} (uca={len(val_tl_uca)}, anet={len(val_tl_anet)}, char={len(val_tl_char)}), "
        f"vocab={len(vocab.words)}, bow={bow_size}",
        flush=True,
    )

    training_records = train_clips + supplemental_clips
    pairs = review_pairs(args.hard_pairs, fixed_clips) if args.hard_pairs else []
    fixed_offset = len(train_clips) + len(cafe_clips)
    pairs = [(a + fixed_offset, b + fixed_offset) for a, b in pairs]
    train_clip_store = CompactMediaStore(data_root, training_records, preload=True, workers=8)
    val_char_store = CompactMediaStore(data_root, val_char_clips, preload=True, workers=4)
    val_cctv_store = CompactMediaStore(data_root, val_cctv_clips, preload=True, workers=4) if val_cctv_clips else None
    train_tl_store = CompactMediaStore(data_root, train_tls, preload=True, workers=8) if train_tls else None
    val_tl_all_store = CompactMediaStore(data_root, val_tl_all, preload=True, workers=4) if val_tl_all else None

    train_active_indices = [i for i, r in enumerate(train_clips) if r.get("sentences")]
    train_silence_indices = [i for i, r in enumerate(train_clips) if not r.get("sentences")]

    cfg = LVCConfig(dim=args.dim, dropout=args.dropout, seed=args.seed).validate()
    model = build_chapter_scratch_model(
        vocab_size=len(vocab.words),
        cfg=cfg,
        max_words=32,
        bow_size=bow_size,
        dec_layers=args.dec_layers,
        seed=args.seed,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[RUN020] Model: OnlineLVCChapterScratch (100% Zero-Pretrain) | params={n_params/1e6:.2f}M | "
        f"dim={cfg.dim} | dec_layers={args.dec_layers} | vocab={len(vocab.words)} | device={device}",
        flush=True,
    )

    augmentor = VideoAugmentor(mode="strong", image_size=224, cctv_sim=True).to(device)
    enc_params = (
        list(model.encoder.parameters())
        + list(model.stream_boundary.parameters())
        + list(model.chapter_pool_attn.parameters())
    )
    dec_params = list(model.decoder.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": args.lr, "lr_scale": 1.0},
            {"params": dec_params, "lr": args.lr * args.decoder_lr_scale, "lr_scale": args.decoder_lr_scale},
        ],
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=512.0, enabled=use_cuda)

    # Retain the full original sampling budget after inserting the capped supplemental budget.
    pair_endpoints = {idx for pair in pairs for idx in pair}
    if fixed_clips and args.max_fixed_ratio > 0.0:
        est_act = round(args.epoch_samples * (1.0 - args.silence_ratio - args.synth_silence_ratio))
        fixed_budget = min(len(fixed_clips), max(len(pair_endpoints), round(est_act * args.max_fixed_ratio)))
        effective_supp = len(cafe_clips) + fixed_budget
    else:
        effective_supp = len(supplemental_clips)
    supplemental_batches = (effective_supp + args.batch_size - 1) // args.batch_size
    epoch_samples = args.epoch_samples + supplemental_batches * args.batch_size
    sample_batches = make_run020_clip_batches(
        train_clips,
        args.batch_size,
        1,
        args.seed,
        epoch_samples=epoch_samples,
        silence_ratio=args.silence_ratio,
        synth_silence_ratio=args.synth_silence_ratio,
    )
    total_steps = args.epochs * len(sample_batches)
    global_step = 0
    best_score = -1e9
    best_meta: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    best_path = arm_dir / "best.pt"
    last_path = arm_dir / "last.pt"
    t_train_start = time.monotonic()
    io_pool = ThreadPoolExecutor(max_workers=4)

    try:
        for epoch in range(1, args.epochs + 1):
            elapsed_min = (time.monotonic() - t_train_start) / 60.0
            if epoch > 2 and elapsed_min >= args.max_train_minutes:
                print(
                    f"[RUN020] Reached time budget ({elapsed_min:.1f}m >= {args.max_train_minutes:.1f}m) cleanly at epoch {epoch-1}.",
                    flush=True,
                )
                break

            augmentor.mode = "light" if epoch > max(1, args.epochs - 3) else "strong"
            if args.encoder_warmup_epochs > 0 and epoch <= args.encoder_warmup_epochs:
                ep_cap_w = 0.50 + 1.10 * (epoch / float(args.encoder_warmup_epochs + 1))
                ep_ground_w = 0.0 if epoch == 1 else 0.5 * args.grounding_weight
            else:
                ep_cap_w = 1.60
                ep_ground_w = args.grounding_weight
            batches = make_run020_clip_batches(
                train_clips,
                args.batch_size,
                epoch,
                args.seed,
                epoch_samples=epoch_samples,
                silence_ratio=args.silence_ratio,
                synth_silence_ratio=args.synth_silence_ratio,
            )
            if supplemental_clips:
                if fixed_clips and args.max_fixed_ratio > 0.0:
                    batches = mix_supplemental_balanced(
                        batches,
                        training_records,
                        len(train_clips),
                        args.seed + epoch,
                        max_fixed_ratio=args.max_fixed_ratio,
                        fixed_debias_power=args.fixed_debias_power,
                        must_include=pair_endpoints,
                    )
                else:
                    batches = mix_cafe_into_batches(batches, training_records, len(train_clips), args.seed + epoch)
            if pairs:
                batches = colocate_pairs(batches, pairs, training_records, args.seed + epoch)
            rng_ep = np.random.default_rng(args.seed + epoch * 409)
            tl_order = rng_ep.permutation(len(train_tls)).tolist() if train_tls else []
            tl_cursor = 0

            model.train()
            augmentor.train()
            ep_stats: Counter = Counter()
            stream_steps_done = 0

            for step_i, (batch_indices, synth_flags) in enumerate(batches):
                lr_now = args.lr * _lr_factor(global_step, total_steps)
                for g in optimizer.param_groups:
                    g["lr"] = lr_now * float(g.get("lr_scale", 1.0))

                # --- Step A: Clip-level Visual + Caption + Grounding + Silence + InfoNCE + BoW ---
                batch_u8 = train_clip_store.get_batch_frames(batch_indices, executor=io_pool)
                frames = torch.from_numpy(batch_u8).to(device, non_blocking=True).permute(0, 1, 4, 2, 3).float() / 127.5 - 1.0

                chosen_sents: list[str | None] = []
                active_flags: list[bool] = []
                spans_list: list[list[float]] = []

                for bi, (idx, is_synth) in enumerate(zip(batch_indices, synth_flags)):
                    rec = training_records[idx]
                    sents = rec.get("sentences") or []
                    if is_synth or not sents:
                        if is_synth:
                            frames[bi] = _synthesize_realistic_silence(frames[bi])
                        chosen_sents.append(None)
                        active_flags.append(False)
                        spans_list.append([0.0, 0.0])
                    else:
                        pick_s = sents[int(rng_ep.integers(0, len(sents)))]
                        chosen_sents.append(pick_s)
                        active_flags.append(True)
                        ev0 = rec["events"][0] if rec.get("events") else {"start": 0.05, "end": 0.95}
                        spans_list.append([float(ev0["start"]), float(ev0["end"])])

                frames = _apply_person_crop_and_repeat_aug(
                    frames,
                    active_flags,
                    crop_sim_prob=args.crop_sim_prob,
                    repeat_frame_prob=args.repeat_frame_prob,
                )
                frames = augmentor(frames)
                tok_t = _encode_sentence_batch(chosen_sents, vocab, max_len=32).to(device)
                bow_t = _encode_bow_batch(chosen_sents, bow_lookup, bow_size).to(device)
                act_m = torch.tensor(active_flags, dtype=torch.bool, device=device)
                gt_sp = torch.tensor(spans_list, dtype=torch.float32, device=device)

                span_mask = (torch.tensor([idx < len(train_clips) for idx in batch_indices], device=device)
                             if supplemental_clips else None)
                negatives = hard_mask(batch_indices, synth_flags, pairs, device) if pairs else None
                if negatives is not None:
                    ep_stats["hard_pairs_seen"] += int(negatives.sum()) // 2
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda, cache_enabled=False):
                    loss_clip, st_clip = model.compute_clip_loss(
                        frames, tok_t, act_m, gt_sp, bow_targets=bow_t, label_smoothing=args.label_smoothing,
                        span_supervised=span_mask, hard_negatives=negatives,
                        hard_negative_weight=args.hard_negative_weight,
                        grounding_weight=ep_ground_w,
                        grounding_margin=args.grounding_margin,
                        black_margin=args.black_margin,
                        word_dropout=args.word_dropout,
                        silence_class_weight=args.silence_class_weight,
                        cap_weight=ep_cap_w,
                        dedup_infonce=True,
                    )
                scaler.scale(loss_clip).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

                for k, v in st_clip.items():
                    ep_stats[k] += float(v) / max(1, len(batches))

                # --- Step B: Interleaved Multi-Event Stream + Learned Boundary Head + Chapter Decoder ---
                if (step_i + 1) % max(1, args.stream_every) == 0:
                    sb = args.stream_batch_size
                    s_segs_list: list[np.ndarray] = []
                    s_tgts_list: list[np.ndarray] = []
                    s_chaps_list: list[list[tuple[int, int, torch.Tensor]]] = []

                    for s_bi in range(sb):
                        use_real = (train_tl_store is not None) and (len(tl_order) > 0) and (rng_ep.random() < 0.72)
                        if use_real and train_tl_store is not None:
                            if tl_cursor >= len(tl_order):
                                tl_order = rng_ep.permutation(len(train_tls)).tolist()
                                tl_cursor = 0
                            t_idx = tl_order[tl_cursor]
                            tl_cursor += 1
                            trec = train_tls[t_idx]
                            n_seg = int(trec["num_segments"])
                            raw_fr = train_tl_store.get_frames(t_idx)
                            if raw_fr.shape[0] >= n_seg * 8:
                                s_segs_list.append(raw_fr[: n_seg * 8].reshape(n_seg, 8, 224, 224, 3))
                                s_tgts_list.append(np.array(trec["targets"], dtype=np.float32))
                                ch_sp = []
                                for gch in trec.get("gt_chapters", []):
                                    refs = gch.get("references") or [gch.get("caption", "")]
                                    cs = refs[int(rng_ep.integers(0, len(refs)))]
                                    ch_sp.append(
                                        (int(gch["seg_start"]), int(gch["seg_end"]), _encode_sentence_batch([cs], vocab, max_len=32)[0])
                                    )
                                s_chaps_list.append(ch_sp)
                                continue

                        # Fallback / 28% synthetic multi-chapter stream stitched from real clips
                        syn_segs, syn_tgts, syn_chaps = compose_synthetic_multi_event_stream(
                            train_clip_store,
                            train_active_indices,
                            train_silence_indices,
                            vocab,
                            rng_ep,
                            num_segments=8,
                            max_len=32,
                        )
                        s_segs_list.append(syn_segs)
                        s_tgts_list.append(syn_tgts)
                        s_chaps_list.append(syn_chaps)

                    s_arr = np.stack(s_segs_list, axis=0)  # (SB, S, 8, 224, 224, 3)
                    sb_cur, s_len = s_arr.shape[0], s_arr.shape[1]
                    s_tensor = torch.from_numpy(s_arr).to(device, non_blocking=True).permute(0, 1, 2, 5, 3, 4).float() / 127.5 - 1.0
                    # Temporally-consistent augmentation across the entire S*8 stream!
                    s_tensor = augmentor(s_tensor.reshape(sb_cur, s_len * 8, 3, 224, 224)).view(sb_cur, s_len, 8, 3, 224, 224)
                    b_tgts = torch.from_numpy(np.stack(s_tgts_list, axis=0)).to(device)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda, cache_enabled=False):
                        loss_stream, st_stream = model.compute_stream_chapter_loss(
                            s_tensor, b_tgts, s_chaps_list, label_smoothing=args.label_smoothing
                        )
                    scaler.scale(loss_stream).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()

                    stream_steps_done += 1
                    for k, v in st_stream.items():
                        ep_stats[k] += float(v)

                global_step += 1

            for k in ("stream_total_loss", "boundary_loss", "coherence_loss", "chap_cap_loss", "chap_nce_loss", "chap_tok_acc"):
                if stream_steps_done > 0:
                    ep_stats[k] /= float(stream_steps_done)

            # End-of-epoch validation on Charades Val (48) + Unseen CCTV (120) + Unseen timelines
            val_char = evaluate_clip_split(
                model, val_char_store, vocab, device=device, beam_size=1, batch_size=16, measure_grounding=True
            )
            val_cctv = (
                evaluate_clip_split(
                    model, val_cctv_store, vocab, device=device, beam_size=1, batch_size=16, measure_grounding=True
                )
                if val_cctv_store is not None
                else None
            )
            val_tl_fast = None
            if val_tl_all_store is not None and len(val_tl_all_store) > 0:
                val_tl_fast = evaluate_multi_event_timelines(
                    model, val_tl_all_store, vocab, device=device, boundary_thresh=args.boundary_thresh, beam_size=1
                )

            score = composite_run020_score(val_char, val_tl_fast, val_cctv=val_cctv)
            is_best = score > best_score
            m = val_char["metrics"]
            mc = val_cctv["metrics"] if val_cctv else {}
            gc_info = (val_cctv or val_char).get("grounding") or {}
            bnd_f1 = float(val_tl_fast["boundary_learned"]["f1_primary"]) if val_tl_fast else 0.0
            ch_rl = float(val_tl_fast["oracle_chapter_caption_metrics"]["rouge_l"]) if val_tl_fast else 0.0

            ep_row = {
                "epoch": epoch,
                "global_step": global_step,
                "train_cap_loss": round(ep_stats["cap_loss"], 4),
                "train_ground_loss": round(ep_stats["ground_loss"], 4),
                "train_swap_acc": round(ep_stats["swap_acc"], 4),
                "train_black_acc": round(ep_stats["black_acc"], 4),
                "train_bow_loss": round(ep_stats["bow_loss"], 4),
                "hard_pairs_seen": int(ep_stats["hard_pairs_seen"]),
                "train_nce_loss": round(ep_stats["infonce_loss"], 4),
                "train_bnd_loss": round(ep_stats["boundary_loss"], 4),
                "train_chap_loss": round(ep_stats["chap_cap_loss"], 4),
                "val_bleu1": round(m["bleu1"], 4),
                "val_bleu4": round(m["bleu4"], 4),
                "val_meteor": round(m["meteor"], 4),
                "val_rouge_l": round(m["rouge_l"], 4),
                "val_cider": round(m["cider"], 4),
                "val_wls_rouge": round(val_char["live_score_rouge"]["wLS"], 4),
                "val_sil": f"{val_char['silence_correct']}/{val_char['silence_total']}",
                "val_char_uniq": round(float(val_char.get("unique_caption_ratio", 0.0)), 4),
                "val_cctv_rouge_l": round(float(mc.get("rouge_l", 0.0)), 4),
                "val_cctv_cider": round(float(mc.get("cider", 0.0)), 4),
                "val_cctv_sil": (
                    f"{val_cctv['silence_correct']}/{val_cctv['silence_total']}" if val_cctv else "0/0"
                ),
                "val_cctv_uniq": round(float(val_cctv.get("unique_caption_ratio", 0.0)), 4) if val_cctv else 0.0,
                "val_gnd_other": round(float(gc_info.get("real_better_than_other_rate", 0.0)), 4),
                "val_gnd_black": round(float(gc_info.get("real_better_than_black_rate", 0.0)), 4),
                "val_bnd_f1_4s": round(bnd_f1, 4),
                "val_chap_rouge_l": round(ch_rl, 4),
                "avg_words": round(m["avg_pred_words"], 1),
                "score": round(score, 4),
                "is_best": is_best,
                "elapsed_sec": round(time.monotonic() - t_train_start, 1),
            }
            history.append(ep_row)
            atomic_json(arm_dir / "epoch_history.json", history)

            payload = {
                "format": "pbl6-chapter-scratch-020-v1",
                "arch_name": model.arch_name,
                "initialization": model._initialization,
                "zero_pretrain": True,
                "dim": cfg.dim,
                "dec_layers": args.dec_layers,
                "vocab_size": len(vocab.words),
                "bow_size": bow_size,
                "epoch": epoch,
                "score": score,
                "model": model.state_dict(),
            }
            atomic_checkpoint(last_path, payload)
            if is_best:
                best_score = score
                atomic_checkpoint(best_path, payload)
                best_meta = dict(ep_row)
                best_meta["checkpoint_sha256"] = file_hash(best_path)
                atomic_json(arm_dir / "best_meta.json", best_meta)

            sample_q = next((q["pred"] for q in val_char["qualitative"] if not q["is_silence"]), "")
            print(
                f"[Run020] Ep {epoch:02d}/{args.epochs} | cap={ep_row['train_cap_loss']:.3f} gnd={ep_row['train_ground_loss']:.3f} "
                f"bow={ep_row['train_bow_loss']:.3f} nce={ep_row['train_nce_loss']:.3f} bnd={ep_row['train_bnd_loss']:.3f} | "
                f"Char(R-L={m['rouge_l']:.3f} sil={ep_row['val_sil']} uniq={ep_row['val_char_uniq']:.2f}) "
                f"CCTV(R-L={ep_row['val_cctv_rouge_l']:.3f} sil={ep_row['val_cctv_sil']} uniq={ep_row['val_cctv_uniq']:.2f}) "
                f"Gnd(oth={ep_row['val_gnd_other']:.2f} blk={ep_row['val_gnd_black']:.2f}) "
                f"BndF1={bnd_f1:.3f} {'*BEST*' if is_best else ''} | ex: {sample_q!r}",
                flush=True,
            )
    finally:
        io_pool.shutdown(wait=False)

    # --- FINAL FULL EVALUATION ON BEST CHECKPOINT ---
    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    model.eval()

    # Export clean FP16 deployment checkpoint + vocabulary for direct drop-in into pbl6_ai_package/weights/
    deploy_state = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in best_ckpt["model"].items()}
    deploy_payload = {
        "format": "pbl6-chapter-scratch-020-deploy-v1",
        "arch_name": model.arch_name,
        "initialization": "random",
        "zero_pretrain": True,
        "dim": cfg.dim,
        "dec_layers": args.dec_layers,
        "vocab_size": len(vocab.words),
        "bow_size": bow_size,
        "epoch": best_ckpt["epoch"],
        "score": best_ckpt["score"],
        "model": deploy_state,
    }
    deploy_path = arm_dir / "online_lvc_chapter_scratch_deploy.pt"
    atomic_checkpoint(deploy_path, deploy_payload)
    atomic_json(arm_dir / "chapter_vocabulary.json", vocab_json)

    print("[RUN020] Running final beam evaluation across ALL unseen clip & multi-event timeline benchmarks...", flush=True)
    final_char = evaluate_clip_split(
        model, val_char_store, vocab, device=device, beam_size=args.beam_size, batch_size=16,
        measure_latency=True, measure_grounding=True,
    )
    final_cctv = (
        evaluate_clip_split(
            model, val_cctv_store, vocab, device=device, beam_size=args.beam_size, batch_size=16,
            measure_latency=False, measure_grounding=True,
        )
        if val_cctv_store is not None
        else None
    )

    tl_uca_store = CompactMediaStore(data_root, val_tl_uca, preload=True, workers=4) if val_tl_uca else None
    tl_anet_store = CompactMediaStore(data_root, val_tl_anet, preload=True, workers=4) if val_tl_anet else None
    tl_char_store = CompactMediaStore(data_root, val_tl_char, preload=True, workers=4) if val_tl_char else None

    ev_tl_uca = evaluate_multi_event_timelines(model, tl_uca_store, vocab, device=device, boundary_thresh=args.boundary_thresh, beam_size=args.beam_size) if tl_uca_store else None
    ev_tl_anet = evaluate_multi_event_timelines(model, tl_anet_store, vocab, device=device, boundary_thresh=args.boundary_thresh, beam_size=args.beam_size) if tl_anet_store else None
    ev_tl_char = evaluate_multi_event_timelines(model, tl_char_store, vocab, device=device, boundary_thresh=args.boundary_thresh, beam_size=args.beam_size) if tl_char_store else None
    ev_tl_all = evaluate_multi_event_timelines(model, val_tl_all_store, vocab, device=device, boundary_thresh=args.boundary_thresh, beam_size=args.beam_size) if val_tl_all_store else None

    result = {
        "state": "finished",
        "arch_name": model.arch_name,
        "initialization": model._initialization,
        "zero_pretrain": True,
        "dim": cfg.dim,
        "dec_layers": args.dec_layers,
        "vocab_size": len(vocab.words),
        "bow_size": bow_size,
        "parameters": n_params,
        "deploy_checkpoint_mb": round(deploy_path.stat().st_size / (1024 * 1024), 2),
        "deploy_checkpoint_sha256": file_hash(deploy_path),
        "best_meta": best_meta,
        "source_stats": manifest["source_stats"],
        "charades_val": final_char,
        "cctv_sent_val": final_cctv,
        "timelines_val_uca": ev_tl_uca,
        "timelines_val_anet": ev_tl_anet,
        "timelines_val_charades": ev_tl_char,
        "timelines_all_unseen": ev_tl_all,
        "epoch_history": history,
    }
    atomic_json(arm_dir / "result.json", result)
    atomic_json(out_dir / "result.json", result)
    build_run020_report(result, manifest, out_dir)

    del model, optimizer, scaler
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
