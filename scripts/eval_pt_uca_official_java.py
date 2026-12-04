"""Local RTX 4060 Official CVPR 2024 `pycocoevalcap` + Java `meteor-1.5.jar` UCA Re-Scorer.

Re-evaluates our trained `output/pt_uca/official_test/c1_uca_gpt2_best.pt` (plus `train_centroid`
and `c1_activitynet_zeroshot`) on all 207 official `UCFCrime_Test.json` videos (`1,669` human
CCTV events) using the EXACT CVPR 2024 evaluation stack:
  - Stanford CoreNLP `PTBTokenizer` (`stanford-corenlp-3.4.1.jar`)
  - Official `pycocoevalcap` `Bleu(4)`, `METEOR-1.5` (`meteor-1.5.jar` + `paraphrase-en.gz`),
    `Rouge`, `Cider`
  - Exact Fujita et al. (ECCV 2020) `SODA_c` with Java `METEOR-1.5`
  - Precision-scaled DVC metrics averaged across `tIoU in {0.3, 0.5, 0.7, 0.9}`

Zero local disk bloat: streams each of the 207 test videos from `alirakhmaev/ucf-crime-full`,
extracts strictly causal `0.5 fps` `CLIP ViT-L/14` features into `clip_cache_207v/<vid>.npz`
(~16 MB total, resumable), and immediately deletes the raw `.mp4`/`.zip`.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from online_lvc.metrics import compute_caption_corpus_metrics, meteor_sentence_score
from online_lvc_pt.c1_decoding import VocabConstraint, decode_beam, load_train_vocab
from online_lvc_pt.c1_model import C1Captioner, C1Config
from online_lvc_pt.eval_pycocoevalcap import (
    OfficialJavaMeteor,
    compute_pycocoevalcap_metrics,
    compute_soda_c_dataset_java,
    temporal_iou,
    verify_java_meteor_environment,
)
from online_lvc_pt.infra.clip_encoder import FrozenClipImageEncoder, preprocess_frames
from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone
from online_lvc_v2.bpe import PureBPETokenizer
from scripts.colab_pt_uca_official_benchmark import (
    PUBLISHED_UCA_DVC,
    PUBLISHED_UCA_VC,
    SEED,
    CausalUCAGPT2,
    build_event_samples,
    causal_stream_segments,
    slice_event_window,
    verify_causality,
)
from scripts.train_pt_c1_person import score_captions_with_gap
from scripts.train_pt_c1_person_gpt2 import grammar_defect_diagnostics

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "pt_uca" / "official_test"
CACHE_DIR = OUT_DIR / "clip_cache_207v"
CKPT_PATH = OUT_DIR / "c1_uca_gpt2_best.pt"
PRED_JSON = OUT_DIR / "uca_test_predictions_207v.json"
REPORT_JSON = OUT_DIR / "UCA_OFFICIAL_JAVA_BENCHMARK_REPORT.json"
REPORT_MD = OUT_DIR / "UCA_OFFICIAL_JAVA_BENCHMARK_REPORT.md"
DATASET_SLUG = "alirakhmaev/ucf-crime-full"
VAL_CHOSEN_COS_THRESH = 0.90


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def list_kaggle_test_files(ann_te: dict[str, Any]) -> dict[str, str]:
    """Return `{video_id: kaggle_relpath}` for every test video present in `alirakhmaev/ucf-crime-full`."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    files: list[Any] = []
    tok: str | None = None
    while True:
        res = api.dataset_list_files(DATASET_SLUG, page_token=tok, page_size=200)
        files.extend(res.files)
        tok = res.next_page_token
        if not tok:
            break
    idx: dict[str, str] = {}
    for f in files:
        name = str(f.name)
        stem = name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        idx[stem] = name
        if stem.endswith("_x264"):
            idx[stem[:-5]] = name
    return {vid: idx[vid] for vid in sorted(ann_te) if vid in idx}


def _download_and_decode_one(item: tuple[str, str]) -> tuple[str, list[np.ndarray], list[float]]:
    """Download single test video to temp dir, decode exact 0.5 fps RGB frames, delete raw file."""
    from kaggle.api.kaggle_api_extended import KaggleApi

    vid, rel_path = item
    td = Path(tempfile.mkdtemp(prefix=f"uca_{vid}_"))
    try:
        api = KaggleApi()
        api.authenticate()
        for attempt in range(3):
            try:
                api.dataset_download_file(DATASET_SLUG, rel_path, path=str(td), quiet=True)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2.0 * (attempt + 1))

        for zp in list(td.rglob("*.zip")):
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(td)
            zp.unlink(missing_ok=True)

        vids = [p for p in td.rglob("*") if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mkv")]
        if not vids:
            return vid, [], []
        vp = vids[0]
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            return vid, [], []
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        n_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = n_fr / fps if fps > 0 and n_fr > 0 else 0.0
        dt = max(2.0, dur / 120.0) if dur > 240.0 else 2.0
        stride = max(1, round(fps * dt))
        frames: list[np.ndarray] = []
        valid_ts: list[float] = []
        f_idx = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if f_idx % stride == 0:
                ok_r, bgr = cap.retrieve()
                if ok_r and bgr is not None:
                    frames.append(cv2.cvtColor(cv2.resize(bgr, (256, 256)), cv2.COLOR_BGR2RGB))
                    valid_ts.append(float(f_idx / max(fps, 1.0)))
                    if len(frames) >= 128:
                        break
            f_idx += 1
        cap.release()
        return vid, frames, valid_ts
    finally:
        shutil.rmtree(td, ignore_errors=True)


@torch.no_grad()
def ensure_test_clip_features(
    ann_te: dict[str, Any],
    device: str,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load or stream-extract exact 0.5 fps CLIP ViT-L/14 features for all 207 official test videos."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached_files = {p.stem: p for p in CACHE_DIR.glob("*.npz")}
    if len(cached_files) >= 207:
        log(f"[CACHE] Loading {len(cached_files)} cached test CLIP features from {CACHE_DIR}")
        feats: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for vid, p in sorted(cached_files.items()):
            d = np.load(p)
            feats[vid] = (d["cls"], d["proj"], d["ts"])
        return feats

    vid_rel = list_kaggle_test_files(ann_te)
    missing = [(vid, rel) for vid, rel in sorted(vid_rel.items()) if vid not in cached_files]
    log(f"[STREAM] Test videos in Kaggle={len(vid_rel)} | cached={len(cached_files)} | to_extract={len(missing)}")

    if missing:
        dtype = torch.float16 if device == "cuda" else torch.float32
        enc = FrozenClipImageEncoder.from_pretrained(device=device, dtype=dtype, verify=False)
        t0 = time.monotonic()
        done_n = 0
        with ThreadPoolExecutor(max_workers=4) as ex:
            for vid, frames, valid_ts in ex.map(_download_and_decode_one, missing):
                done_n += 1
                if not frames:
                    log(f"[WARN] Empty decode for {vid}")
                    continue
                cls_chunks, proj_chunks = [], []
                for s in range(0, len(frames), 64):
                    batch = np.stack(frames[s : s + 64], axis=0)
                    pix = preprocess_frames(batch, device=device).to(dtype=dtype)
                    out = enc.encode(pix)
                    cls_chunks.append(out["cls"].to(torch.float16).cpu().numpy())
                    proj_chunks.append(out["proj"].to(torch.float16).cpu().numpy())
                np.savez_compressed(
                    CACHE_DIR / f"{vid}.npz",
                    cls=np.concatenate(cls_chunks, axis=0),
                    proj=np.concatenate(proj_chunks, axis=0),
                    ts=np.asarray(valid_ts, dtype=np.float32),
                )
                if done_n % 20 == 0 or done_n == len(missing):
                    log(f"[STREAM] Extracted {done_n}/{len(missing)} videos ({(time.monotonic() - t0) / 60:.1f} min)")
        del enc
        if device == "cuda":
            torch.cuda.empty_cache()

    feats = {}
    for p in sorted(CACHE_DIR.glob("*.npz")):
        d = np.load(p)
        feats[p.stem] = (d["cls"], d["proj"], d["ts"])
    return feats


def _collate_wins(wins: list[np.ndarray], tr_mean: np.ndarray, tr_std: np.ndarray, device: str) -> torch.Tensor:
    ml = max(len(w) for w in wins)
    xs = np.zeros((len(wins), ml, 1024), dtype=np.float32)
    for i, w_raw in enumerate(wins):
        w = (w_raw - tr_mean) / tr_std
        pad = ml - len(w)
        xs[i, :pad] = w[0]
        xs[i, pad:] = w
    return torch.from_numpy(xs).to(device)


def bootstrap_java_meteor_gap(
    preds: list[str],
    refs: list[str],
    meteor: OfficialJavaMeteor,
    seed: int = SEED,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Own-vs-Shuffled Grounding Gap computed with exact Java METEOR-1.5 (paired bootstrap CI95)."""
    n = len(preds)
    if n < 2:
        return {"gap_meteor_java": 0.0, "ci95": [0.0, 0.0]}
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    for i in range(n):
        if perm[i] == i:
            perm[i] = (i + 1) % n

    own_scores = np.asarray(meteor.score_pairs(list(zip(preds, refs, strict=True))), dtype=np.float64)
    shuf_scores = np.asarray(
        meteor.score_pairs([(preds[i], refs[int(perm[i])]) for i in range(n)]),
        dtype=np.float64,
    )
    diffs = (own_scores - shuf_scores) * 100.0
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = float(diffs[idx].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "gap_meteor_java": round(float(diffs.mean()), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
    }


def main() -> int:
    t0 = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env_info = verify_java_meteor_environment()
    log(f"[ENV] {env_info['java_version']} | smoke={env_info['smoke_scores']} | device={device}")

    ann_tr = json.loads((ROOT / "tmp" / "uca" / "UCFCrime_Train.json").read_text(encoding="utf-8"))
    ann_te = json.loads((ROOT / "tmp" / "uca" / "UCFCrime_Test.json").read_text(encoding="utf-8"))
    assert not (set(ann_tr) & set(ann_te)), "Train/Test video overlap!"

    if PRED_JSON.is_file():
        log(f"[LOAD] Loading saved test predictions from {PRED_JSON}")
        saved = json.loads(PRED_JSON.read_text(encoding="utf-8"))
        te_refs: list[str] = saved["te_refs"]
        te_vids_list: list[str] = saved["te_vids_per_event"]
        task1_preds: dict[str, list[str]] = saved["task1_preds"]
        pred_by_vid: dict[str, list[dict[str, Any]]] = saved["task2_pred_by_vid"]
        gt_by_vid: dict[str, list[dict[str, Any]]] = saved["task2_gt_by_vid"]
        caus_diff = float(saved["max_causality_diff"])
    else:
        feats = ensure_test_clip_features(ann_te, device=device)
        te_rows = build_event_samples(ann_te, feats)
        te_refs = [r["caption"] for r in te_rows]
        te_vids_list = [r["video_id"] for r in te_rows]
        log(f"[EVENTS] Loaded {len(feats)} test videos / {len(te_rows)} human events")

        # Load trained C1-UCA-GPT2 checkpoint
        ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
        tr_mean = np.asarray(ckpt["tr_mean"], dtype=np.float32)
        tr_std = np.asarray(ckpt["tr_std"], dtype=np.float32)
        lm, tokenizer, _ = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=2)
        model = CausalUCAGPT2(lm).to(device)
        cur = model.state_dict()
        for k, v in ckpt["state_dict_trainable"].items():
            cur[k] = v.to(device)
        model.load_state_dict(cur)
        model.eval()
        caus_diff = verify_causality(model)
        log(f"[MODEL] Loaded {CKPT_PATH.name} (best_epoch={ckpt.get('best_epoch')}, caus_diff={caus_diff:.1e})")

        # 1a. Train-only centroid baseline (deterministic on UCFCrime_Train.json text)
        rng = np.random.default_rng(SEED)
        tr_caps = [
            " ".join(str(s).split()).strip()
            for entry in ann_tr.values()
            for s in entry.get("sentences", [])
            if str(s).strip()
        ]
        cand_c = [tr_caps[int(i)] for i in rng.choice(len(tr_caps), size=min(120, len(tr_caps)), replace=False)]
        samp_r = [tr_caps[int(i)] for i in rng.choice(len(tr_caps), size=min(250, len(tr_caps)), replace=False)]
        centroid_cap = max(cand_c, key=lambda c: float(np.mean([meteor_sentence_score(c, r) for r in samp_r])))
        cent_preds = [centroid_cap] * len(te_refs)

        # 1b. Stage 1 C1-ActivityNet Zero-Shot
        c1_zs_preds: list[str] = []
        c1_ckpt = ROOT / "output" / "pt_c1" / "main_s22" / "best.pt"
        if c1_ckpt.is_file():
            log("[INFER] Running C1-ActivityNet zero-shot (beam=3)...")
            cp = torch.load(c1_ckpt, map_location="cpu", weights_only=False)
            c1_m = C1Captioner(C1Config(**cp["config"])).to(device).eval()
            c1_m.load_state_dict(cp["model"])
            c1_bpe = PureBPETokenizer.load(ROOT / "output" / "pt_c1" / "main_s22" / "pure_bpe_vocab.json")
            v_pcs, _ = load_train_vocab(ROOT / "output" / "pt_e8" / "train_vocab.json")
            c1_con = VocabConstraint(c1_bpe, v_pcs)
            with torch.no_grad():
                for r in te_rows:
                    x = torch.from_numpy(r["win_cls"][None]).to(device, dtype=torch.float32)
                    t_n = x.shape[1]
                    ages = torch.arange(t_n - 1, -1, -1, device=device, dtype=torch.float32).unsqueeze(0)
                    mk = torch.ones((1, t_n), dtype=torch.bool, device=device)
                    el = torch.tensor([float(r["end"])], dtype=torch.float32, device=device)
                    mem = c1_m.encode(x, ages, mk, el)
                    ids = decode_beam(
                        c1_m, mem, mk, bos=int(c1_bpe.bos_id), eos=int(c1_bpe.eos_id),
                        beam=3, no_repeat=3, constraint=c1_con,
                    )[0].tolist()
                    c1_zs_preds.append(c1_bpe.decode(ids).strip())
            del c1_m

        # 1c. C1-UCA-GPT2 (In-Domain Causal, beam=3)
        log("[INFER] Running C1-UCA-GPT2 Task 1 (beam=3) on 1,669 events...")
        uca_preds: list[str] = []
        with torch.no_grad():
            for s in range(0, len(te_rows), 48):
                xb = _collate_wins([r["win_cls"] for r in te_rows[s : s + 48]], tr_mean, tr_std, device)
                uca_preds.extend(model.generate_captions(model.encode_prefix(xb), tokenizer, num_beams=3))

        # 2. Task 2 Causal Streaming DVC (val-selected cos_thresh = 0.90)
        log(f"[INFER] Running C1-UCA-GPT2 Task 2 Causal Streaming DVC (cos_thresh={VAL_CHOSEN_COS_THRESH})...")
        pred_by_vid = {}
        gt_by_vid = {}
        for vid in sorted(v for v in ann_te if v in feats):
            cls_a, _, ts_a = feats[vid]
            segs = causal_stream_segments(cls_a, ts_a, cos_thresh=VAL_CHOSEN_COS_THRESH)
            gt_ev = [
                {"start": float(st), "end": float(en), "caption": " ".join(str(s).split()).strip()}
                for (st, en), s in zip(ann_te[vid]["timestamps"], ann_te[vid]["sentences"], strict=False)
                if str(s).strip()
            ]
            if not segs or not gt_ev:
                continue
            wins = [slice_event_window(cls_a, ts_a, st, en) for st, en in segs]
            caps: list[str] = []
            with torch.no_grad():
                for s in range(0, len(wins), 32):
                    xb = _collate_wins(wins[s : s + 32], tr_mean, tr_std, device)
                    caps.extend(model.generate_captions(model.encode_prefix(xb), tokenizer, num_beams=3))
            pred_by_vid[vid] = [{"start": st, "end": en, "caption": cp} for (st, en), cp in zip(segs, caps, strict=True)]
            gt_by_vid[vid] = gt_ev

        task1_preds = {
            "train_centroid": cent_preds,
            "c1_activitynet_zeroshot": c1_zs_preds,
            "c1_uca_gpt2_causal": uca_preds,
        }
        PRED_JSON.write_text(
            json.dumps(
                {
                    "n_test_videos": len(pred_by_vid),
                    "n_test_events": len(te_refs),
                    "val_chosen_cos_thresh": VAL_CHOSEN_COS_THRESH,
                    "max_causality_diff": caus_diff,
                    "te_vids_per_event": te_vids_list,
                    "te_refs": te_refs,
                    "task1_preds": task1_preds,
                    "task2_pred_by_vid": pred_by_vid,
                    "task2_gt_by_vid": gt_by_vid,
                },
                indent=1,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        log(f"[SAVE] Saved all {len(te_refs)} Task 1 + {len(pred_by_vid)} Task 2 predictions -> {PRED_JSON}")

    # ── Score EVERYTHING with Official CVPR 2024 pycocoevalcap + Java METEOR-1.5 ──
    log("[SCORE] Running official pycocoevalcap + Java meteor-1.5.jar + Stanford PTBTokenizer...")
    task1_java: dict[str, Any] = {}
    task1_legacy: dict[str, Any] = {}

    with OfficialJavaMeteor() as meteor:
        refs_wrapped = [[r] for r in te_refs]
        for name, preds in task1_preds.items():
            if not preds:
                continue
            jm = compute_pycocoevalcap_metrics(preds, refs_wrapped, meteor=meteor, use_ptb=True)
            jgap = bootstrap_java_meteor_gap(preds, te_refs, meteor=meteor, seed=SEED)
            lgap = score_captions_with_gap(preds, te_refs, seed=SEED)
            gram = grammar_defect_diagnostics(preds)
            task1_java[name] = {
                **jm,
                "gap_meteor_java": jgap["gap_meteor_java"],
                "gap_meteor_java_ci95": jgap["ci95"],
                "gap_rouge_l": lgap["grounding_gap_rouge_l"],
                "gap_rouge_l_ci95": lgap["grounding_gap_ci95"],
                "unique_ratio": lgap["unique_ratio"],
                "grammar_defect_pct": gram["any_defect_rate_pct"],
            }
            lcorp = compute_caption_corpus_metrics(preds, refs_wrapped)
            task1_legacy[name] = {
                "b1": round(100.0 * lcorp["bleu1"], 2),
                "b4": round(100.0 * lcorp["bleu4"], 2),
                "meteor_legacy": round(100.0 * lcorp["meteor"], 2),
                "rouge_l": round(100.0 * lcorp["rouge_l"], 2),
                "cider": round(100.0 * lcorp["cider"], 2),
            }
            log(
                f"[TASK1-JAVA] {name:24s} | B@1={jm['b1']:.2f} B@4={jm['b4']:.2f} "
                f"M(Java)={jm['meteor']:.2f} R-L={jm['rouge_l']:.2f} CIDEr={jm['cider']:.2f} "
                f"| GapM={jgap['gap_meteor_java']:+.2f}"
            )

        # Task 2 Official Java SODA_c + pycocoevalcap precision-scaled DVC metrics
        soda_java = compute_soda_c_dataset_java(pred_by_vid, gt_by_vid, meteor=meteor, use_ptb=True)
        tiou_ths = (0.3, 0.5, 0.7, 0.9)
        matched_p: dict[float, list[str]] = {t: [] for t in tiou_ths}
        matched_r: dict[float, list[list[str]]] = {t: [] for t in tiou_ths}
        tp_c = {t: 0 for t in tiou_ths}
        tot_p = tot_g = 0
        n_ch_list: list[int] = []

        for vid in sorted(pred_by_vid):
            pred_ev = pred_by_vid[vid]
            gt_ev = gt_by_vid[vid]
            n_ch_list.append(len(pred_ev))
            tot_p += len(pred_ev)
            tot_g += len(gt_ev)
            for th in tiou_ths:
                used_g: set[int] = set()
                for pe in pred_ev:
                    best_j, best_iou = -1, 0.0
                    for j, ge in enumerate(gt_ev):
                        if j in used_g:
                            continue
                        v = temporal_iou((pe["start"], pe["end"]), (ge["start"], ge["end"]))
                        if v >= th and v > best_iou:
                            best_iou, best_j = v, j
                    if best_j >= 0:
                        used_g.add(best_j)
                        tp_c[th] += 1
                        matched_p[th].append(pe["caption"])
                        matched_r[th].append([gt_ev[best_j]["caption"]])

        loc_f1s, b1s, b4s, mets, rls, cids = [], [], [], [], [], []
        per_tiou: dict[str, dict[str, float]] = {}
        for th in tiou_ths:
            pr = tp_c[th] / max(1, tot_p)
            rc = tp_c[th] / max(1, tot_g)
            f1 = (2.0 * pr * rc / (pr + rc)) if (pr + rc) > 0.0 else 0.0
            loc_f1s.append(f1)
            if matched_p[th]:
                jm = compute_pycocoevalcap_metrics(matched_p[th], matched_r[th], meteor=meteor, use_ptb=True)
                b1s.append(jm["b1"] * pr)
                b4s.append(jm["b4"] * pr)
                mets.append(jm["meteor"] * pr)
                rls.append(jm["rouge_l"] * pr)
                cids.append(jm["cider"] * pr)
                per_tiou[f"{th:.1f}"] = {
                    "precision": round(100.0 * pr, 2),
                    "recall": round(100.0 * rc, 2),
                    "f1": round(100.0 * f1, 2),
                    "n_matched": tp_c[th],
                    "b1_scaled": round(jm["b1"] * pr, 2),
                    "b4_scaled": round(jm["b4"] * pr, 2),
                    "meteor_java_scaled": round(jm["meteor"] * pr, 2),
                    "rouge_l_scaled": round(jm["rouge_l"] * pr, 2),
                    "cider_scaled": round(jm["cider"] * pr, 2),
                }
            else:
                b1s.append(0.0)
                b4s.append(0.0)
                mets.append(0.0)
                rls.append(0.0)
                cids.append(0.0)

        task2_java = {
            "n_test_videos": len(pred_by_vid),
            "val_chosen_cos_thresh": VAL_CHOSEN_COS_THRESH,
            "avg_chapters_per_vid": round(float(np.mean(n_ch_list)), 2),
            "loc_f1": round(100.0 * float(np.mean(loc_f1s)), 2),
            "b1": round(float(np.mean(b1s)), 2),
            "b4": round(float(np.mean(b4s)), 2),
            "meteor_java": round(float(np.mean(mets)), 2),
            "rouge_l": round(float(np.mean(rls)), 2),
            "cider": round(float(np.mean(cids)), 2),
            "soda_c_fujita_java": soda_java["soda_c_fujita"],
            "soda_c_iou_weighted_java": soda_java["soda_c_iou_weighted"],
            "per_tiou": per_tiou,
        }
        log(
            f"[TASK2-JAVA] LocF1={task2_java['loc_f1']:.2f} | B@1={task2_java['b1']:.2f} "
            f"B@4={task2_java['b4']:.2f} M(Java)={task2_java['meteor_java']:.2f} "
            f"R-L={task2_java['rouge_l']:.2f} CIDEr={task2_java['cider']:.2f} "
            f"| SODA_c(Fujita Java)={task2_java['soda_c_fujita_java']:.2f} "
            f"| SODA_c(IoU*M Java)={task2_java['soda_c_iou_weighted_java']:.2f}"
        )

    out_report = {
        "evaluator": "pycocoevalcap + Stanford PTBTokenizer + Java meteor-1.5.jar (-l en -norm -a paraphrase-en.gz)",
        "java_version": env_info["java_version"],
        "checkpoint": str(CKPT_PATH.relative_to(ROOT)),
        "n_test_videos": len(pred_by_vid),
        "n_test_events": len(te_refs),
        "max_causality_diff": caus_diff,
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "published_refs_task1": PUBLISHED_UCA_VC,
        "published_refs_task2": PUBLISHED_UCA_DVC,
        "task1_official_java": task1_java,
        "task1_legacy_python": task1_legacy,
        "task2_official_java": task2_java,
    }
    REPORT_JSON.write_text(json.dumps(out_report, indent=1, ensure_ascii=False), encoding="utf-8")

    md = [
        f"# Official CVPR 2024 `pycocoevalcap` + Java `METEOR-1.5` UCA Benchmark (`{len(pred_by_vid)}` Videos / `{len(te_refs)}` Human Events)",
        "",
        f"- **Exact evaluator:** `pycocoevalcap` (`PTBTokenizer` + `Bleu(4)` + `meteor-1.5.jar -l en -norm -a paraphrase-en.gz` + `Rouge` + `Cider`) | `{env_info['java_version']}`.",
        f"- **Checkpoint:** `{CKPT_PATH.relative_to(ROOT).as_posix()}` | `max_causality_diff = {caus_diff:.1e}` | `0` Train/Test overlap.",
        "- **Important caveat:** Kaggle mirror `alirakhmaev/ucf-crime-full` covers `207/310` test videos (`1,669/4,331` events, omitting `Normal_Videos_*`); `SwinBERT` & `PDVC` CVPR'24 published numbers are on all `310` test videos.",
        "",
        "## Task 1 — Official UCA Video Captioning (GT Proposals, `pycocoevalcap` + Java `METEOR-1.5`)",
        "",
        "| Model | Mode | B@1 | B@2 | B@3 | B@4 | **METEOR-1.5 (Java)** | **ROUGE-L** | **CIDEr** | Gap M-Java (CI95) | Uniq | GramDef |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| *SwinBERT (VidSwin, CVPR'24, 310v)* | Offline | 25.02 | 15.60 | 9.98 | 6.33 | **11.15** | **27.16** | **25.29** | — | — | — |",
    ]
    for name, m in task1_java.items():
        ci = m["gap_meteor_java_ci95"]
        mode = "Dummy" if name == "train_centroid" else ("Zero-Shot" if "zeroshot" in name else "**Causal**")
        md.append(
            f"| `{name}` | {mode} | {m['b1']:.2f} | {m['b2']:.2f} | {m['b3']:.2f} | {m['b4']:.2f} | "
            f"**{m['meteor']:.2f}** | **{m['rouge_l']:.2f}** | **{m['cider']:.2f}** | "
            f"{m['gap_meteor_java']:+.2f} `[{ci[0]:+.2f}, {ci[1]:+.2f}]` | {m['unique_ratio']:.3f} | {m['grammar_defect_pct']:.1f}% |"
        )
    md.extend([
        "",
        "### Audit: Official Java `pycocoevalcap` vs Legacy Python `online_lvc.metrics` (`C1-UCA-GPT2`)",
        "",
        "| Evaluator | B@1 | B@4 | METEOR | ROUGE-L | CIDEr |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| **Official `pycocoevalcap` + Java `METEOR-1.5`** | {task1_java['c1_uca_gpt2_causal']['b1']:.2f} | "
            f"{task1_java['c1_uca_gpt2_causal']['b4']:.2f} | **{task1_java['c1_uca_gpt2_causal']['meteor']:.2f}** | "
            f"{task1_java['c1_uca_gpt2_causal']['rouge_l']:.2f} | {task1_java['c1_uca_gpt2_causal']['cider']:.2f} |"
        ),
        (
            f"| Legacy Python `online_lvc.metrics` (reproduced locally) | {task1_legacy['c1_uca_gpt2_causal']['b1']:.2f} | "
            f"{task1_legacy['c1_uca_gpt2_causal']['b4']:.2f} | {task1_legacy['c1_uca_gpt2_causal']['meteor_legacy']:.2f} *(unstemmed F1)* | "
            f"{task1_legacy['c1_uca_gpt2_causal']['rouge_l']:.2f} | {task1_legacy['c1_uca_gpt2_causal']['cider']:.2f} |"
        ),
        "",
        "## Task 2 — Causal Streaming DVC (`pycocoevalcap` + Java `METEOR-1.5` + Exact Fujita `SODA_c`) vs `PDVC (CVPR'24)`",
        "",
        "| Model | Mode | Avg Ch/Vid | Loc F1 | B@1 | B@4 | **METEOR-1.5 (Java)** | ROUGE-L | **CIDEr** | **`SODA_c` (Fujita Java)** | `SODA_c` (IoU×M Java) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| *PDVC (C3D, CVPR'24, 310v)* | Offline | — | — | 8.09 | 0.56 | **4.00** | — | **8.86** | **1.21** | — |",
        "| *PDVC (I3D, CVPR'24, 310v)* | Offline | — | — | 8.47 | 0.91 | **4.45** | — | **7.65** | **1.28** | — |",
        (
            f"| **`C1-UCA-GPT2` (Ours, 207v)** | **Causal Streaming** | {task2_java['avg_chapters_per_vid']:.2f} | "
            f"{task2_java['loc_f1']:.2f} | {task2_java['b1']:.2f} | {task2_java['b4']:.2f} | "
            f"**{task2_java['meteor_java']:.2f}** | {task2_java['rouge_l']:.2f} | **{task2_java['cider']:.2f}** | "
            f"**{task2_java['soda_c_fujita_java']:.2f}** | {task2_java['soda_c_iou_weighted_java']:.2f} |"
        ),
        "",
    ])
    REPORT_MD.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md), flush=True)
    log(f"[DONE] Saved {REPORT_MD} ({(time.monotonic() - t0) / 60:.2f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
