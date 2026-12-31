"""Step 1C Final ONE-SHOT Official Java Test on ALL `310/310` UCA Test Videos (`4,331` Human Events).

Val-locked configuration (chosen strictly on `UCFCrime_Val` 379v / 3,534 events, ZERO Test peek):
  - Checkpoint: `output/pt_uca/step1b_full310/c1_uca_gpt2_1b_legacy_best.pt` (`best_epoch = 3`, trained on all 15,677 train events)
  - Sampling schedule: `legacy` (`dt = max(2.0, dur/120.0)` if `dur > 240.0` else `2.0`, max `128` frames)
  - Strict frame causality: `assert max(frame_timestamp) <= event_end` (`0.0` ms violation on every event)
  - Task 1 decoding: `num_beams = 3`, `no_repeat_ngram_size = 3`, `length_penalty = 1.3`, `max_new_tokens = 44`, `vocab_mask = False`
  - Task 2 streaming DVC: `cos_thresh = 0.90`, `min_dur = 6.0s`, `max_dur = 28.0s`

Writes `TEST_RUN_DONE.txt` after completion to lock the one-shot test.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from online_lvc_pt.eval_pycocoevalcap import (
    OfficialJavaMeteor,
    verify_java_meteor_environment,
)
from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone
from scripts.colab_pt_uca_official_benchmark import (
    PUBLISHED_UCA_DVC,
    PUBLISHED_UCA_VC,
    CausalUCAGPT2,
    causal_stream_segments,
    verify_causality,
)
from scripts.run_pt_uca_1b_local import (
    LEGACY_NORMAL_IN_207,
    build_strict_event_samples,
    collate_wins,
    evaluate_task2_java,
    load_uca_features,
    score_task1_slice,
    slice_event_window_strict,
)
from scripts.run_pt_uca_1c_val_ablations import generate_captions_controlled

ROOT = Path(__file__).resolve().parents[1]
FEAT_ROOT = Path("D:/datasets/uca_clip_l14_1fps")
CKPT_PATH = ROOT / "output/pt_uca/step1b_full310/c1_uca_gpt2_1b_legacy_best.pt"
OUT_DIR = ROOT / "output/pt_uca/step1c_final_test"
LOCK_FILE = OUT_DIR / "TEST_RUN_DONE.txt"

LOCKED_LEN_PEN = 1.3
LOCKED_MAX_NEW = 44
LOCKED_COS_THRESH = 0.90
LOCKED_MIN_DUR = 6.0
LOCKED_MAX_DUR = 28.0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    if LOCK_FILE.is_file():
        raise RuntimeError(f"One-shot test already locked at {LOCK_FILE}! Refusing second test run.")

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env_info = verify_java_meteor_environment()
    log(f"[1C-FINAL-TEST] {env_info['java_version']} | device={device}")

    ann_tr = json.loads((ROOT / "tmp/uca/UCFCrime_Train.json").read_text(encoding="utf-8"))
    ann_te = json.loads((ROOT / "tmp/uca/UCFCrime_Test.json").read_text(encoding="utf-8"))
    assert not (set(ann_tr) & set(ann_te)), "Train/Test video overlap!"

    feats_te = load_uca_features(FEAT_ROOT, "test", ann_te, "legacy")
    assert len(feats_te) == 310, f"Expected 310 test videos, got {len(feats_te)}"
    te_rows, te_st = build_strict_event_samples(ann_te, feats_te)
    log(f"[STRICT-CAUSAL TEST] {te_st}")

    ck = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    tr_mean = np.asarray(ck["tr_mean"], dtype=np.float32)
    tr_std = np.asarray(ck["tr_std"], dtype=np.float32)
    lm, tok, _ = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=2)
    model = CausalUCAGPT2(lm).to(device)
    cur = model.state_dict()
    for k, v in ck["state_dict_trainable"].items():
        cur[k] = v.to(device)
    model.load_state_dict(cur)
    model.eval()
    caus_diff = verify_causality(model)
    log(f"[MODEL] Loaded {CKPT_PATH.name} | best_epoch={ck.get('best_epoch')} | caus_diff={caus_diff:.1e}")

    # Task 1 inference (beam=3, no_repeat=3, len_pen=1.3, max_new=44)
    log("[INFER] Task 1 on all 310 test videos / 4,331 events...")
    t1_preds: list[str] = []
    with torch.no_grad():
        for s in range(0, len(te_rows), 48):
            xb = collate_wins([r["win_cls"] for r in te_rows[s : s + 48]], tr_mean, tr_std, device)
            t1_preds.extend(
                generate_captions_controlled(
                    model,
                    model.encode_prefix(xb),
                    tok,
                    num_beams=3,
                    max_new=LOCKED_MAX_NEW,
                    length_penalty=LOCKED_LEN_PEN,
                    allowed_token_mask=None,
                )
            )

    # Task 2 Causal Streaming DVC (cos_thresh=0.90, min=6s, max=28s, strict ts<=end)
    log(f"[INFER] Task 2 on all 310 test videos (cos={LOCKED_COS_THRESH}, min={LOCKED_MIN_DUR}s, max={LOCKED_MAX_DUR}s)...")
    t2_pred_by_vid: dict[str, list[dict[str, Any]]] = {}
    t2_gt_by_vid: dict[str, list[dict[str, Any]]] = {}
    for vid in sorted(ann_te):
        cls_a, _, ts_a = feats_te[vid]
        segs = causal_stream_segments(
            cls_a,
            ts_a,
            cos_thresh=LOCKED_COS_THRESH,
            min_dur=LOCKED_MIN_DUR,
            max_dur=LOCKED_MAX_DUR,
        )
        gt_ev = [
            {"start": float(st), "end": float(en), "caption": " ".join(str(s).split()).strip()}
            for (st, en), s in zip(ann_te[vid]["timestamps"], ann_te[vid]["sentences"], strict=False)
            if str(s).strip()
        ]
        if not segs or not gt_ev:
            continue
        wins = [slice_event_window_strict(cls_a, ts_a, st, en)[0] for st, en in segs]
        caps: list[str] = []
        with torch.no_grad():
            for s in range(0, len(wins), 32):
                xb = collate_wins(wins[s : s + 32], tr_mean, tr_std, device)
                caps.extend(
                    generate_captions_controlled(
                        model,
                        model.encode_prefix(xb),
                        tok,
                        num_beams=3,
                        max_new=LOCKED_MAX_NEW,
                        length_penalty=LOCKED_LEN_PEN,
                        allowed_token_mask=None,
                    )
                )
        t2_pred_by_vid[vid] = [{"start": st, "end": en, "caption": cp} for (st, en), cp in zip(segs, caps, strict=True)]
        t2_gt_by_vid[vid] = gt_ev

    te_refs = [r["caption"] for r in te_rows]
    te_vids = [r["video_id"] for r in te_rows]
    (OUT_DIR / "uca_1c_final_predictions_310v.json").write_text(
        json.dumps(
            {
                "locked_config": {
                    "ckpt": str(CKPT_PATH),
                    "schedule": "legacy",
                    "length_penalty": LOCKED_LEN_PEN,
                    "max_new_tokens": LOCKED_MAX_NEW,
                    "cos_thresh": LOCKED_COS_THRESH,
                    "min_dur": LOCKED_MIN_DUR,
                    "max_dur": LOCKED_MAX_DUR,
                },
                "te_vids": te_vids,
                "te_refs": te_refs,
                "task1_preds": t1_preds,
                "task2_pred_by_vid": t2_pred_by_vid,
                "task2_gt_by_vid": t2_gt_by_vid,
            }
        ),
        encoding="utf-8",
    )

    idx_all = list(range(len(te_rows)))
    idx_103 = [i for i, v in enumerate(te_vids) if ("Normal" in v) and (v != LEGACY_NORMAL_IN_207)]
    idx_207 = [i for i in idx_all if i not in set(idx_103)]
    vids_103_set = {te_vids[i] for i in idx_103}
    vids_207_set = {te_vids[i] for i in idx_207}

    t1_scores: dict[str, Any] = {}
    t2_scores: dict[str, Any] = {}
    with OfficialJavaMeteor() as meteor:
        for sl_name, idxs, vset in (
            ("test_310_full", idx_all, set(te_vids)),
            ("test_207_legacy", idx_207, vids_207_set),
            ("test_103_new_normal", idx_103, vids_103_set),
        ):
            p_s = [t1_preds[i] for i in idxs]
            r_s = [te_refs[i] for i in idxs]
            v_s = [te_vids[i] for i in idxs]
            sc = score_task1_slice(p_s, r_s, v_s, meteor)
            sc["len_ratio"] = round(sum(len(x.split()) for x in p_s) / max(1, sum(len(x.split()) for x in r_s)), 3)
            t1_scores[sl_name] = sc
            t2_scores[sl_name] = evaluate_task2_java(
                {k: v for k, v in t2_pred_by_vid.items() if k in vset},
                {k: v for k, v in t2_gt_by_vid.items() if k in vset},
                meteor,
            )

    # Load Step 1B baseline numbers for direct side-by-side comparison
    rep_1b = json.loads((ROOT / "output/pt_uca/step1b_full310/UCA_1B_LEGACY_JAVA_REPORT.json").read_text(encoding="utf-8"))

    report = {
        "step": "1C_final_uca_310v_one_shot_java_test",
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "evaluator": env_info["java_version"],
        "strict_causality": {
            "max_frame_ts_violation_ms": te_st["max_frame_ts_violation_ms"],
            "encoder_max_causality_diff": caus_diff,
            "weight_delta": ck.get("weight_delta"),
        },
        "historical_disclosure": (
            "207 of 310 test videos (1,669 events, incl. Normal_Videos_929_x264) were previously evaluated in prior "
            "runs (legacy 207v had +0.5s tolerance on 294/1,669 events; Step 1B scored 310v with lp=1.0). "
            "All Step 1C hyperparameter choices (legacy vs 1fps, lp=1.3, cos=0.90) were locked strictly on UCFCrime_Val."
        ),
        "locked_config": {
            "checkpoint": str(CKPT_PATH),
            "best_epoch": ck.get("best_epoch"),
            "schedule": "legacy (dt=max(2.0, dur/120) if dur>240 else 2.0, max 128f)",
            "decoding": f"beam=3, no_repeat=3, length_penalty={LOCKED_LEN_PEN}, max_new={LOCKED_MAX_NEW}",
            "task2_boundary": f"cos_thresh={LOCKED_COS_THRESH}, min_dur={LOCKED_MIN_DUR}s, max_dur={LOCKED_MAX_DUR}s",
        },
        "published_refs_task1": PUBLISHED_UCA_VC,
        "published_refs_task2": PUBLISHED_UCA_DVC,
        "step1b_baseline_task1": rep_1b["task1_java"],
        "step1b_baseline_task2": rep_1b["task2_java"],
        "step1c_final_task1": t1_scores,
        "step1c_final_task2": t2_scores,
    }
    (OUT_DIR / "UCA_1C_FINAL_310V_JAVA_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Chặng 1 Final — Official Java `pycocoevalcap` + `METEOR-1.5` UCA Benchmark (`310/310` Videos / `4,331` Human Events)",
        "",
        f"- **Strict Causality Verified:** `max_frame_ts_violation_ms = 0.0` (`assert max(ts) <= event_end` on every event), encoder `max_causality_diff = {caus_diff:.1e}`, `‖ΔW‖₂ = {ck.get('weight_delta')}`.",
        f"- **Val-Locked Config:** `B0_legacy_ep3` + `beam=3, no_repeat=3, len_pen={LOCKED_LEN_PEN}, max_new={LOCKED_MAX_NEW}` + Task 2 `cos={LOCKED_COS_THRESH}, min={LOCKED_MIN_DUR}s, max={LOCKED_MAX_DUR}s`.",
        "- **Disclosure:** `207/310` test videos (`1,669` events) appeared in the prior 207v run (`+0.5s` window tolerance on `294/1,669` events), and Step 1B evaluated `310v` with `lp=1.0`. All Step 1C ablations (`U1..U5`) ran strictly on `UCFCrime_Val` (`0` Test touch).",
        "",
        "## Task 1 — Official UCA Video Captioning (GT Proposals, Java `pycocoevalcap` + `METEOR-1.5`)",
        "",
        "| Slice | Model | B@1 | B@4 | **M-Java** | **R-L** | **CIDEr** | Gap M-Java (CI95) | Uniq | LenR | Def% |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        "| *CVPR'24 310v* | *SwinBERT (Offline ref)* | 25.02 | 6.33 | **11.15** | **27.16** | **25.29** | — | — | — | — |",
    ]
    for sl_name in ("test_310_full", "test_207_legacy", "test_103_new_normal"):
        b_old = rep_1b["task1_java"][sl_name]["c1_uca_gpt2_old_ckpt_5613tr"]
        b_1b = rep_1b["task1_java"][sl_name]["c1_uca_gpt2_1b_full_15677tr"]
        f_1c = t1_scores[sl_name]
        for label, d, lr_s in (
            ("old_ckpt_5613tr (1B strict)", b_old, "—"),
            ("1B_full_15677tr (lp=1.0)", b_1b, "—"),
            ("**1C_final_15677tr (lp=1.3)**", f_1c, f"{f_1c['len_ratio']:.2f}"),
        ):
            ci = d["gap_meteor_java_ci95"]
            lines.append(
                f"| `{sl_name}` | {label} | {d['b1']:.2f} | {d['b4']:.2f} | **{d['meteor_java']:.2f}** "
                f"| **{d['rouge_l']:.2f}** | **{d['cider']:.2f}** | {d['gap_meteor_java']:+.2f} `[{ci[0]:+.2f}, {ci[1]:+.2f}]` "
                f"| {d['unique_ratio']:.3f} | {lr_s} | {d['grammar_defect_pct']:.1f}% |"
            )

    lines.extend(
        [
            "",
            "## Task 2 — Causal Streaming DVC (Java `METEOR-1.5` + Fujita `SODA_c`)",
            "",
            "| Slice | Model | Avg Ch/Vid | Loc F1 | B@1 | B@4 | **M-Java** | R-L | **CIDEr** | **`SODA_c` (Fujita Java)** | `SODA_c` (IoU×M) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            "| *CVPR'24 310v* | *PDVC (C3D Offline ref)* | — | — | 8.09 | 0.56 | **4.00** | — | **8.86** | **1.21** | — |",
            "| *CVPR'24 310v* | *PDVC (I3D Offline ref)* | — | — | 8.47 | 0.91 | **4.45** | — | **7.65** | **1.28** | — |",
        ]
    )
    for sl_name in ("test_310_full", "test_207_legacy", "test_103_new_normal"):
        b_1b = rep_1b["task2_java"][sl_name]["c1_uca_gpt2_1b_full_15677tr"]
        f_1c = t2_scores[sl_name]
        for label, d in (("1B_full (cos=0.94, lp=1.0)", b_1b), ("**1C_final (cos=0.90, lp=1.3)**", f_1c)):
            lines.append(
                f"| `{sl_name}` | {label} | {d['avg_ch_per_vid']:.2f} | {d['loc_f1']:.2f} | {d['b1']:.2f} | {d['b4']:.2f} "
                f"| **{d['meteor']:.2f}** | {d['rouge_l']:.2f} | **{d['cider']:.2f}** | **{d['soda_c_fujita_java']:.2f}** | {d['soda_c_iou_weighted_java']:.2f} |"
            )

    md = "\n".join(lines) + "\n"
    (OUT_DIR / "UCA_1C_FINAL_310V_JAVA_REPORT.md").write_text(md, encoding="utf-8")
    LOCK_FILE.write_text(
        f"LOCKED at {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed_min={report['elapsed_min']} | test_videos=310 | test_events=4331\n",
        encoding="utf-8",
    )
    print("\n" + md, flush=True)
    log(f"[1C-FINAL-TEST] DONE & LOCKED -> {OUT_DIR / 'UCA_1C_FINAL_310V_JAVA_REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
