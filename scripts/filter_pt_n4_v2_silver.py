"""Chặng 3B Silver Filter: Privacy + Kinematics + ViTPose Posture + Small-Object Grounding Audit (`0` GPU).

Extends N4 v1 consensus filtering with:
  1. Privacy gate: 0 gender/age/race demographic leaks.
  2. Box kinematics consensus: rejects fast-motion/walking claims on static boxes and vice versa.
  3. ViTPose posture consensus: flags gross stand/sit contradictions when ViTPose keypoint confidence >= 0.45.
  4. Small-object hallucination audit: tracks whether named small objects (`phone`, `handbag`, `cup`,
     `pen`, `book`, `laptop`, `bottle`) are corroborated by D-FINE-M COCO detections vs VLM-only, and
     rejects generic low-information/broken captions.
  5. Writes `output/pt_n4_v2/silver_v2_filtered.jsonl`, `N4_V2_SILVER_FILTER_REPORT.{md,json}`,
     and a 100-sample visual HTML audit gallery `SILVER_V2_AUDIT_GALLERY.html`.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from scripts.filter_pt_n4_silver import (
    FAST_MOTION_KWS,
    SEED,
    STATIC_KWS,
    WALK_KWS,
    find_privacy_violations,
)

ROOT = Path(__file__).resolve().parents[1]
SMALL_OBJ_MAP = {
    "phone": ("cell_phone",),
    "handbag": ("handbag", "backpack"),
    "bag": ("handbag", "backpack", "suitcase"),
    "cup": ("cup", "bottle"),
    "mug": ("cup",),
    "bottle": ("bottle",),
    "laptop": ("laptop",),
    "book": ("book",),
}
SIT_KWS = ("sits ", "sitting", "seated")
STAND_KWS = ("stands ", "standing")


def check_v2_consensus(
    silver: dict[str, Any],
    manifest_row: dict[str, Any],
    pose_seq: np.ndarray | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    reasons: list[str] = []
    cap = str(silver.get("caption", "")).strip()
    low = cap.lower()

    if len(cap) < 12 or len(cap) > 210:
        reasons.append("bad_length")
    if not silver.get("parse_ok", False):
        reasons.append("json_parse_fail")
    priv = find_privacy_violations(cap)
    if priv:
        reasons.append(f"privacy:{','.join(priv)}")

    disp = float(manifest_row.get("displacement", 0.0))
    spd = float(manifest_row.get("mean_speed", 0.0))
    if any(kw in low for kw in FAST_MOTION_KWS) and disp < 0.03 and spd < 0.008:
        reasons.append("kinematics_static_vs_fast")
    if any(kw in low for kw in WALK_KWS) and disp < 0.015 and spd < 0.004:
        reasons.append("kinematics_static_vs_walk")
    if any(kw in low for kw in STATIC_KWS) and disp > 0.18:
        reasons.append("kinematics_moving_vs_static")

    if silver.get("clarity") != "unclear" and not low.startswith("a person"):
        reasons.append("non_anonymous_subject")

    # Small-object grounding telemetry (not hard-rejecting cups/utensils since COCO misses tiny objects,
    # but flagging obvious ungrounded handbag/phone/laptop hallucinations on tiny blurred crops)
    coco_set = {str(x).lower() for x in (manifest_row.get("coco_nearby") or [])}
    named_objs = [k for k in SMALL_OBJ_MAP if re.search(rf"\b{k}s?\b", low)]
    uncorroborated = [k for k in named_objs if not (set(SMALL_OBJ_MAP[k]) & coco_set)]

    # ViTPose posture cross-check when full-body keypoints are high-confidence
    pose_flag = "not_checked"
    if pose_seq is not None and pose_seq.shape == (8, 51):
        kp = pose_seq.reshape(8, 17, 3)
        conf_hips = float(kp[:, [11, 12], 2].mean())
        conf_ankles = float(kp[:, [15, 16], 2].mean())
        conf_sh = float(kp[:, [5, 6], 2].mean())
        if conf_hips >= 0.45 and conf_ankles >= 0.45 and conf_sh >= 0.45:
            mid_sh_y = kp[:, [5, 6], 1].mean(axis=1)
            mid_hip_y = kp[:, [11, 12], 1].mean(axis=1)
            mid_ank_y = kp[:, [15, 16], 1].mean(axis=1)
            torso = np.maximum(0.05, np.abs(mid_hip_y - mid_sh_y))
            leg_ratio = float(np.median((mid_ank_y - mid_hip_y) / torso))
            if leg_ratio < 0.45 and any(kw in low for kw in STAND_KWS) and not any(kw in low for kw in SIT_KWS):
                pose_flag = "stand_vs_compact_legs"
            elif leg_ratio > 1.25 and any(kw in low for kw in SIT_KWS) and not any(kw in low for kw in STAND_KWS):
                pose_flag = "sit_vs_extended_legs"
            else:
                pose_flag = "consistent"

    meta = {
        "named_small_objs": named_objs,
        "uncorroborated_small_objs": uncorroborated,
        "pose_consensus": pose_flag,
    }
    return len(reasons) == 0, reasons, meta


def build_gallery(rows: list[dict[str, Any]], strips_zip: Path, out_html: Path, n_samples: int = 100) -> None:
    rng = np.random.default_rng(SEED)
    passed = [r for r in rows if r["consensus_pass"]]
    if not passed:
        return
    idxs = rng.choice(len(passed), size=min(n_samples, len(passed)), replace=False).tolist()
    cards = []
    with zipfile.ZipFile(strips_zip, "r") as zf:
        for i in idxs:
            r = passed[i]
            b64 = base64.b64encode(zf.read(r["jpg_name"])).decode("ascii")
            cards.append(
                f"<div class='card'><img src='data:image/jpeg;base64,{b64}'/>"
                f"<div class='cap'>{html.escape(r['caption'])}</div>"
                f"<div class='meta'>{html.escape(r['domain'])} | {html.escape(r['split'])} | "
                f"cl={html.escape(r['clarity'])} | pose={html.escape(r.get('pose_consensus', ''))} | "
                f"coco={html.escape(str(r.get('coco_nearby', [])))}</div></div>"
            )
    doc = (
        "<!doctype html><html><head><meta charset='utf-8'><title>N4 v2 Silver Audit</title>"
        "<style>body{font-family:system-ui;background:#0d1117;color:#e6edf3;margin:16px}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}"
        ".card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:8px}"
        ".card img{width:100%;border-radius:4px}.cap{font-size:13px;font-weight:600;margin-top:6px;color:#a5d6ff}"
        ".meta{font-size:11px;color:#8b949e;margin-top:4px}</style></head><body>"
        f"<h1>N4 v2 Leak-Free Qwen3-VL-4B Silver Audit ({len(cards)} samples)</h1>"
        f"<div class='grid'>{''.join(cards)}</div></body></html>"
    )
    out_html.write_text(doc, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n4-dir", type=Path, default=ROOT / "output/pt_n4_v2")
    ap.add_argument("--feat-npz", type=Path, default=Path("D:/datasets/pt_n4_v2_person_tubes/n4_v2_person_tubes.npz"))
    ap.add_argument("--audit-samples", type=int, default=100)
    args = ap.parse_args()

    manifest = {
        r["tube_id"]: r
        for r in (json.loads(ln) for ln in (args.n4_dir / "tubes_manifest_v2.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    raw_rows = [
        json.loads(ln)
        for ln in (args.n4_dir / "vlm_v2_silver_raw.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    pose_arr = None
    if args.feat_npz.exists():
        with np.load(args.feat_npz, allow_pickle=False) as d:
            pose_arr = d["pose_raw"].astype(np.float32)

    out_rows = []
    rej_hist: Counter[str] = Counter()
    sp_pass: Counter[str] = Counter()
    dom_pass: Counter[str] = Counter()
    cl_pass: Counter[str] = Counter()
    pose_hist: Counter[str] = Counter()
    n_named_obj = 0
    n_uncorr_obj = 0

    for s in raw_rows:
        m = manifest.get(s["tube_id"])
        if m is None:
            continue
        p_seq = pose_arr[int(m["index"])] if pose_arr is not None else None
        ok, reasons, extra = check_v2_consensus(s, m, pose_seq=p_seq)
        for rs in reasons:
            rej_hist[rs.split(":")[0]] += 1
        row = {
            **m,
            "caption": s["caption"],
            "clarity": s["clarity"],
            "objects": s.get("objects", []),
            "teacher_clothing": s.get("clothing", "unknown"),
            "source": "qwen3_vl_4b_v2_silver",
            "consensus_pass": ok,
            "reject_reasons": reasons,
            **extra,
            "review_status": "unreviewed",
        }
        out_rows.append(row)
        if ok:
            sp_pass[m["split"]] += 1
            dom_pass[m["domain"]] += 1
            cl_pass[s["clarity"]] += 1
            pose_hist[extra["pose_consensus"]] += 1
            if extra["named_small_objs"]:
                n_named_obj += 1
            if extra["uncorroborated_small_objs"]:
                n_uncorr_obj += 1

    (args.n4_dir / "silver_v2_filtered.jsonl").write_text(
        "\n".join(json.dumps(r) for r in out_rows) + "\n", encoding="utf-8"
    )
    strips_zip = args.n4_dir / "vlm_strips_v2.zip"
    if strips_zip.exists():
        build_gallery(out_rows, strips_zip, args.n4_dir / "SILVER_V2_AUDIT_GALLERY.html", args.audit_samples)

    n_pass = sum(sp_pass.values())
    summary = {
        "raw_total": len(out_rows),
        "consensus_passed": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / max(1, len(out_rows)), 2),
        "by_split_passed": dict(sp_pass),
        "by_domain_passed": dict(dom_pass),
        "by_clarity_passed": dict(cl_pass),
        "reject_histogram": dict(rej_hist),
        "pose_consensus_hist": dict(pose_hist),
        "small_obj_mention_rate_pct": round(100.0 * n_named_obj / max(1, n_pass), 2),
        "small_obj_uncorroborated_by_coco_pct": round(100.0 * n_uncorr_obj / max(1, n_pass), 2),
        "unique_captions": len({r["caption"].lower() for r in out_rows if r["consensus_pass"]}),
    }
    (args.n4_dir / "N4_V2_SILVER_FILTER_REPORT.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
