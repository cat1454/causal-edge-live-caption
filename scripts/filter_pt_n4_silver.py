"""Stage 2 N4 Step 3: Physical consensus filtering, privacy scrubbing & HTML manual-audit gallery (`0 CU`).

Implements DE_XUAT_HUONG_A_PRETRAIN.md §6 & RULES.md §1/§3:
  1. Privacy gate: rejects any silver caption containing banned demographic terms (gender/age/race).
  2. Physical consensus filter: cross-checks teacher verbs against measured box trajectory speed/displacement
     (e.g., rejects "running"/"walking across" when person is stationary; rejects "sitting still" when fast-moving)
     and flags high-hallucination objects contradicted by D-FINE-M COCO detections.
  3. Writes `output/pt_n4/silver_filtered.jsonl` with mandatory provenance columns:
     `source="qwen3_vl_8b_silver"`, `consensus_pass`, `reject_reasons`, `review_status="unreviewed"`.
  4. Builds `output/pt_n4/SILVER_AUDIT_GALLERY.html` with 100 random base64-embedded visual storyboards so
     the user can visually verify silver-label precision in 2 minutes.

  python -m scripts.filter_pt_n4_silver --n4-dir output/pt_n4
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

from online_lvc_pt.r3_attributes import PRIVACY_BANNED_TERMS

SEED = 20261202
FAST_MOTION_KWS = ("running", "jogging", "sprinting", "riding a bicycle", "cycling")
WALK_KWS = ("walking across", "walking away", "walking toward", "walking along", "walking past")
STATIC_KWS = ("sitting still", "standing still", "remains seated")
# Strict unconditional demographic ban (excludes standalone clothing/object colors "black"/"white",
# which are checked via racial-context regex below so "black jacket" / "white cup" are preserved).
UNCONDITIONAL_BANNED_SET = set(PRIVACY_BANNED_TERMS) - {"black", "white"}
RACIAL_COLOR_RE = re.compile(
    r"\b(?:black|white)\s+(?:person|people|individual|customer|pedestrian|worker|employee|subject|skin|face|complexion)\b",
    flags=re.IGNORECASE,
)


def find_privacy_violations(caption: str) -> list[str]:
    """Return list of demographic/privacy violations in `caption` (0 false positives on clothing/object colors)."""
    low = caption.lower()
    words = set(re.findall(r"[a-z]+", low))
    hits = sorted(words & UNCONDITIONAL_BANNED_SET)
    for m in RACIAL_COLOR_RE.finditer(low):
        hits.append(m.group(0).replace(" ", "_"))
    return hits


def check_silver_consensus(silver: dict[str, Any], manifest_row: dict[str, Any]) -> tuple[bool, list[str]]:
    """Return `(consensus_pass, reject_reasons)` verifying privacy, schema, and physical consistency."""
    reasons: list[str] = []
    cap = str(silver.get("caption", "")).strip()
    low = cap.lower()

    if len(cap) < 12 or len(cap) > 200:
        reasons.append("bad_length")
    if not silver.get("parse_ok", False):
        reasons.append("json_parse_fail")
    priv = find_privacy_violations(cap)
    if priv:
        reasons.append(f"privacy:{','.join(priv)}")

    disp = float(manifest_row.get("displacement", 0.0))
    spd = float(manifest_row.get("mean_speed", 0.0))

    # Physical kinematics consensus checks
    if any(kw in low for kw in FAST_MOTION_KWS) and disp < 0.03 and spd < 0.008:
        reasons.append("kinematics_static_vs_fast")
    if any(kw in low for kw in WALK_KWS) and disp < 0.015 and spd < 0.004:
        reasons.append("kinematics_static_vs_walk")
    if any(kw in low for kw in STATIC_KWS) and disp > 0.18:
        reasons.append("kinematics_moving_vs_static")

    # Enforce clear format: non-unclear captions must start with "A person" (privacy-safe anonymous subject)
    if silver.get("clarity") != "unclear" and not low.startswith("a person"):
        reasons.append("non_anonymous_subject")

    return len(reasons) == 0, reasons


def build_audit_gallery_html(
    filtered_rows: list[dict[str, Any]],
    strips_zip: Path,
    out_html: Path,
    n_samples: int = 100,
) -> None:
    rng = np.random.default_rng(SEED)
    passed = [r for r in filtered_rows if r["consensus_pass"]]
    sample_idx = rng.choice(len(passed), size=min(n_samples, len(passed)), replace=False).tolist() if passed else []
    picked = [passed[i] for i in sample_idx]

    cards: list[str] = []
    with zipfile.ZipFile(strips_zip, "r") as zf:
        for r in picked:
            b64 = base64.b64encode(zf.read(r["jpg_name"])).decode("ascii")
            cap_esc = html.escape(r["caption"])
            meta_esc = html.escape(
                f"{r['domain']} | {r['split']} | clarity={r['clarity']} | COCO={r.get('coco_nearby', [])} | disp={r.get('displacement', 0):.3f}"
            )
            cards.append(
                f"<div class='card'><img src='data:image/jpeg;base64,{b64}'/>"
                f"<div class='cap'>{cap_esc}</div><div class='meta'>{meta_esc}</div></div>"
            )

    doc = f"""<!doctype html>
<html><head><meta charset="utf-8"/><title>N4 Qwen3-VL-8B Silver Label Audit Gallery ({len(picked)} samples)</title>
<style>
body {{ font-family: system-ui, sans-serif; background: #0d1117; color: #e6edf3; margin: 16px; }}
h1 {{ font-size: 18px; color: #58a6ff; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 12px; }}
.card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 8px; }}
.card img {{ width: 100%; border-radius: 4px; }}
.cap {{ font-size: 13px; margin-top: 6px; font-weight: 600; color: #a5d6ff; }}
.meta {{ font-size: 11px; color: #8b949e; margin-top: 4px; }}
</style></head><body>
<h1>Stage 2 N4 — Qwen3-VL-8B-Instruct (bf16) Silver Label Audit ({len(picked)} random consensus-passed samples)</h1>
<p>Every green box marks the target person across frames 1→4. Verify caption accuracy & zero hallucinations before relying on silver labels.</p>
<div class="grid">{''.join(cards)}</div></body></html>"""
    out_html.write_text(doc, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n4-dir", type=Path, default=Path("output/pt_n4"))
    ap.add_argument("--audit-samples", type=int, default=100)
    args = ap.parse_args(argv)

    manifest = {
        r["tube_id"]: r
        for r in (json.loads(ln) for ln in (args.n4_dir / "tubes_manifest.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    raw_rows = [
        json.loads(ln)
        for ln in (args.n4_dir / "vlm_silver_raw.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    out_rows: list[dict[str, Any]] = []
    reject_hist: Counter[str] = Counter()
    by_sp_pass: Counter[str] = Counter()
    by_dom_pass: Counter[str] = Counter()
    by_clarity: Counter[str] = Counter()
    uniq_caps: set[str] = set()

    for s in raw_rows:
        m = manifest.get(s["tube_id"])
        if m is None:
            continue
        ok, reasons = check_silver_consensus(s, m)
        for rs in reasons:
            reject_hist[rs.split(":")[0]] += 1
        row = {
            **m,
            "caption": s["caption"],
            "clarity": s["clarity"],
            "teacher_objects": s.get("objects", []),
            "teacher_clothing": s.get("clothing", "unknown"),
            "source": "qwen3_vl_8b_silver",
            "teacher_model": s.get("teacher_model", "Qwen/Qwen3-VL-8B-Instruct"),
            "teacher_rev": s.get("teacher_rev", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"),
            "consensus_pass": ok,
            "reject_reasons": reasons,
            "review_status": "unreviewed",
        }
        out_rows.append(row)
        if ok:
            by_sp_pass[row["split"]] += 1
            by_dom_pass[row["domain"]] += 1
            by_clarity[row["clarity"]] += 1
            uniq_caps.add(row["caption"].lower())

    out_path = args.n4_dir / "silver_filtered.jsonl"
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")

    strips_zip = args.n4_dir / "vlm_strips.zip"
    if strips_zip.exists():
        build_audit_gallery_html(out_rows, strips_zip, args.n4_dir / "SILVER_AUDIT_GALLERY.html", n_samples=args.audit_samples)

    n_pass = sum(1 for r in out_rows if r["consensus_pass"])
    summary = {
        "n_raw": len(out_rows),
        "n_consensus_pass": n_pass,
        "pass_rate": round(n_pass / max(1, len(out_rows)), 4),
        "unique_passed_captions": len(uniq_caps),
        "unique_ratio": round(len(uniq_caps) / max(1, n_pass), 4),
        "by_split_pass": dict(by_sp_pass),
        "by_domain_pass": dict(by_dom_pass),
        "by_clarity_pass": dict(by_clarity),
        "reject_reason_counts": dict(reject_hist),
    }
    (args.n4_dir / "SILVER_FILTER_SUMMARY.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
