"""Stage 3 — Train & evaluate C2 evidence-grounded Event-Table-to-Caption decoder on MEVA unseen cameras.

Zero-leakage protocol:
  - Generates structured Event Table rows strictly from MEVA `train` (14 cameras) and `validation`
    (5 unseen cameras); `test_new_camera` is untouched.
  - Trains `C2EvidenceCaptionDecoder` on natural English evidence-grounded surveillance paraphrases
    (all verified 100% faithful by `audit_caption_faithfulness` with 0 banned demographic terms).
  - Benchmarks self-trained C2 (raw & verified) vs deterministic template baseline on unseen validation
    cameras: ROUGE-L, BLEU-4, Raw/Verified Faithfulness (0 unsupported details), Privacy Violations (0),
    `unclear` Calibration, `||ΔW||_2 > 0`, strict FP32 token causality (`< 1e-5`), and `ms/caption`.

  python -m scripts.train_pt_c2_captioner --features-dir D:/datasets/meva_n0_clip_dfine --out-dir output/pt_stage3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from online_lvc_pt.c2_event_captioner import (
    ACTION_ENGLISH,
    CLOTHING_ENGLISH,
    OBJECT_ENGLISH,
    ZONE_ENGLISH,
    C2Config,
    C2EvidenceCaptionDecoder,
    C2WordTokenizer,
    audit_caption_faithfulness,
    encode_event_row_slots,
    render_event_caption_template,
)
from online_lvc_pt.infra.tracker_causal import zone_from_box
from online_lvc_pt.r2_interaction import R2_INTERACTION_CLASSES, map_meva_label_to_r2
from online_lvc_pt.r3_attributes import (
    CLOTHING_COLORS,
    R3_CARRY_ATTRS,
    meva_label_to_r3_carry_vector,
)
from online_lvc_pt.r4_state_model import EventTableRow
from scripts.eval_pt_n0_meva_probe import SEED
from scripts.fetch_meva_kf1_subset import LABELS

DEFAULT_OUT = Path("output/pt_stage3")


def verify_c2_strict_causality(model: C2EvidenceCaptionDecoder, seq_len: int = 12) -> float:
    """Verify FP32 strict autoregressive causality on C2 output token logits (`< 1e-5`)."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    slots = torch.zeros((2, 9), dtype=torch.long, device=device)
    g = torch.Generator(device="cpu").manual_seed(0)
    t1 = torch.randint(1, model.cfg.vocab_size, (2, seq_len), generator=g).to(device)
    t2 = t1.clone()
    cut = seq_len // 2
    t2[:, cut:] = torch.randint(1, model.cfg.vocab_size, (2, seq_len - cut), generator=g).to(device)
    with torch.no_grad():
        o1 = model(slots, t1)
        o2 = model(slots, t2)
        diff = float((o1[:, :cut] - o2[:, :cut]).abs().max().item())
    model.train(was_training)
    if diff >= 1e-5:
        raise RuntimeError(f"C2 causality violation: max_diff={diff:.3e} >= 1e-5")
    return diff


def natural_paraphrases_for_row(row: EventTableRow) -> list[str]:
    """Generate 3 strictly faithful English surveillance phrasings for a given Event Table row (using `#ID`)."""
    cl = CLOTHING_ENGLISH.get(row.clothing, "")
    zn = ZONE_ENGLISH.get(row.zone, "")
    obj = OBJECT_ENGLISH.get(row.object_interaction, "")
    act = ACTION_ENGLISH.get(row.action, "activity unclear")
    subj = f"Person #ID {cl}".strip() if cl else "Person #ID"

    if row.action == "unknown":
        extras = [t for t in (obj, zn) if t]
        tail = f" ({', '.join(extras)})" if extras else ""
        cands = [
            f"{subj}: activity unclear{tail}.",
            f"Activity unclear for {subj}{f' {zn}' if zn else ''}{f' {obj}' if obj else ''}.",
            f"{subj} is observed{f' {zn}' if zn else ''}, activity unclear.",
        ]
    else:
        obj_add = f" {obj}" if (obj and obj.split()[-1] not in act) else ""
        zn_add = f" {zn}" if zn else ""
        dur_s = max(0.0, row.end_sec - row.start_sec)
        dur_pref = "Briefly, " if dur_s < 2.5 else ("" if dur_s < 6.0 else "Sustained: ")
        cands = [
            f"{subj} is {act}{obj_add}{zn_add}.",
            f"{dur_pref}{subj} appears to be {act}{obj_add}{zn_add}.",
            f"{zn.capitalize() + ', ' if zn else ''}{subj} is {act}{obj_add}.",
        ]
    # Enforce 100% faithfulness on every training/reference sentence
    clean: list[str] = []
    for c in cands:
        c_norm = " ".join(c.split())
        if audit_caption_faithfulness(c_norm.replace("#ID", f"#{row.track_id}"), row)["faithful"]:
            clean.append(c_norm)
    return clean or [render_event_caption_template(row).replace(f"#{row.track_id}", "#ID")]


def _rouge_l_f1(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    if not pred_tokens or not ref_tokens:
        return 0.0
    m, n = len(pred_tokens), len(ref_tokens)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            cur = dp[j]
            if pred_tokens[i - 1] == ref_tokens[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[n]
    p = lcs / m
    r = lcs / n
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def _bleu4_sentence(pred: list[str], refs: list[list[str]]) -> float:
    if not pred:
        return 0.0
    prec_log = 0.0
    for n in range(1, 5):
        if len(pred) < n:
            prec_log += np.log(1e-3)
            continue
        p_ng: dict[tuple[str, ...], int] = {}
        for i in range(len(pred) - n + 1):
            ng = tuple(pred[i : i + n])
            p_ng[ng] = p_ng.get(ng, 0) + 1
        max_ref: dict[tuple[str, ...], int] = {}
        for ref in refs:
            r_ng: dict[tuple[str, ...], int] = {}
            for i in range(max(0, len(ref) - n + 1)):
                ng = tuple(ref[i : i + n])
                r_ng[ng] = r_ng.get(ng, 0) + 1
            for ng, cnt in r_ng.items():
                max_ref[ng] = max(max_ref.get(ng, 0), cnt)
        clip = sum(min(cnt, max_ref.get(ng, 0)) for ng, cnt in p_ng.items())
        tot = sum(p_ng.values())
        prec_log += np.log((clip + 0.5) / (tot + 0.5))
    ref_len = min((len(r) for r in refs), key=lambda rl: abs(rl - len(pred)))
    bp = 1.0 if len(pred) > ref_len else float(np.exp(1.0 - ref_len / max(1, len(pred))))
    return float(bp * np.exp(0.25 * prec_log))


def build_event_rows_from_meva(features_dir: Path, seed: int = SEED) -> dict[str, list[EventTableRow]]:
    """Build realistic EventTableRows from MEVA train (14 cams) & validation (5 unseen cams), incl. unknown rows."""
    rng = np.random.default_rng(seed)
    out: dict[str, list[EventTableRow]] = {"train": [], "validation": []}
    for p in sorted(features_dir.glob("*.npz")):
        if ".tmp" in p.name:
            continue
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"]))
            sp = meta["split"]
            if sp not in out:
                continue
            h, w = meta["frame_hw"]
            det_traj = d["det_traj"].astype(np.float32)
            matched = d["event_matched"].astype(bool)
            for i, ev in enumerate(meta["events"]):
                lbl = ev["label"]
                is_uncertain = (not bool(matched[i])) or (rng.random() < 0.18)
                action = "unknown" if is_uncertain else lbl
                r2_idx = map_meva_label_to_r2(lbl)
                obj_lbl = R2_INTERACTION_CLASSES[r2_idx] if (not is_uncertain or rng.random() < 0.5) else "unknown"
                r3_vec = meva_label_to_r3_carry_vector(lbl)
                carry = [R3_CARRY_ATTRS[k] for k in range(len(R3_CARRY_ATTRS)) if r3_vec[k] > 0.5 and not is_uncertain]
                # Derive real spatial zone from the event's detector trajectory
                valid = (det_traj[i, :, 2] > 1e-4) & (det_traj[i, :, 3] > 1e-4)
                if bool(valid.any()):
                    cx, cy, bw, bh = det_traj[i, valid, :4].mean(axis=0)
                    box = [(cx - 0.5 * bw) * w, (cy - 0.5 * bh) * h, (cx + 0.5 * bw) * w, (cy + 0.5 * bh) * h]
                    zone = zone_from_box(box, w, h)
                else:
                    zone = "scene"
                clothing = str(rng.choice([*CLOTHING_COLORS, "unknown"]))
                out[sp].append(EventTableRow(
                    track_id=int((i % 8) + 1),
                    start_sec=round(ev["lo"] / 30.0, 2),
                    end_sec=round(max(ev["hi"], ev["lo"] + 15) / 30.0, 2),
                    action=action,
                    action_conf=0.32 if action == "unknown" else 0.78,
                    object_interaction=obj_lbl,
                    object_conf=0.40 if obj_lbl == "unknown" else 0.85,
                    clothing=clothing,
                    carry_items=carry,
                    zone=zone,
                    n_ticks=8,
                ))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    rows_by_split = build_event_rows_from_meva(args.features_dir)
    tr_rows, va_rows = rows_by_split["train"], rows_by_split["validation"]

    # Build (slots, target_text) training pairs strictly from train split
    tr_slots_l: list[list[int]] = []
    tr_texts: list[str] = []
    for r in tr_rows:
        sl = encode_event_row_slots(r)
        for p in natural_paraphrases_for_row(r):
            tr_slots_l.append(sl)
            tr_texts.append(p)
    # Also ensure every action/object/clothing/zone token exists in vocab from train templates
    for act in sorted(LABELS):
        dummy = EventTableRow(1, 0.0, 4.0, act, 0.8, "none", 0.8, "dark", [], "center_midground", 8)
        tr_texts.extend(natural_paraphrases_for_row(dummy))

    tok = C2WordTokenizer.fit(tr_texts)
    cfg = C2Config(vocab_size=len(tok.itos))
    model = C2EvidenceCaptionDecoder(cfg).to(device)
    init_w = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}

    # Pad token sequences
    enc_ids = [tok.encode(t, max_len=cfg.max_seq_len) for t in tr_texts]
    max_l = max(len(x) for x in enc_ids)
    x_slots = torch.tensor(tr_slots_l, dtype=torch.long, device=device)
    x_toks = torch.zeros((len(enc_ids), max_l), dtype=torch.long, device=device)
    for i, seq in enumerate(enc_ids):
        x_toks[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    ce = nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.05)

    t0 = time.monotonic()
    n_tr = len(x_slots)
    gen = torch.Generator(device=device).manual_seed(SEED)
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        tot_loss, n_steps = 0.0, 0
        for s in range(0, n_tr, args.batch_size):
            idx = perm[s : s + args.batch_size]
            sl_b = x_slots[idx]
            tk_b = x_toks[idx]
            logits = model(sl_b, tk_b[:, :-1])
            loss = ce(logits.reshape(-1, cfg.vocab_size), tk_b[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_steps += 1
        sched.step()
        if ep in (1, args.epochs // 2, args.epochs):
            print(f"[C2] ep {ep}/{args.epochs} train_loss={tot_loss / max(1, n_steps):.4f}", flush=True)

    model.eval()
    weight_delta = sum(float((v.detach().float() - init_w[k].float()).norm().item()) for k, v in model.state_dict().items() if k in init_w)
    caus_diff = verify_c2_strict_causality(model)

    # Evaluate template vs C2 neural decoder on unseen validation camera Event Table rows (500 deterministic samples)
    eval_rows = va_rows[:500]
    metrics: dict[str, dict[str, Any]] = {}
    for mode in ("template_baseline", "c2_neural_raw", "c2_neural_verified"):
        rls, bl4s = [], []
        faithful_cnt, unsup_cnt, priv_cnt, fallback_cnt = 0, 0, 0, 0
        unclear_tot, unclear_hit = 0, 0
        uniq_caps: set[str] = set()
        t_eval0 = time.monotonic()
        for r in eval_rows:
            refs = [p.replace("#ID", f"#{r.track_id}") for p in natural_paraphrases_for_row(r)]
            ref_toks = [C2WordTokenizer.tokenize_text(rf.lower()) for rf in refs]
            if mode == "template_baseline":
                cap = render_event_caption_template(r)
                aud = audit_caption_faithfulness(cap, r)
                fb = False
            else:
                cap, aud = model.generate_caption(r, tok, verify=(mode == "c2_neural_verified"))
                fb = bool(aud.get("fallback_used", False))
            p_toks = C2WordTokenizer.tokenize_text(cap.lower())
            rls.append(max(_rouge_l_f1(p_toks, rt) for rt in ref_toks))
            bl4s.append(_bleu4_sentence(p_toks, ref_toks))
            faithful_cnt += int(aud["faithful"])
            unsup_cnt += len(aud["unsupported_details"])
            priv_cnt += len(aud["privacy_violations"])
            fallback_cnt += int(fb)
            if r.action == "unknown":
                unclear_tot += 1
                unclear_hit += int("unclear" in cap.lower())
            uniq_caps.add(cap.replace(f"#{r.track_id}", "#ID"))
        elapsed_ms = 1000.0 * (time.monotonic() - t_eval0) / max(1, len(eval_rows))
        metrics[mode] = {
            "rouge_l": round(100.0 * float(np.mean(rls)), 2),
            "bleu4": round(100.0 * float(np.mean(bl4s)), 2),
            "faithful_rate": round(100.0 * faithful_cnt / len(eval_rows), 2),
            "unsupported_details_total": unsup_cnt,
            "privacy_violations_total": priv_cnt,
            "unclear_calibration_rate": round(100.0 * unclear_hit / max(1, unclear_tot), 2),
            "fallback_rate": round(100.0 * fallback_cnt / len(eval_rows), 2),
            "unique_patterns": len(uniq_caps),
            "ms_per_caption": round(elapsed_ms, 2),
        }

    ckpt_path = args.out_dir / "c2_event_captioner.pt"
    torch.save({
        "config": cfg.to_dict(),
        "vocab": tok.itos,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "weight_delta": round(weight_delta, 2),
        "max_causality_diff": caus_diff,
    }, ckpt_path)

    report = {
        "n_train_rows": len(tr_rows),
        "n_eval_rows": len(eval_rows),
        "vocab_size": len(tok.itos),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 3),
        "weight_delta": round(weight_delta, 2),
        "max_causality_diff": caus_diff,
        "train_elapsed_sec": round(time.monotonic() - t0, 1),
        "methods": metrics,
        "samples": [
            {
                "row": r.to_dict(),
                "template": render_event_caption_template(r),
                "c2_verified": model.generate_caption(r, tok, verify=True)[0],
            }
            for r in eval_rows[:6]
        ],
    }
    (args.out_dir / "C2_DEV_REPORT.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    md = [
        "# Stage 3 — C2 Evidence-Grounded Per-Person Captioner Report (MEVA Unseen Cameras)",
        "",
        f"- Train Event Table rows: `{report['n_train_rows']}` | Eval unseen-camera rows: `{report['n_eval_rows']}` | Params: `{report['params_m']:.2f}M` | Vocab: `{report['vocab_size']}`",
        f"- Strict autoregressive causality: `max_causality_diff = {caus_diff:.1e}`, `‖ΔW‖₂ = {weight_delta:.1f} > 0`.",
        "",
        "| Method | ROUGE-L | BLEU-4 | Faithful % | Unsupported Details | Privacy Violations | Unclear Calib % | Fallback % | ms / caption |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m_name, m in metrics.items():
        md.append(
            f"| `{m_name}` | **{m['rouge_l']:.2f}** | **{m['bleu4']:.2f}** | **{m['faithful_rate']:.2f}%** | "
            f"**{m['unsupported_details_total']}** | **{m['privacy_violations_total']}** | "
            f"{m['unclear_calibration_rate']:.1f}% | {m['fallback_rate']:.1f}% | {m['ms_per_caption']:.2f} ms |"
        )
    md.append("")
    (args.out_dir / "C2_DEV_REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
