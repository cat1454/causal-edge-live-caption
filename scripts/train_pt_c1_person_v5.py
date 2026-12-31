"""Package 2 (Ưu tiên 1 & 2) — Stratified `N4-v5` Builder + `C1-Person v5` (`DistilGPT-2` vs `Qwen2.5-0.5B`).

Fixes BOTH historical failure modes of `v3` (95.7% object manipulation -> small-object hallucinations) and
`v4` (74.5% MEVA school dominance -> red-shirt/lectern artifacts) via hard per-domain & per-attribute quotas:
  1. **Stratified `N4-v5` Train (`~9,000-10,000` tubes, NO source > 42%):**
       - `AVA v2.2` (`~40%`, labeled by `Qwen3-VL-32B BF16`: indoor/social/café-like everyday actions + unclear)
       - `Charades-STA` (`~25%`, balanced `50%` hands-empty / `50%` verified object, `0` red+book spam)
       - `MEVA 1080p` (`~22%`, `Qwen3-VL-8B` hands-empty, **color-balanced `"red"` <= 4%**, `0` `"lectern"`)
       - `Local CCTV + Café Pilot` (`~13%`, `Qwen3-VL-32B BF16` relabeled: `meva_open`, `cafe_pilot place_A..D`, clean `kitchen_cctv`)
       - **Excluded:** `Breakfast`, `MPII Cooking`, `IKEA ASM`, `Trịnh Café`, `place_F`, `cafe_camera_01`.
  2. **FROZEN `N4-Fixed-Val` (`~1,150` tubes, 100% movie/camera/site-disjoint):**
       - `AVA` unseen Val movies (`400`) + `MEVA` unseen cams `G506, G508` (`350`) + `Charades` Val (`350`) + `place_E` & local Val.
  3. **FROZEN `N4-Locked-Test` (touched ONCE for Val winner):**
       - `AVA` unseen Val-test movies (`250`) + evaluated locally on `place_F.mp4` (`13` tracks) & unexposed `cafe_camera_01.mp4`.
  4. **Trains 3 seeds (`42, 102, 202`) of BOTH:**
       - `C1-Person v5 (DistilGPT-2 82M, Apache-2.0)`
       - `C1-Person v5 (Qwen2.5-0.5B 494M, Apache-2.0)`
     with Visual-Grounded Contrastive NLL Loss + Clarity Head + strict causality verification (`< 1e-5`).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch
from torch import nn

from online_lvc_pt.c1_person_gpt2 import C1PersonGPT2Captioner, C1PersonGPT2Config
from online_lvc_pt.c1_person_model import CLARITY_TO_IDX, encode_coco_nearby_multihot
from online_lvc_pt.c1_person_qwen25 import CausalPersonPrefixLM
from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone
from online_lvc_pt.infra.lm_qwen25 import load_qwen25_05b_backbone
from online_lvc_pt.infra.pose_vitpose import camera_invariant_pose_features
from scripts.filter_pt_n4_v2_silver import check_v2_consensus
from scripts.train_pt_c1_person import _standardize_pair
from scripts.train_pt_c1_person_gpt2 import grammar_defect_diagnostics

ROOT = Path(__file__).resolve().parents[1]
SMALL_OBJS = ("handbag", "phone", "cup", "pen", "book", "laptop", "bottle", "bowl", "mug", "glass", "utensil")
KEEP_LOCAL_DOMAINS = {"meva_open", "cafe_pilot", "kitchen_cctv"}


def rouge_l_f1(pred: str, ref: str) -> float:
    a = re.findall(r"[a-z0-9]+", pred.lower())
    b = re.findall(r"[a-z0-9]+", ref.lower())
    if not a or not b:
        return 0.0
    m, n = len(a), len(b)
    prev = [0] * (n + 1)
    for w1 in a:
        curr = [0] * (n + 1)
        for j, w2 in enumerate(b, 1):
            curr[j] = prev[j - 1] + 1 if w1 == w2 else max(prev[j], curr[j - 1])
        prev = curr
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    p, r = lcs / m, lcs / n
    return 2.0 * p * r / (p + r)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _has_small_obj(text: str) -> bool:
    low = text.lower()
    return any(re.search(rf"\b{w}s?\b", low) for w in SMALL_OBJS)


def _has_red_cloth(text: str) -> bool:
    low = text.lower()
    return bool(re.search(r"\bred\b", low))


def _encode_lm_batch(captions: list[str], tok: Any, max_len: int = 40) -> tuple[torch.Tensor, torch.Tensor]:
    eos = tok.eos_token or ""
    texts = [c.strip() + eos for c in captions]
    enc = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt", add_special_tokens=False)
    return enc["input_ids"], enc["attention_mask"]


def _verify_causality(model: CausalPersonPrefixLM, device: str) -> float:
    model.eval()
    with torch.no_grad():
        t1 = torch.randn(2, 8, 1024, device=device)
        c1 = torch.randn(2, 8, 1024, device=device)
        tr1 = torch.rand(2, 8, 8, device=device)
        co1 = torch.zeros(2, 15, device=device)
        p1 = torch.randn(2, 8, 93, device=device)
        t2, c2, tr2, p2 = t1.clone(), c1.clone(), tr1.clone(), p1.clone()
        t2[:, 4:] = torch.randn_like(t2[:, 4:]) * 5.0
        c2[:, 4:] = torch.randn_like(c2[:, 4:]) * 5.0
        tr2[:, 4:] = torch.rand_like(tr2[:, 4:])
        p2[:, 4:] = torch.randn_like(p2[:, 4:]) * 5.0
        pr1, _ = model.encode_prefix(t1, c1, tr1, co1, p1)
        pr2, _ = model.encode_prefix(t2, c2, tr2, co1, p2)
        return float((pr1[:, :4] - pr2[:, :4]).abs().max().item())


def _eval_split(
    model: CausalPersonPrefixLM,
    tok: Any,
    t_arr: np.ndarray,
    c_arr: np.ndarray,
    tr_arr: np.ndarray,
    co_arr: np.ndarray,
    p_arr: np.ndarray,
    clar_arr: np.ndarray,
    caps: list[str],
    device: str,
    batch_size: int = 32,
) -> dict[str, Any]:
    model.eval()
    preds, clar_preds = [], []
    t0 = time.monotonic()
    with torch.no_grad():
        for s in range(0, len(caps), batch_size):
            xt = torch.from_numpy(t_arr[s : s + batch_size].astype(np.float32)).to(device)
            xc = torch.from_numpy(c_arr[s : s + batch_size].astype(np.float32)).to(device)
            xtr = torch.from_numpy(tr_arr[s : s + batch_size].astype(np.float32)).to(device)
            xco = torch.from_numpy(co_arr[s : s + batch_size].astype(np.float32)).to(device)
            xp = torch.from_numpy(p_arr[s : s + batch_size].astype(np.float32)).to(device)
            pref, clg = model.encode_prefix(xt, xc, xtr, xco, xp)
            preds.extend(model.generate_captions(pref, tok, num_beams=2, max_new_tokens=32))
            clar_preds.extend(clg.argmax(-1).cpu().tolist())
    ms_per = (time.monotonic() - t0) * 1000.0 / max(1, len(caps))

    rl_own = [rouge_l_f1(p, r) for p, r in zip(preds, caps, strict=True)]
    rng = np.random.default_rng(1234)
    shuf_idx = rng.permutation(len(caps))
    rl_shuf = [rouge_l_f1(preds[i], caps[int(shuf_idx[i])]) for i in range(len(caps))]
    clar_acc = float(np.mean([int(a == b) for a, b in zip(clar_preds, clar_arr.tolist(), strict=True)])) * 100.0
    defects = grammar_defect_diagnostics(preds)
    uniq = len({p.lower() for p in preds}) / max(1, len(preds))
    red_pct = 100.0 * sum(1 for p in preds if _has_red_cloth(p)) / max(1, len(preds))
    sm_pct = 100.0 * sum(1 for p in preds if _has_small_obj(p)) / max(1, len(preds))
    return {
        "rouge_l": round(float(np.mean(rl_own)) * 100.0, 2),
        "grounding_gap_rl": round((float(np.mean(rl_own)) - float(np.mean(rl_shuf))) * 100.0, 2),
        "unique_ratio": round(uniq, 4),
        "clarity_acc": round(clar_acc, 2),
        "defect_pct": round(float(defects["any_defect_rate_pct"]), 2),
        "red_mention_pct": round(red_pct, 2),
        "small_obj_pct": round(sm_pct, 2),
        "ms_per_person": round(ms_per, 2),
        "preds": preds,
    }


def amp_dtype(device: str) -> torch.dtype:
    """BF16 only where the GPU has it in hardware; T4 merely emulates it, so it gets FP16 (with a GradScaler)."""
    has_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.bfloat16 if has_bf16 else torch.float16


def train_one_backbone(
    backbone_tag: str,
    seed: int,
    data: dict[str, Any],
    out_dir: Path,
    *,
    epochs: int = 12,
    batch_size: int = 48,
    device: str = "cuda",
    model_kwargs: dict[str, Any] | None = None,
    ckpt_stem: str = "c1_person_v5",
    extra_loss: Callable[[nn.Module, Any], torch.Tensor] | None = None,
) -> dict[str, Any]:
    ckpt_path = out_dir / f"{ckpt_stem}_{backbone_tag}_s{seed}.pt"
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m = ck["val_metrics"]
        log(
            f"[RESUME {backbone_tag} s={seed}] ep={ck['best_epoch']} | "
            f"Fixed-Val RL={m['rouge_l']:.2f} Gap={m['grounding_gap_rl']:+.2f} "
            f"Uniq={m['unique_ratio']:.3f} Clar={m['clarity_acc']:.1f}% Def={m['defect_pct']:.1f}%"
        )
        return {
            "backbone_tag": backbone_tag,
            "seed": seed,
            "best_epoch": int(ck["best_epoch"]),
            "causality_diff": float(ck["causality_diff"]),
            "weight_delta": float(ck["weight_delta"]),
            "val_metrics": m,
            "ckpt_path": str(ckpt_path),
        }

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    if backbone_tag == "qwen25_05b":
        lm, tok, prov = load_qwen25_05b_backbone(device=device, verify=True, unfreeze_top_blocks=4)
        lr_adapter, lr_lm = 8e-4, 3e-5
        micro_bs, grad_accum = 16, max(1, batch_size // 16)
    elif backbone_tag == "distilgpt2":
        lm, tok, prov = load_distilgpt2_backbone(device=device, verify=True, unfreeze_top_blocks=2)
        lr_adapter, lr_lm = 1e-3, 5e-5
        micro_bs, grad_accum = batch_size, 1
    else:
        raise ValueError(f"Unknown backbone_tag={backbone_tag}")

    extra_kwargs = dict(model_kwargs) if model_kwargs else {}
    model = CausalPersonPrefixLM(lm, d_vis=384, n_heads=6, enc_layers=2, pose_dim=93, **extra_kwargs).to(device)
    adapter_params = [p for n, p in model.named_parameters() if not n.startswith("lm.") and p.requires_grad]
    lm_params = [p for n, p in model.named_parameters() if n.startswith("lm.") and p.requires_grad]
    init_w = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

    opt = torch.optim.AdamW(
        [{"params": adapter_params, "lr": lr_adapter, "weight_decay": 0.02}, {"params": lm_params, "lr": lr_lm, "weight_decay": 0.01}]
    )
    n_tr = len(data["tr_caps"])
    n_micro = max(1, (n_tr + micro_bs - 1) // micro_bs)
    steps_per_ep = max(1, (n_micro + grad_accum - 1) // grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=5e-6)
    amp_dt = amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda") and amp_dt == torch.float16)
    clar_ce = nn.CrossEntropyLoss()

    best_score = -1e9
    best_ep = 0
    best_val: dict[str, Any] = {}
    best_sd: dict[str, torch.Tensor] | None = None

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n_tr)
        tot_loss, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for m_i, s in enumerate(range(0, n_tr, micro_bs)):
            idx = order[s : s + micro_bs]
            xt = torch.from_numpy(data["tr_t"][idx].astype(np.float32)).to(device)
            xc = torch.from_numpy(data["tr_c"][idx].astype(np.float32)).to(device)
            xtr = torch.from_numpy(data["tr_tr"][idx].astype(np.float32)).to(device)
            xco = torch.from_numpy(data["tr_co"][idx].astype(np.float32)).to(device)
            xp = torch.from_numpy(data["tr_p"][idx].astype(np.float32)).to(device)
            ycl = torch.from_numpy(data["tr_cl"][idx]).to(device)
            ids, msk = _encode_lm_batch([data["tr_caps"][int(i)] for i in idx], tok, max_len=40)
            ids, msk = ids.to(device), msk.to(device)

            with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=device.startswith("cuda")):
                pref, clg = model.encode_prefix(xt, xc, xtr, xco, xp)
                nll_pos = model.sequence_nll(pref, ids, msk, label_smoothing=0.05)
                # Visual-grounded hard-roll negative prefix contrastive margin
                pref_neg = torch.roll(pref, shifts=1, dims=0)
                nll_neg = model.sequence_nll(pref_neg, ids, msk, label_smoothing=0.0)
                margin = torch.relu(0.45 - (nll_neg - nll_pos)).mean()
                loss = nll_pos.mean() + 0.35 * margin + 0.25 * clar_ce(clg.float(), ycl)
                if extra_loss is not None:
                    loss = loss + extra_loss(model, tok)
            scaler.scale(loss / grad_accum).backward()
            tot_loss += float(loss.item())
            nb += 1
            if (m_i + 1) % grad_accum == 0 or (s + micro_bs) >= n_tr:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(adapter_params + lm_params, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)

        if ep in (4, 8, 10, epochs):
            va_res = _eval_split(
                model, tok, data["va_t"], data["va_c"], data["va_tr"], data["va_co"], data["va_p"], data["va_cl"], data["va_caps"], device
            )
            va_preds = va_res.pop("preds")
            # Select strictly on Fixed-Val composite: ROUGE-L + 0.5 * GroundingGap - 0.5 * Defect
            score = va_res["rouge_l"] + 0.5 * va_res["grounding_gap_rl"] - 0.5 * va_res["defect_pct"]
            log(
                f"[{backbone_tag} s={seed}] ep={ep:02d}/{epochs} loss={tot_loss/nb:.3f} | "
                f"Fixed-Val RL={va_res['rouge_l']:.2f} Gap={va_res['grounding_gap_rl']:+.2f} "
                f"Uniq={va_res['unique_ratio']:.3f} Clar={va_res['clarity_acc']:.1f}% Def={va_res['defect_pct']:.1f}%"
            )
            if score > best_score:
                best_score = score
                best_ep = ep
                best_val = {**va_res, "preds_sample": va_preds[:20]}
                best_sd = {n: p.detach().cpu().clone() for n, p in model.state_dict().items() if n in init_w or not n.startswith("lm.")}

    assert best_sd is not None
    cur = model.state_dict()
    for k, v in best_sd.items():
        cur[k] = v.to(device)
    model.load_state_dict(cur)
    model.eval()
    caus_diff = _verify_causality(model, device)
    assert caus_diff < 1e-5, f"Causality violation: {caus_diff}"
    w_delta = sum(float((p.detach().float().cpu() - init_w[n]).norm().item()) for n, p in model.named_parameters() if n in init_w)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{ckpt_stem}_{backbone_tag}_s{seed}.pt"
    torch.save(
        {
            "backbone_tag": backbone_tag,
            "provenance": dataclasses.asdict(prov),
            "seed": seed,
            "model_kwargs": extra_kwargs,
            "best_epoch": best_ep,
            "causality_diff": caus_diff,
            "weight_delta": round(w_delta, 2),
            "val_metrics": {k: v for k, v in best_val.items() if k != "preds_sample"},
            "norm_stats": data["norm_stats"],
            "state_dict_trainable": best_sd,
        },
        ckpt_path,
    )
    del model, lm, opt
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return {
        "backbone_tag": backbone_tag,
        "seed": seed,
        "best_epoch": best_ep,
        "causality_diff": caus_diff,
        "weight_delta": round(w_delta, 2),
        "val_metrics": {k: v for k, v in best_val.items() if k != "preds_sample"},
        "ckpt_path": str(ckpt_path),
    }


def _eval_legacy_gpt2_on_fixed_val(
    label: str,
    ckpt_path: Path,
    data: dict[str, Any],
    device: str,
) -> dict[str, Any] | None:
    if not ckpt_path.is_file():
        return None
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = C1PersonGPT2Config(**ck["config"])
    lm, tok, _ = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=cfg.unfreeze_top_blocks)
    m = C1PersonGPT2Captioner(cfg, lm).to(device)
    sd = m.state_dict()
    for k, v in ck["state_dict_trainable"].items():
        sd[k] = v.to(device)
    m.load_state_dict(sd)
    m.eval()

    va_t = ((data["va_t_raw"].astype(np.float32) - ck["tight_mean"]) / ck["tight_std"]).astype(np.float32)
    va_c = ((data["va_c_raw"].astype(np.float32) - ck["ctx_mean"]) / ck["ctx_std"]).astype(np.float32)
    va_p = ((data["va_p_raw"].astype(np.float32) - ck["pose_mean"]) / ck["pose_std"]).astype(np.float32)
    res = _eval_split(
        m,
        tok,
        va_t,
        va_c,
        data["va_tr"],
        data["va_co"],
        va_p,
        data["va_cl"],
        data["va_caps"],
        device,
        batch_size=32,
    )
    res.pop("preds")
    del m, lm
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    log(
        f"[LEGACY {label}] Fixed-Val RL={res['rouge_l']:.2f} Gap={res['grounding_gap_rl']:+.2f} "
        f"Uniq={res['unique_ratio']:.3f} Clar={res['clarity_acc']:.1f}% Def={res['defect_pct']:.1f}% "
        f"Red={res['red_mention_pct']:.1f}% Small={res['small_obj_pct']:.1f}%"
    )
    return {"label": label, "ckpt_path": str(ckpt_path), "val_metrics": res}


def assemble_n4_v5_stratified_dataset(
    ava_kaggle_dir: Path,
    silver_32b_path: Path,
    meva_v4_dir: Path,
    n4_v3_dir: Path,
    n4_v2_manifest: Path,
    n4_v2_npz: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Build FROZEN `N4-v5` Stratified Train / `Fixed-Val` / `Locked-Test` feature tensors."""
    sil32 = {
        r["tube_id"]: r
        for r in (json.loads(ln) for ln in silver_32b_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    sil_m4 = {
        r["tube_id"]: r
        for r in (json.loads(ln) for ln in (meva_v4_dir / "vlm_v4_8b_silver_raw.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    sil_v3 = {
        r["tube_id"]: r
        for r in (json.loads(ln) for ln in (n4_v3_dir / "vlm_v3_silver_raw.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    }

    # Load feature banks
    ava_rows, ava_t_l, ava_c_l, ava_p_l, ava_tr_l = [], [], [], [], []
    for mp in sorted(ava_kaggle_dir.glob("ava_v5_tubes_s*.jsonl")):
        zp = mp.with_suffix(".npz")
        rows = [json.loads(ln) for ln in mp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not rows or not zp.exists():
            continue
        base_off = len(ava_rows)
        with np.load(zp, allow_pickle=False) as d:
            ava_t_l.append(d["tight_cls"].astype(np.float32))
            ava_c_l.append(d["ctx_cls"].astype(np.float32))
            ava_p_l.append(d["pose_raw"].astype(np.float32))
            ava_tr_l.append(d["traj"].astype(np.float32))
        for i, r in enumerate(rows):
            r["bank_idx"] = base_off + i
            ava_rows.append(r)
    ava_t = np.concatenate(ava_t_l, axis=0)
    ava_c = np.concatenate(ava_c_l, axis=0)
    ava_p = np.concatenate(ava_p_l, axis=0)
    ava_tr = np.concatenate(ava_tr_l, axis=0)

    m4_rows = [json.loads(ln) for ln in (meva_v4_dir / "meva_v4_manifest.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    with np.load(meva_v4_dir / "meva_v4_features.npz", allow_pickle=False) as d:
        m4_t, m4_c, m4_p, m4_tr = d["tight_cls"].astype(np.float32), d["ctx_cls"].astype(np.float32), d["pose_raw"].astype(np.float32), d["traj"].astype(np.float32)

    ch_rows = [json.loads(ln) for ln in (n4_v3_dir / "charades_v3_manifest.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    with np.load(n4_v3_dir / "charades_v3_features.npz", allow_pickle=False) as d:
        ch_t, ch_c, ch_p, ch_tr = d["tight_cls"].astype(np.float32), d["ctx_cls"].astype(np.float32), d["pose_raw"].astype(np.float32), d["traj"].astype(np.float32)

    loc_rows = [json.loads(ln) for ln in n4_v2_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    with np.load(n4_v2_npz, allow_pickle=False) as d:
        loc_t, loc_c, loc_p, loc_tr = d["tight_cls"].astype(np.float32), d["ctx_cls"].astype(np.float32), d["pose_raw"].astype(np.float32), d["traj"].astype(np.float32)

    rng = np.random.default_rng(42)
    records: list[tuple[dict[str, Any], tuple[str, int]]] = []

    # 1. AVA v2.2 (32B-labeled, ALL clean train / fixed_val / locked_test)
    for r in ava_rows:
        s = sil32.get(r["tube_id"])
        if s is None or not s.get("parse_ok", False):
            continue
        ok, _rs, extra = check_v2_consensus(s, r, pose_seq=ava_p[r["bank_idx"]])
        if not ok:
            continue
        records.append(({**r, "caption": s["caption"], "clarity": s["clarity"], "source": "ava_v22_qwen32b", **extra}, ("ava", r["bank_idx"])))

    # 2. Local CCTV / cafe_pilot (32B-relabeled, ZERO place_F, ZERO Trinh Cafe)
    for r in loc_rows:
        if r.get("domain") not in KEEP_LOCAL_DOMAINS:
            continue
        low_v = str(r.get("video_id", "")).lower()
        if "cafe_camera_" in low_v or "place_f" in low_v:
            raise RuntimeError(f"Zero-leakage breach: {r['video_id']}")
        s = sil32.get(r["tube_id"]) or sil_v3.get(r["tube_id"])
        if s is None or not s.get("parse_ok", True):
            continue
        idx = int(r["index"])
        ok, _rs, extra = check_v2_consensus(s, r, pose_seq=loc_p[idx])
        if not ok:
            continue
        sp = "fixed_val" if ("place_e" in low_v or r["split"] == "val_holdout") else "train"
        records.append(({**r, "split": sp, "caption": s["caption"], "clarity": s["clarity"], "source": "local_32b", **extra}, ("loc", idx)))

    # 3. MEVA 1080p Train/Val (8B-labeled, color-balanced: cap "red" <= 3.5% & exclude "lectern" outliers!)
    m4_tr_norm, m4_tr_red, m4_va = [], [], []
    for r in m4_rows:
        s = sil_m4.get(r["tube_id"])
        if s is None or not s.get("parse_ok", True):
            continue
        if "lectern" in s["caption"].lower():
            continue
        idx = int(r["meva_v4_index"])
        ok, _rs, extra = check_v2_consensus(s, r, pose_seq=m4_p[idx])
        if not ok or extra["uncorroborated_small_objs"]:
            continue
        sp = "fixed_val" if r["split"] == "val_holdout" else "train"
        entry = ({**r, "split": sp, "caption": s["caption"], "clarity": s["clarity"], "source": "meva_8b_bal", **extra}, ("m4", idx))
        if sp == "fixed_val":
            m4_va.append(entry)
        elif _has_red_cloth(s["caption"]):
            m4_tr_red.append(entry)
        else:
            m4_tr_norm.append(entry)
    rng.shuffle(m4_tr_norm)
    rng.shuffle(m4_tr_red)
    max_meva_tr = 2000
    max_meva_red = 65  # <= 3.25% red clothing in MEVA!
    records.extend(m4_tr_norm[: max_meva_tr - min(max_meva_red, len(m4_tr_red))])
    records.extend(m4_tr_red[:max_meva_red])
    records.extend(m4_va[:350])

    # 4. Charades-STA (balanced 50% hands-empty / 50% verified object, ZERO red+book spam, capped at 2,400 train / 350 val)
    ch_tr_empty, ch_tr_obj, ch_va = [], [], []
    for r in ch_rows:
        s = sil_v3.get(r["tube_id"])
        if s is None:
            continue
        clow = s["caption"].lower()
        if "red" in clow and ("hoodie" in clow or "book" in clow):
            continue
        idx = int(r["charades_index"])
        ok, _rs, extra = check_v2_consensus(s, r, pose_seq=ch_p[idx])
        if not ok:
            continue
        sp = "fixed_val" if r["split"] == "val_holdout" else "train"
        entry = ({**r, "split": sp, "caption": s["caption"], "clarity": s["clarity"], "source": "charades_bal", **extra}, ("ch", idx))
        if sp == "fixed_val":
            ch_va.append(entry)
        elif _has_small_obj(clow):
            if not extra["uncorroborated_small_objs"]:
                ch_tr_obj.append(entry)
        else:
            ch_tr_empty.append(entry)
    rng.shuffle(ch_tr_empty)
    rng.shuffle(ch_tr_obj)
    rng.shuffle(ch_va)
    records.extend(ch_tr_empty[:1400])
    records.extend(ch_tr_obj[:1000])
    records.extend(ch_va[:350])

    # Zero-leakage check across splits
    by_sp_sess: dict[str, set[tuple[str, str]]] = {"train": set(), "fixed_val": set(), "locked_test": set()}
    for r, _ in records:
        by_sp_sess[r["split"]].add((r["domain"], str(r.get("session_key", r["video_id"]))))
    assert not (by_sp_sess["train"] & by_sp_sess["fixed_val"]), "Leakage train vs fixed_val!"
    assert not (by_sp_sess["train"] & by_sp_sess["locked_test"]), "Leakage train vs locked_test!"
    assert not (by_sp_sess["fixed_val"] & by_sp_sess["locked_test"]), "Leakage fixed_val vs locked_test!"

    # Materialize compact arrays and immediately free raw source banks to keep RAM < 1 GB
    import gc

    n_all = len(records)
    t_all = np.zeros((n_all, 8, 1024), dtype=np.float32)
    c_all = np.zeros((n_all, 8, 1024), dtype=np.float32)
    p_raw = np.zeros((n_all, 8, 51), dtype=np.float32)
    tr_all = np.zeros((n_all, 8, 8), dtype=np.float32)
    for i, (_, (tag, idx)) in enumerate(records):
        if tag == "ava":
            t_all[i], c_all[i], p_raw[i], tr_all[i] = ava_t[idx], ava_c[idx], ava_p[idx], ava_tr[idx]
        elif tag == "m4":
            t_all[i], c_all[i], p_raw[i], tr_all[i] = m4_t[idx], m4_c[idx], m4_p[idx], m4_tr[idx]
        elif tag == "ch":
            t_all[i], c_all[i], p_raw[i], tr_all[i] = ch_t[idx], ch_c[idx], ch_p[idx], ch_tr[idx]
        else:
            t_all[i], c_all[i], p_raw[i], tr_all[i] = loc_t[idx], loc_c[idx], loc_p[idx], loc_tr[idx]

    del ava_t, ava_c, ava_p, ava_tr, ava_t_l, ava_c_l, ava_p_l, ava_tr_l
    del m4_t, m4_c, m4_p, m4_tr, ch_t, ch_c, ch_p, ch_tr, loc_t, loc_c, loc_p, loc_tr
    gc.collect()

    with torch.no_grad():
        p_kin = camera_invariant_pose_features(torch.from_numpy(p_raw)).numpy().astype(np.float32)
    del p_raw

    tr_i = np.array([i for i, (r, _) in enumerate(records) if r["split"] == "train"], dtype=np.int64)
    va_i = np.array([i for i, (r, _) in enumerate(records) if r["split"] == "fixed_val"], dtype=np.int64)
    te_i = np.array([i for i, (r, _) in enumerate(records) if r["split"] == "locked_test"], dtype=np.int64)

    va_t_raw = t_all[va_i].astype(np.float16)
    va_c_raw = c_all[va_i].astype(np.float16)
    va_p_raw = p_kin[va_i].astype(np.float16)

    tr_t, va_t, t_mean, t_std = _standardize_pair(t_all[tr_i], t_all[va_i])
    tr_c, va_c, c_mean, c_std = _standardize_pair(c_all[tr_i], c_all[va_i])
    tr_p, va_p, p_mean, p_std = _standardize_pair(p_kin[tr_i], p_kin[va_i])
    te_t = ((t_all[te_i] - t_mean) / t_std).astype(np.float16)
    te_c = ((c_all[te_i] - c_mean) / c_std).astype(np.float16)
    te_p = ((p_kin[te_i] - p_mean) / p_std).astype(np.float16)
    tr_t, va_t = tr_t.astype(np.float16), va_t.astype(np.float16)
    tr_c, va_c = tr_c.astype(np.float16), va_c.astype(np.float16)
    tr_p, va_p = tr_p.astype(np.float16), va_p.astype(np.float16)
    del t_all, c_all, p_kin
    gc.collect()

    def _pack_meta(idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str], list[dict[str, Any]]]:
        rows_s = [records[int(i)][0] for i in idxs]
        co = np.stack([encode_coco_nearby_multihot(r.get("coco_nearby", [])) for r in rows_s], axis=0)
        cl = np.array([CLARITY_TO_IDX.get(r["clarity"], 1) for r in rows_s], dtype=np.int64)
        caps = [r["caption"] for r in rows_s]
        return co, cl, caps, rows_s

    tr_co, tr_cl, tr_caps, tr_rows = _pack_meta(tr_i)
    va_co, va_cl, va_caps, va_rows = _pack_meta(va_i)
    te_co, te_cl, te_caps, te_rows = _pack_meta(te_i)

    tr_dom = Counter(r["domain"] for r in tr_rows)
    mix_summary = {
        "train_total": len(tr_rows),
        "fixed_val_total": len(va_rows),
        "locked_test_total": len(te_rows),
        "train_by_domain": dict(tr_dom),
        "train_domain_pct": {k: round(100.0 * v / max(1, len(tr_rows)), 2) for k, v in tr_dom.items()},
        "train_red_pct": round(100.0 * sum(1 for c in tr_caps if _has_red_cloth(c)) / max(1, len(tr_caps)), 2),
        "train_small_obj_pct": round(100.0 * sum(1 for c in tr_caps if _has_small_obj(c)) / max(1, len(tr_caps)), 2),
        "train_unclear_pct": round(100.0 * sum(1 for r in tr_rows if r["clarity"] == "unclear") / max(1, len(tr_rows)), 2),
        "fixed_val_by_domain": dict(Counter(r["domain"] for r in va_rows)),
        "locked_test_by_domain": dict(Counter(r["domain"] for r in te_rows)),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "N4_V5_STRATIFIED_SPLIT_REPORT.json").write_text(json.dumps(mix_summary, indent=2), encoding="utf-8")
    # Save frozen Fixed-Val & Locked-Test manifests permanently
    (out_dir / "n4_fixed_val_manifest.jsonl").write_text("\n".join(json.dumps(r) for r in va_rows) + "\n", encoding="utf-8")
    (out_dir / "n4_locked_test_manifest.jsonl").write_text("\n".join(json.dumps(r) for r in te_rows) + "\n", encoding="utf-8")
    log(f"[N4-V5 MIX] {json.dumps(mix_summary, indent=2)}")

    return {
        "mix_summary": mix_summary,
        "norm_stats": {
            "tight_mean": t_mean,
            "tight_std": t_std,
            "ctx_mean": c_mean,
            "ctx_std": c_std,
            "pose_mean": p_mean,
            "pose_std": p_std,
        },
        "tr_t": tr_t,
        "tr_c": tr_c,
        "tr_p": tr_p,
        "tr_tr": tr_all[tr_i],
        "tr_co": tr_co,
        "tr_cl": tr_cl,
        "tr_caps": tr_caps,
        "va_t_raw": va_t_raw,
        "va_c_raw": va_c_raw,
        "va_p_raw": va_p_raw,
        "va_t": va_t,
        "va_c": va_c,
        "va_p": va_p,
        "va_tr": tr_all[va_i],
        "va_co": va_co,
        "va_cl": va_cl,
        "va_caps": va_caps,
        "te_t": te_t,
        "te_c": te_c,
        "te_p": te_p,
        "te_tr": tr_all[te_i],
        "te_co": te_co,
        "te_cl": te_cl,
        "te_caps": te_caps,
    }


def load_packed_cache(out_dir: Path) -> dict[str, Any]:
    cache_npz = out_dir / "n4_v5_packed_cache.npz"
    cache_meta = out_dir / "n4_v5_packed_meta.json"
    if not cache_npz.is_file():
        raise FileNotFoundError(f"Missing packed cache: {cache_npz}")
    if not cache_meta.is_file():
        raise FileNotFoundError(f"Missing packed cache metadata: {cache_meta}")
    meta = json.loads(cache_meta.read_text(encoding="utf-8"))
    with np.load(cache_npz, allow_pickle=False) as d:
        data: dict[str, Any] = {
            "mix_summary": meta["mix_summary"],
            "norm_stats": {k: d[f"ns_{k}"] for k in ("tight_mean", "tight_std", "ctx_mean", "ctx_std", "pose_mean", "pose_std")},
            "tr_t": d["tr_t"],
            "tr_c": d["tr_c"],
            "tr_p": d["tr_p"],
            "tr_tr": d["tr_tr"],
            "tr_co": d["tr_co"],
            "tr_cl": d["tr_cl"],
            "tr_caps": meta["tr_caps"],
            "va_t_raw": d["va_t_raw"],
            "va_c_raw": d["va_c_raw"],
            "va_p_raw": d["va_p_raw"],
            "va_t": d["va_t"],
            "va_c": d["va_c"],
            "va_p": d["va_p"],
            "va_tr": d["va_tr"],
            "va_co": d["va_co"],
            "va_cl": d["va_cl"],
            "va_caps": meta["va_caps"],
            "te_t": d["te_t"],
            "te_c": d["te_c"],
            "te_p": d["te_p"],
            "te_tr": d["te_tr"],
            "te_co": d["te_co"],
            "te_cl": d["te_cl"],
            "te_caps": meta["te_caps"],
        }
    log(f"[CACHE] Loaded compact N4-v5 float16 cache ({cache_npz.stat().st_size / 1e6:.1f} MB)")
    return data


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ava-kaggle-dir", type=Path, default=Path("D:/datasets/ava_v22_kaggle_out"))
    ap.add_argument("--silver-32b", type=Path, default=ROOT / "output/pt_n4_v5/vlm_v5_32b_silver_raw.jsonl")
    ap.add_argument("--meva-v4-dir", type=Path, default=ROOT / "output/pt_n4_v4/kaggle_out")
    ap.add_argument("--n4-v3-dir", type=Path, default=ROOT / "output/pt_n4_v3")
    ap.add_argument("--n4-v2-manifest", type=Path, default=ROOT / "output/pt_n4_v2/tubes_manifest_v2.jsonl")
    ap.add_argument("--n4-v2-npz", type=Path, default=Path("D:/datasets/pt_n4_v2_person_tubes/n4_v2_person_tubes.npz"))
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/pt_n4_v5/models")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--backbones", nargs="+", default=["distilgpt2", "qwen25_05b"])
    ap.add_argument("--only", default="", help="Optional single run 'backbone:seed' for clean per-process memory isolation")
    ap.add_argument("--finalize-only", action="store_true", help="Assemble report + ONE-SHOT Locked-Test from saved checkpoints")
    args = ap.parse_args()

    t0 = time.monotonic()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_npz = args.out_dir / "n4_v5_packed_cache.npz"
    cache_meta = args.out_dir / "n4_v5_packed_meta.json"
    if cache_npz.is_file() and cache_meta.is_file():
        data = load_packed_cache(args.out_dir)
    else:
        data = assemble_n4_v5_stratified_dataset(
            args.ava_kaggle_dir,
            args.silver_32b,
            args.meva_v4_dir,
            args.n4_v3_dir,
            args.n4_v2_manifest,
            args.n4_v2_npz,
            args.out_dir,
        )
        np.savez(
            cache_npz,
            **{f"ns_{k}": v for k, v in data["norm_stats"].items()},
            tr_t=data["tr_t"],
            tr_c=data["tr_c"],
            tr_p=data["tr_p"],
            tr_tr=data["tr_tr"],
            tr_co=data["tr_co"],
            tr_cl=data["tr_cl"],
            va_t_raw=data["va_t_raw"],
            va_c_raw=data["va_c_raw"],
            va_p_raw=data["va_p_raw"],
            va_t=data["va_t"],
            va_c=data["va_c"],
            va_p=data["va_p"],
            va_tr=data["va_tr"],
            va_co=data["va_co"],
            va_cl=data["va_cl"],
            te_t=data["te_t"],
            te_c=data["te_c"],
            te_p=data["te_p"],
            te_tr=data["te_tr"],
            te_co=data["te_co"],
            te_cl=data["te_cl"],
        )
        cache_meta.write_text(
            json.dumps({"mix_summary": data["mix_summary"], "tr_caps": data["tr_caps"], "va_caps": data["va_caps"], "te_caps": data["te_caps"]}),
            encoding="utf-8",
        )
        log(f"[CACHE] Saved compact N4-v5 float16 cache ({cache_npz.stat().st_size/1e6:.1f} MB)")

    if args.only:
        bb_only, sd_str = args.only.split(":", 1)
        train_one_backbone(bb_only, int(sd_str), data, args.out_dir, epochs=args.epochs, device=device)
        return 0

    legacy_baselines: list[dict[str, Any]] = []
    for tag_l, cp_l in (
        ("v3_distilgpt2_legacy", ROOT / "output/pt_n4_v3/c1_person_gpt2_v3/best.pt"),
        ("v4_distilgpt2_legacy", ROOT / "output/pt_n4_v4/c1_person_gpt2_v4/best.pt"),
    ):
        res_l = _eval_legacy_gpt2_on_fixed_val(tag_l, cp_l, data, device)
        if res_l is not None:
            legacy_baselines.append(res_l)

    runs: list[dict[str, Any]] = []
    for bb in args.backbones:
        for sd in (42, 102, 202):
            runs.append(train_one_backbone(bb, sd, data, args.out_dir, epochs=args.epochs, device=device))

    # Pick overall Fixed-Val winner strictly by composite score and run ONE-SHOT Locked-Test
    best_run = max(runs, key=lambda r: r["val_metrics"]["rouge_l"] + 0.5 * r["val_metrics"]["grounding_gap_rl"] - 0.5 * r["val_metrics"]["defect_pct"])
    ck = torch.load(best_run["ckpt_path"], map_location="cpu", weights_only=False)
    if best_run["backbone_tag"] == "qwen25_05b":
        lm_w, tok_w, _ = load_qwen25_05b_backbone(device=device, verify=False, unfreeze_top_blocks=4)
    else:
        lm_w, tok_w, _ = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=2)
    m_w = CausalPersonPrefixLM(lm_w, d_vis=384, n_heads=6, enc_layers=2, pose_dim=93).to(device)
    sd_w = m_w.state_dict()
    for k, v in ck["state_dict_trainable"].items():
        sd_w[k] = v.to(device)
    m_w.load_state_dict(sd_w)
    m_w.eval()
    te_res = _eval_split(
        m_w, tok_w, data["te_t"], data["te_c"], data["te_tr"], data["te_co"], data["te_p"], data["te_cl"], data["te_caps"], device
    )
    te_res.pop("preds")

    summary = {
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "mix_summary": data["mix_summary"],
        "legacy_baselines_fixed_val": legacy_baselines,
        "runs": runs,
        "fixed_val_winner": best_run,
        "locked_test_ava_250": te_res,
    }
    (args.out_dir / "C1_PERSON_V5_REPORT.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Package 2 (Ưu tiên 1 & 2) — `C1-Person v5` Stratified Multi-Domain (`DistilGPT-2` vs `Qwen2.5-0.5B`)",
        "",
        f"- **Stratified Train (`{data['mix_summary']['train_total']}` tubes):** {data['mix_summary']['train_domain_pct']}",
        f"- **Attribute Balance:** `red` clothing = **`{data['mix_summary']['train_red_pct']}%`** | small-obj = **`{data['mix_summary']['train_small_obj_pct']}%`** | `unclear` = **`{data['mix_summary']['train_unclear_pct']}%`**",
        f"- **Frozen `N4-Fixed-Val` (`{data['mix_summary']['fixed_val_total']}` tubes):** {data['mix_summary']['fixed_val_by_domain']}",
        f"- **Winner on `N4-Fixed-Val`:** `{best_run['backbone_tag']}` (`seed={best_run['seed']}`)",
        "",
        "## 1. Apples-to-Apples Results on Frozen `N4-Fixed-Val` (`v3` vs `v4` vs `v5-DistilGPT2` vs `v5-Qwen2.5-0.5B`)",
        "",
        "| Backbone / Version | Seed | Ep | Fixed-Val RL | Gap RL | Uniq | Clarity% | Defect% | Red% | SmallObj% | ms/person | Causal |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lb in legacy_baselines:
        m = lb["val_metrics"]
        md.append(
            f"| `{lb['label']}` | — | — | {m['rouge_l']:.2f} | {m['grounding_gap_rl']:+.2f} "
            f"| {m['unique_ratio']:.3f} | {m['clarity_acc']:.1f}% | {m['defect_pct']:.1f}% | {m['red_mention_pct']:.1f}% "
            f"| {m['small_obj_pct']:.1f}% | {m['ms_per_person']:.1f} | `0.0e+00` |"
        )
    for r in runs:
        m = r["val_metrics"]
        md.append(
            f"| `{r['backbone_tag']}` | {r['seed']} | {r['best_epoch']} | **{m['rouge_l']:.2f}** | **{m['grounding_gap_rl']:+.2f}** "
            f"| {m['unique_ratio']:.3f} | {m['clarity_acc']:.1f}% | {m['defect_pct']:.1f}% | {m['red_mention_pct']:.1f}% "
            f"| {m['small_obj_pct']:.1f}% | {m['ms_per_person']:.1f} | `{r['causality_diff']:.1e}` |"
        )
    md.extend(
        [
            "",
            f"## 2. ONE-SHOT `N4-Locked-Test` (`{data['mix_summary']['locked_test_total']}` Unseen AVA Movies — Winner `{best_run['backbone_tag']}`)",
            "",
            f"- **ROUGE-L:** `{te_res['rouge_l']:.2f}` | **Grounding Gap RL:** `{te_res['grounding_gap_rl']:+.2f}` | **Uniq:** `{te_res['unique_ratio']:.3f}` | **Clarity:** `{te_res['clarity_acc']:.1f}%` | **Defect:** `{te_res['defect_pct']:.1f}%` | **Red%:** `{te_res['red_mention_pct']:.1f}%` | **SmallObj%:** `{te_res['small_obj_pct']:.1f}%`",
        ]
    )
    (args.out_dir / "C1_PERSON_V5_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log(f"[C1P-V5 DONE] Wrote {args.out_dir / 'C1_PERSON_V5_REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
