"""Train one Stage-1 architecture-comparison caption model (`A_gru`, `B_transformer`, `C_gpt2_top2`, `C_gpt2_all6`).

Uses the N4-v5 packed cache (never touching any `te_` key), identical five inputs, loss, schedule, and Fixed-Val
selection rule across all four arms, plus tokenizer-comparable train/val nats per reference word every 2 epochs.

  python -m scripts.train_pt_c1_person_arch --arch B_transformer --seed 42 --lr-mult 1.0 --fraction 1.0 --epochs 30
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from online_lvc_pt.c1_person_qwen25 import CausalPersonPrefixLM
from online_lvc_pt.c1_person_scratch import (
    BPECaptionTokenizer,
    GRUPersonCaptioner,
    TransformerPersonCaptioner,
)
from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone
from scripts.eval_pt_c1_person_v5_paper_suite import LoadedModel
from scripts.train_pt_c1_person_v5 import (
    _encode_lm_batch,
    _eval_split,
    _verify_causality,
    amp_dtype,
    load_packed_cache,
    log,
)

ROOT = Path(__file__).resolve().parents[1]
ARCHES = ("A_gru", "B_transformer", "C_gpt2_top2", "C_gpt2_all6")
BASE_LR = {"A_gru": 1e-3, "B_transformer": 5e-4, "C_adapter": 1e-3, "C_lm": 5e-5}
SCRATCH_ENC_PREFIXES = ("vis_norm.", "vis_proj.", "enc_blocks.", "enc_gru.", "enc_norm.", "coco_proj.", "clarity_head.")
SIT_STAND_TEMPLATES = (
    ("A person stands near a chair, then sits down.", "A person sits on a chair, then stands up."),
    ("A person moves from standing to sitting.", "A person moves from sitting to standing."),
    ("A person in dark clothing stands, then sits on a couch.", "A person in dark clothing sits on a couch, then stands."),
    ("A person in a light top walks to a seat and sits down.", "A person in a light top rises from a seat and walks away."),
)


def run_stem(arch: str, seed: int, lr_mult: float, fraction: float, run_tag: str = "") -> str:
    base = f"{arch}_s{seed}_lr{lr_mult:g}_f{fraction:g}"
    return f"{base}_{run_tag}" if run_tag else base


def select_train_indices(n: int, fraction: float) -> np.ndarray:
    """Nested random subset: first `round(fraction * n)` rows of a single `default_rng(42)` permutation."""
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    k = max(1, min(n, round(fraction * n)))
    return np.random.default_rng(42).permutation(n)[:k]


def _encode_batch(captions: list[str], tok: Any) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(tok, BPECaptionTokenizer):
        return tok.encode_batch(captions, max_len=48)
    return _encode_lm_batch(captions, tok, max_len=40)


def _is_encoder_param(arch: str, name: str) -> bool:
    return (not name.startswith("lm.")) if arch.startswith("C_gpt2") else name.startswith(SCRATCH_ENC_PREFIXES)


def _check_causality(model: nn.Module, clip_dim: int, pose_dim: int, device: str) -> float:
    if clip_dim == 1024 and pose_dim == 93:
        return _verify_causality(model, device)  # type: ignore[arg-type]
    model.eval()
    with torch.no_grad():
        t1 = torch.randn(2, 8, clip_dim, device=device)
        c1 = torch.randn(2, 8, clip_dim, device=device)
        tr1 = torch.rand(2, 8, 8, device=device)
        co1 = torch.zeros(2, 15, device=device)
        p1 = torch.randn(2, 8, pose_dim, device=device)
        t2, c2, tr2, p2 = t1.clone(), c1.clone(), tr1.clone(), p1.clone()
        t2[:, 4:] = torch.randn_like(t2[:, 4:]) * 5.0
        c2[:, 4:] = torch.randn_like(c2[:, 4:]) * 5.0
        tr2[:, 4:] = torch.rand_like(tr2[:, 4:])
        p2[:, 4:] = torch.randn_like(p2[:, 4:]) * 5.0
        pr1, _ = model.encode_prefix(t1, c1, tr1, co1, p1)  # type: ignore[operator]
        pr2, _ = model.encode_prefix(t2, c2, tr2, co1, p2)  # type: ignore[operator]
        return float((pr1[:, :4] - pr2[:, :4]).abs().max().item())


@torch.no_grad()
def eval_nats_per_word(
    model: nn.Module, tok: Any, split: dict[str, Any], device: str, batch_size: int = 48
) -> float:
    """Mean NLL without label smoothing as nats per reference word (tokenizer-comparable)."""
    model.eval()
    total_nats, total_words = 0.0, 0
    caps = split["caps"]
    for s in range(0, len(caps), batch_size):
        xt = torch.from_numpy(split["t"][s : s + batch_size].astype(np.float32)).to(device)
        xc = torch.from_numpy(split["c"][s : s + batch_size].astype(np.float32)).to(device)
        xtr = torch.from_numpy(split["tr"][s : s + batch_size].astype(np.float32)).to(device)
        xco = torch.from_numpy(split["co"][s : s + batch_size].astype(np.float32)).to(device)
        xp = torch.from_numpy(split["p"][s : s + batch_size].astype(np.float32)).to(device)
        batch_caps = caps[s : s + batch_size]
        ids, msk = _encode_batch(batch_caps, tok)
        ids, msk = ids.to(device), msk.to(device)
        pref, _ = model.encode_prefix(xt, xc, xtr, xco, xp)  # type: ignore[operator]
        row_nll = model.sequence_nll(pref, ids, msk, label_smoothing=0.0)  # type: ignore[operator]
        total_nats += float((row_nll * msk.float().sum(dim=1)).sum().item())
        total_words += sum(max(1, len(c.split())) for c in batch_caps)
    return round(total_nats / max(1, total_words), 4)


def _build_model(
    arch: str, train_caps: list[str], *, clip_dim: int, pose_dim: int, d_vis: int, vocab_size: int, device: str,
    dropout: float = 0.25, dec_dropout: float = 0.2, word_dropout: float = 0.0, use_ctx: bool = True,
) -> tuple[nn.Module, Any, dict[str, Any], dict[str, Any] | None]:
    n_heads = 6 if d_vis % 6 == 0 else 4
    if arch == "A_gru":
        tok = BPECaptionTokenizer.fit(train_caps, vocab_size=vocab_size)
        mk = {"clip_dim": clip_dim, "pose_dim": pose_dim, "d_vis": d_vis, "enc_hidden": d_vis * 3 // 2,
              "dec_hidden": d_vis * 2, "attn_dim": d_vis, "enc_layers": 2, "dec_layers": 2,
              "dropout": dropout, "dec_dropout": dec_dropout, "word_dropout": word_dropout, "use_ctx": use_ctx}
        return GRUPersonCaptioner(vocab_size=len(tok), **mk).to(device), tok, mk, None
    if arch == "B_transformer":
        tok = BPECaptionTokenizer.fit(train_caps, vocab_size=vocab_size)
        mk = {"clip_dim": clip_dim, "pose_dim": pose_dim, "d_vis": d_vis, "n_heads": n_heads,
              "enc_layers": 2, "dec_layers": 4, "ffn_dim": d_vis * 4,
              "dropout": dropout, "dec_dropout": dec_dropout, "word_dropout": word_dropout, "use_ctx": use_ctx}
        return TransformerPersonCaptioner(vocab_size=len(tok), **mk).to(device), tok, mk, None
    if arch in ("C_gpt2_top2", "C_gpt2_all6"):
        unfreeze = 2 if arch == "C_gpt2_top2" else 6
        lm, tok, prov = load_distilgpt2_backbone(device=device, verify=True, unfreeze_top_blocks=unfreeze)
        mk = {"clip_dim": clip_dim, "pose_dim": pose_dim, "d_vis": d_vis, "n_heads": n_heads, "enc_layers": 2}
        return CausalPersonPrefixLM(lm, **mk).to(device), tok, mk, dataclasses.asdict(prov)
    raise ValueError(f"Unknown arch={arch}")


def _make_optimizer(
    arch: str, model: nn.Module, lr_mult: float, weight_decay: float = 0.02
) -> tuple[torch.optim.AdamW, list[nn.Parameter]]:
    if arch.startswith("C_gpt2"):
        ad = [p for n, p in model.named_parameters() if not n.startswith("lm.") and p.requires_grad]
        lm = [p for n, p in model.named_parameters() if n.startswith("lm.") and p.requires_grad]
        groups = [
            {"params": ad, "lr": BASE_LR["C_adapter"] * lr_mult, "weight_decay": weight_decay},
            {"params": lm, "lr": BASE_LR["C_lm"] * lr_mult, "weight_decay": min(0.01, weight_decay)},
        ]
        return torch.optim.AdamW(groups), ad + lm
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=BASE_LR[arch] * lr_mult, weight_decay=weight_decay), params


def _make_scheduler(
    opt: torch.optim.Optimizer, *, total_steps: int, warmup_steps: int
) -> torch.optim.lr_scheduler.LRScheduler:
    if warmup_steps <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=5e-6)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return 0.05 + 0.95 * (step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def _load_extra_train_balanced(extra_dir: Path, fixed_val_manifest: Path | None = None) -> tuple[dict[str, np.ndarray], list[str], dict[str, int], dict[str, Any]]:
    """Load `extra_train.{npz,jsonl}` once per epoch, enforcing cctv_har fall+lie_down <= walk+run and zero val overlap."""
    jsonl_path, npz_path = extra_dir / "extra_train.jsonl", extra_dir / "extra_train.npz"
    rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    with np.load(npz_path, allow_pickle=False) as z:
        arrs = {k: z[k] for k in ("t", "c", "p", "tr", "co", "cl")}
    if any(len(arrs[k]) != len(rows) for k in arrs):
        raise ValueError(f"Mismatched extra_train arrays vs jsonl rows in {extra_dir}")

    if fixed_val_manifest is not None and fixed_val_manifest.is_file():
        va_rows = [json.loads(ln) for ln in fixed_val_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        va_vids = {(str(r.get("dataset", "")), str(r.get("video_id", ""))) for r in va_rows}
        ex_vids = {(str(r.get("dataset", "")), str(r.get("video_id", ""))) for r in rows}
        overlap = va_vids & ex_vids
        if overlap:
            raise RuntimeError(f"Data leakage detected between extra_train and Fixed-Val: {list(overlap)[:3]}")

    # Enforce cctv_har balance: fall + lie_down <= walk + run
    cctv_fall = [i for i, r in enumerate(rows) if r.get("dataset") == "cctv_har" and r.get("family") in ("fall", "lie_down")]
    cctv_move = [i for i, r in enumerate(rows) if r.get("dataset") == "cctv_har" and r.get("family") in ("walk", "run")]
    if len(cctv_fall) > len(cctv_move) and cctv_move:
        rng = np.random.default_rng(42)
        keep_fall = set(rng.choice(cctv_fall, size=len(cctv_move), replace=False).tolist())
        drop = set(cctv_fall) - keep_fall
        keep_idx = np.array([i for i in range(len(rows)) if i not in drop], dtype=np.int64)
        rows = [rows[int(i)] for i in keep_idx]
        arrs = {k: v[keep_idx] for k, v in arrs.items()}

    sit_idx = np.array([i for i, r in enumerate(rows) if r.get("family") == "sit_down"], dtype=np.int64)
    stand_idx = np.array([i for i, r in enumerate(rows) if r.get("family") == "stand_up"], dtype=np.int64)
    stats = {
        "n_extra": len(rows),
        "n_cctv_fall_lie": sum(1 for r in rows if r.get("dataset") == "cctv_har" and r.get("family") in ("fall", "lie_down")),
        "n_cctv_walk_run": sum(1 for r in rows if r.get("dataset") == "cctv_har" and r.get("family") in ("walk", "run")),
        "n_sit_down": len(sit_idx),
        "n_stand_up": len(stand_idx),
    }
    return arrs, [str(r["caption"]) for r in rows], stats, {"sit_idx": sit_idx, "stand_idx": stand_idx, "arrs": arrs}


def _train_epoch(
    model: nn.Module, tok: Any, tr: dict[str, Any], opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LRScheduler, scaler: torch.amp.GradScaler,
    params: list[nn.Parameter], rng: np.random.Generator, *, batch_size: int, device: str, amp_dt: torch.dtype,
    label_smoothing: float = 0.05, sit_stand_weight: float = 0.0, sit_stand_ctx: dict[str, Any] | None = None,
) -> float:
    model.train()
    clar_ce = nn.CrossEntropyLoss()
    n_tr, tot, nb = len(tr["caps"]), 0.0, 0
    order = rng.permutation(n_tr)
    for s in range(0, n_tr, batch_size):
        idx = order[s : s + batch_size]
        xt = torch.from_numpy(tr["t"][idx].astype(np.float32)).to(device)
        xc = torch.from_numpy(tr["c"][idx].astype(np.float32)).to(device)
        xtr = torch.from_numpy(tr["tr"][idx].astype(np.float32)).to(device)
        xco = torch.from_numpy(tr["co"][idx].astype(np.float32)).to(device)
        xp = torch.from_numpy(tr["p"][idx].astype(np.float32)).to(device)
        ycl = torch.from_numpy(tr["cl"][idx]).to(device)
        ids, msk = _encode_batch([tr["caps"][int(i)] for i in idx], tok)
        ids, msk = ids.to(device), msk.to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=device.startswith("cuda")):
            pref, clg = model.encode_prefix(xt, xc, xtr, xco, xp)  # type: ignore[operator]
            nll_pos = model.sequence_nll(pref, ids, msk, label_smoothing=label_smoothing)  # type: ignore[operator]
            nll_neg = model.sequence_nll(torch.roll(pref, shifts=1, dims=0), ids, msk, label_smoothing=0.0)  # type: ignore[operator]
            margin = torch.relu(0.45 - (nll_neg - nll_pos)).mean()
            loss = nll_pos.mean() + 0.35 * margin + 0.25 * clar_ce(clg.float(), ycl)
            if sit_stand_weight > 0.0 and sit_stand_ctx is not None:
                s_pool, u_pool, ex = sit_stand_ctx["sit_idx"], sit_stand_ctx["stand_idx"], sit_stand_ctx["arrs"]
                if len(s_pool) >= 4 and len(u_pool) >= 4:
                    pick_s = rng.choice(s_pool, size=4, replace=False)
                    pick_u = rng.choice(u_pool, size=4, replace=False)
                    d_idx = np.concatenate([pick_s, pick_u])
                    d_pref, _ = model.encode_prefix(  # type: ignore[operator]
                        torch.from_numpy(ex["t"][d_idx].astype(np.float32)).to(device),
                        torch.from_numpy(ex["c"][d_idx].astype(np.float32)).to(device),
                        torch.from_numpy(ex["tr"][d_idx].astype(np.float32)).to(device),
                        torch.from_numpy(ex["co"][d_idx].astype(np.float32)).to(device),
                        torch.from_numpy(ex["p"][d_idx].astype(np.float32)).to(device),
                    )
                    pair = SIT_STAND_TEMPLATES[int(rng.integers(len(SIT_STAND_TEMPLATES)))]
                    logits_dir = []
                    for tmpl in pair:
                        t_ids, t_msk = _encode_batch([tmpl] * len(d_idx), tok)
                        t_ids, t_msk = t_ids.to(device), t_msk.to(device)
                        rnll = model.sequence_nll(d_pref, t_ids, t_msk, label_smoothing=0.0)  # type: ignore[operator]
                        logits_dir.append(-(rnll * t_msk.float().sum(dim=1)))
                    tgt = torch.tensor([0] * 4 + [1] * 4, dtype=torch.long, device=device)
                    loss = loss + sit_stand_weight * torch.nn.functional.cross_entropy(torch.stack(logits_dir, dim=1), tgt)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        tot += float(loss.item())
        nb += 1
    return tot / max(1, nb)


def _weight_deltas(arch: str, model: nn.Module, init_w: dict[str, torch.Tensor]) -> tuple[float, float]:
    enc_sq, dec_sq = 0.0, 0.0
    for n, p in model.named_parameters():
        if n not in init_w:
            continue
        sq = float((p.detach().float().cpu() - init_w[n]).pow(2).sum().item())
        if _is_encoder_param(arch, n):
            enc_sq += sq
        else:
            dec_sq += sq
    return round(math.sqrt(enc_sq), 4), round(math.sqrt(dec_sq), 4)


def _atomic_save(pt_path: Path, payload: dict[str, Any], json_path: Path, summary: dict[str, Any]) -> None:
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    pt_tmp = pt_path.with_suffix(".pt.tmp")
    torch.save(payload, pt_tmp)
    os.replace(pt_tmp, pt_path)
    js_tmp = json_path.with_suffix(".json.tmp")
    js_tmp.write_text(json.dumps(summary, indent=1), encoding="utf-8", newline="\n")
    os.replace(js_tmp, json_path)


def _split_dict(data: dict[str, Any], prefix: str, idx: np.ndarray | None = None) -> dict[str, Any]:
    caps = data[f"{prefix}_caps"]
    if idx is None:
        return {k: data[f"{prefix}_{k}"] for k in ("t", "c", "p", "tr", "co", "cl")} | {"caps": caps}
    return {k: data[f"{prefix}_{k}"][idx] for k in ("t", "c", "p", "tr", "co", "cl")} | {
        "caps": [caps[int(i)] for i in idx]
    }


def _train_loop(
    arch: str, model: nn.Module, tok: Any, tr: dict[str, Any], probe: dict[str, Any],
    va: dict[str, Any], init_w: dict[str, torch.Tensor], *, seed: int, lr_mult: float,
    epochs: int, batch_size: int, device: str, amp_dt: torch.dtype,
    warmup_epochs: float = 0.0, weight_decay: float = 0.02, label_smoothing: float = 0.05,
    patience_evals: int = 0, sit_stand_weight: float = 0.0, sit_stand_ctx: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], list[dict[str, Any]]]:
    opt, params = _make_optimizer(arch, model, lr_mult, weight_decay=weight_decay)
    steps_per_ep = max(1, (len(tr["caps"]) + batch_size - 1) // batch_size)
    warmup_steps = round(max(0.0, warmup_epochs) * steps_per_ep)
    sched = _make_scheduler(opt, total_steps=epochs * steps_per_ep, warmup_steps=warmup_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda") and amp_dt == torch.float16)
    rng = np.random.default_rng(seed)
    best: dict[str, Any] = {"score": -1e9, "epoch": 0, "val": {}, "val_nats": 0.0, "train_nats": 0.0}
    best_sd: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    stale_evals = 0
    for ep in range(1, epochs + 1):
        loss = _train_epoch(
            model, tok, tr, opt, sched, scaler, params, rng,
            batch_size=batch_size, device=device, amp_dt=amp_dt,
            label_smoothing=label_smoothing, sit_stand_weight=sit_stand_weight, sit_stand_ctx=sit_stand_ctx,
        )
        row: dict[str, Any] = {"epoch": ep, "train_loss": round(loss, 4)}
        if ep % 2 == 0 or ep == epochs:
            va_res = _eval_split(
                model, tok, va["t"], va["c"], va["tr"], va["co"], va["p"], va["cl"], va["caps"], device  # type: ignore[arg-type]
            )
            va_res.pop("preds")
            val_nats = eval_nats_per_word(model, tok, va, device, batch_size)
            tr_nats = eval_nats_per_word(model, tok, probe, device, batch_size)
            score = round(va_res["rouge_l"] + 0.5 * va_res["grounding_gap_rl"] - 0.5 * va_res["defect_pct"], 4)
            row.update(val_metrics=va_res, selection_score=score, val_nats_per_word=val_nats, train_nats_per_word=tr_nats)
            log(f"[{arch} s={seed} lr={lr_mult:g}] ep={ep:02d}/{epochs} loss={loss:.3f} sc={score:.2f} nats={tr_nats:.2f}/{val_nats:.2f}")
            if score > best["score"]:
                best = {"score": score, "epoch": ep, "val": va_res, "val_nats": val_nats, "train_nats": tr_nats}
                best_sd = {
                    n: p.detach().cpu().clone()
                    for n, p in model.state_dict().items()
                    if not arch.startswith("C_gpt2") or n in init_w or not n.startswith("lm.")
                }
                stale_evals = 0
            else:
                stale_evals += 1
            if patience_evals > 0 and stale_evals >= patience_evals and ep < epochs:
                history.append(row)
                log(f"[{arch} s={seed}] early stop at ep={ep} (best ep={best['epoch']}, sc={best['score']:.2f})")
                break
        history.append(row)
    assert best_sd is not None
    return best, best_sd, history


def _verify_and_package(
    arch: str,
    model: nn.Module,
    tok: Any,
    best_sd: dict[str, torch.Tensor],
    init_w: dict[str, torch.Tensor],
    meta: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    dev = meta["device"]
    cur = model.state_dict()
    for k, v in best_sd.items():
        cur[k] = v.to(dev)
    model.load_state_dict(cur)
    model.eval()
    caus = _check_causality(model, meta["clip_dim"], meta["pose_dim"], dev)
    assert caus < 1e-5, f"Causality violation: {caus}"
    enc_d, dec_d = _weight_deltas(arch, model, init_w)
    assert enc_d > 0.0 and dec_d > 0.0, f"Zero weight update: enc={enc_d}, dec={dec_d}"
    best = meta["best"]
    payload = {
        "arch": arch, "settings": meta["settings"], "provenance": meta["prov"], "best_epoch": best["epoch"],
        "selection_score": best["score"], "val_metrics": best["val"], "causality_diff": caus,
        "enc_weight_delta": enc_d, "dec_weight_delta": dec_d, "norm_stats": meta["norm_stats"],
        "state_dict_trainable": best_sd, "tokenizer": tok.to_dict() if isinstance(tok, BPECaptionTokenizer) else None,
    }
    summary = {
        "arch": arch, "seed": meta["seed"], "lr_mult": meta["lr_mult"], "fraction": meta["fraction"],
        "epochs": meta["epochs"], "batch_size": meta["batch_size"], "n_train_rows": meta["n_train_rows"],
        "best_epoch": best["epoch"], "selection_score": best["score"], "val_metrics": best["val"],
        "val_nats_per_word": best["val_nats"], "train_nats_per_word": best["train_nats"],
        "causality_diff": caus, "enc_weight_delta": enc_d, "dec_weight_delta": dec_d,
        "trained_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_params": sum(p.numel() for p in model.parameters()),
        "gpu": torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu",
        "train_dtype": str(meta["amp_dt"]), "minutes": round((time.monotonic() - meta["t0"]) / 60.0, 3),
        "ckpt_name": meta["pt_name"], "history": meta["history"],
    }
    return payload, summary


def train_arch(
    arch: str, *, seed: int = 42, lr_mult: float = 1.0, fraction: float = 1.0, epochs: int = 30,
    batch_size: int = 48, cache_dir: Path = ROOT / "output/pt_n4_v5/models",
    out_dir: Path = ROOT / "output/pt_c1_arch/models", device: str | None = None,
    d_vis: int = 384, vocab_size: int = 2048,
    warmup_epochs: float = 0.0, dropout: float = 0.25, dec_dropout: float = 0.20,
    word_dropout: float = 0.0, weight_decay: float = 0.02, label_smoothing: float = 0.05,
    patience_evals: int = 0, extra_data_dir: Path | None = None, sit_stand_weight: float = 0.0,
    use_ctx: bool = True, run_tag: str = "",
) -> dict[str, Any]:
    stem = run_stem(arch, seed, lr_mult, fraction, run_tag=run_tag)
    pt_path, json_path = out_dir / f"{stem}.pt", out_dir / f"{stem}.json"
    if json_path.is_file():
        log(f"[SKIP] {json_path.name} already exists")
        return json.loads(json_path.read_text(encoding="utf-8"))
    t0, dev = time.monotonic(), device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = {k: v for k, v in load_packed_cache(cache_dir).items() if not k.startswith("te_")}
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr = _split_dict(data, "tr", select_train_indices(len(data["tr_caps"]), fraction))
    va = _split_dict(data, "va")
    extra_stats: dict[str, int] | None = None
    sit_stand_ctx: dict[str, Any] | None = None
    if extra_data_dir is not None:
        val_manifest = cache_dir / "n4_fixed_val_manifest.jsonl"
        ex_arrs, ex_caps, extra_stats, sit_stand_ctx = _load_extra_train_balanced(extra_data_dir, val_manifest)
        tr = {k: np.concatenate([tr[k], ex_arrs[k].astype(tr[k].dtype)]) for k in ("t", "c", "p", "tr", "co", "cl")} | {
            "caps": [*tr["caps"], *ex_caps]
        }
        log(f"[EXTRA] merged {extra_data_dir.name}: {extra_stats}")
    p_idx = np.random.default_rng(7).permutation(len(tr["caps"]))[: min(1203, len(tr["caps"]))]
    probe = {k: [tr["caps"][int(i)] for i in p_idx] if k == "caps" else tr[k][p_idx] for k in tr}
    clip_dim, pose_dim = int(tr["t"].shape[-1]), int(tr["p"].shape[-1])
    model, tok, mk, prov = _build_model(
        arch, tr["caps"], clip_dim=clip_dim, pose_dim=pose_dim, d_vis=d_vis, vocab_size=vocab_size, device=dev,
        dropout=dropout, dec_dropout=dec_dropout, word_dropout=word_dropout, use_ctx=use_ctx,
    )
    init_w = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    amp_dt = amp_dtype(dev) if dev.startswith("cuda") else torch.float32
    best, best_sd, history = _train_loop(
        arch, model, tok, tr, probe, va, init_w, seed=seed, lr_mult=lr_mult,
        epochs=epochs, batch_size=batch_size, device=dev, amp_dt=amp_dt,
        warmup_epochs=warmup_epochs, weight_decay=weight_decay, label_smoothing=label_smoothing,
        patience_evals=patience_evals, sit_stand_weight=sit_stand_weight, sit_stand_ctx=sit_stand_ctx,
    )
    settings = {
        "arch": arch, "seed": seed, "lr_mult": lr_mult, "fraction": fraction,
        "epochs": epochs, "batch_size": batch_size, "model_kwargs": mk,
        "warmup_epochs": warmup_epochs, "weight_decay": weight_decay,
        "label_smoothing": label_smoothing, "patience_evals": patience_evals,
        "sit_stand_weight": sit_stand_weight, "extra_stats": extra_stats, "run_tag": run_tag,
    }
    meta = {
        "device": dev, "clip_dim": clip_dim, "pose_dim": pose_dim, "best": best, "settings": settings,
        "prov": prov, "norm_stats": data["norm_stats"], "seed": seed, "lr_mult": lr_mult,
        "fraction": fraction, "epochs": epochs, "batch_size": batch_size, "n_train_rows": len(tr["caps"]),
        "amp_dt": amp_dt, "t0": t0, "pt_name": pt_path.name, "history": history,
    }
    payload, summary = _verify_and_package(arch, model, tok, best_sd, init_w, meta)
    summary["run_tag"] = run_tag
    if extra_stats is not None:
        summary["extra_stats"] = extra_stats
    _atomic_save(pt_path, payload, json_path, summary)
    return summary


def load_arch_checkpoint(path: Path | str, device: str) -> LoadedModel:
    """Load any Stage-1 architecture checkpoint into a `LoadedModel` compatible with `generate`."""
    ckpt = Path(path)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    arch, mk = str(ck["arch"]), dict(ck["settings"]["model_kwargs"])
    if arch in ("A_gru", "B_transformer"):
        tok: Any = BPECaptionTokenizer.from_dict(ck["tokenizer"])
        cls = GRUPersonCaptioner if arch == "A_gru" else TransformerPersonCaptioner
        model: nn.Module = cls(vocab_size=len(tok), **mk).to(device)
        model.load_state_dict(ck["state_dict_trainable"])
    elif arch in ("C_gpt2_top2", "C_gpt2_all6"):
        unfreeze = 2 if arch == "C_gpt2_top2" else 6
        lm, tok, _ = load_distilgpt2_backbone(device=device, verify=False, unfreeze_top_blocks=unfreeze)
        model = CausalPersonPrefixLM(lm, **mk).to(device)
        sd = model.state_dict()
        for k, v in ck["state_dict_trainable"].items():
            sd[k] = v.to(device)
        model.load_state_dict(sd)
    else:
        raise ValueError(f"Unknown checkpoint arch={arch}")
    model.eval()
    return LoadedModel(ckpt.stem, model, tok, None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arch", choices=ARCHES, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr-mult", type=float, default=1.0)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "output/pt_n4_v5/models")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/pt_c1_arch/models")
    ap.add_argument("--device", default="")
    ap.add_argument("--d-vis", type=int, default=384)
    ap.add_argument("--vocab-size", type=int, default=2048)
    ap.add_argument("--warmup-epochs", type=float, default=0.0)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--dec-dropout", type=float, default=0.20)
    ap.add_argument("--word-dropout", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--patience-evals", type=int, default=0)
    ap.add_argument("--extra-data-dir", type=Path, default=None)
    ap.add_argument("--sit-stand-weight", type=float, default=0.0)
    ap.add_argument("--no-ctx", action="store_true")
    ap.add_argument("--run-tag", default="")
    args = ap.parse_args()
    train_arch(
        args.arch, seed=args.seed, lr_mult=args.lr_mult, fraction=args.fraction, epochs=args.epochs,
        batch_size=args.batch_size, cache_dir=args.cache_dir, out_dir=args.out_dir,
        device=args.device or None, d_vis=args.d_vis, vocab_size=args.vocab_size,
        warmup_epochs=args.warmup_epochs, dropout=args.dropout, dec_dropout=args.dec_dropout,
        word_dropout=args.word_dropout, weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing, patience_evals=args.patience_evals,
        extra_data_dir=args.extra_data_dir, sit_stand_weight=args.sit_stand_weight,
        use_ctx=not args.no_ctx, run_tag=args.run_tag,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
