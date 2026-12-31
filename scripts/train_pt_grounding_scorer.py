"""Train the self-trained visual-text `GroundingScorer` (`v6-grounding-rerank`).

Uses frozen CLIP ViT-L/14 text embeddings (loaded via `online_lvc_pt/infra/clip_encoder.py`, `local_files_only=True`)
and frozen packed person-tube visual features (`tr_t`, `tr_p`, `tr_co`). Evaluates only on a train holdout (for early
stopping) and on `N4-Fixed-Val` (`load_split("va")`); NEVER loads or touches `N4-Locked-Test`.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from online_lvc_pt.grounding_scorer import GroundingScorer, make_hallucination_negative
from online_lvc_pt.infra.clip_encoder import (
    FrozenClipTextEncoder,
    load_clip_visual_projection,
)
from scripts.eval_pt_c1_person_v5_paper_suite import load_split


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def captions_cache_key(captions: list[str], seed: int) -> str:
    h = hashlib.sha1()
    h.update(f"seed={seed}\n".encode())
    for cap in captions:
        h.update(cap.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def load_or_build_text_cache(
    cache_path: Path,
    captions: list[str],
    seed: int,
    text_encoder: FrozenClipTextEncoder,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(pos_emb [N, 768], neg_emb [N, 2, 768])` float32, cached by sha1(captions + seed)."""
    key = captions_cache_key(captions, seed)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as d:
            if "cache_key" in d.files and str(d["cache_key"].item()) == key:
                log(f"Loaded cached text embeddings from {cache_path} (n={len(captions)})")
                return d["pos_emb"].astype(np.float32), d["neg_emb"].astype(np.float32)

    rng = np.random.default_rng(seed)
    neg_a = [make_hallucination_negative(c, rng) for c in captions]
    neg_b = [make_hallucination_negative(c, rng) for c in captions]
    log(f"Encoding {len(captions)} train captions + 2x hard negatives with frozen CLIP text tower...")
    pos_emb = text_encoder.encode(captions, batch_size=256).numpy().astype(np.float32)
    neg_a_emb = text_encoder.encode(neg_a, batch_size=256).numpy().astype(np.float32)
    neg_b_emb = text_encoder.encode(neg_b, batch_size=256).numpy().astype(np.float32)
    neg_emb = np.stack([neg_a_emb, neg_b_emb], axis=1)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, cache_key=np.array(key), pos_emb=pos_emb, neg_emb=neg_emb)
    log(f"Saved text embedding cache -> {cache_path}")
    return pos_emb, neg_emb


def grounding_loss(
    scorer: GroundingScorer,
    v: torch.Tensor,
    t_pos: torch.Tensor,
    t_neg: torch.Tensor,
) -> torch.Tensor:
    """Symmetric in-batch InfoNCE with per-row hard negative column + margin hinge on cosine gap."""
    vf, pf, nf = v.float(), t_pos.float(), t_neg.float()
    scale = scorer.scale().float()
    sim = vf @ pf.T
    s_pos = sim.diag()
    s_hardneg = (vf * nf).sum(dim=-1)

    logits_v2t = scale * torch.cat([sim, s_hardneg.unsqueeze(1)], dim=1)
    logits_t2v = scale * sim.T
    labels = torch.arange(vf.shape[0], device=vf.device)
    loss_infonce = 0.5 * (F.cross_entropy(logits_v2t, labels) + F.cross_entropy(logits_t2v, labels))
    loss_margin = 0.5 * F.relu(0.2 - (s_pos - s_hardneg)).mean()
    return loss_infonce + loss_margin


@torch.no_grad()
def eval_metrics_from_embeddings(
    v_norm: torch.Tensor,
    t_pos_norm: torch.Tensor,
    t_neg_norm: torch.Tensor,
    *,
    chunk_size: int = 100,
    seed: int = 1234,
) -> dict[str, float]:
    """Compute hard-negative accuracy (`s_pos > s_hardneg`) and visual->text R@1 in seeded chunks of 100."""
    vf = v_norm.float().cpu()
    pf = t_pos_norm.float().cpu()
    nf = t_neg_norm.float().cpu()
    if nf.ndim == 2:
        nf = nf.unsqueeze(1)

    s_pos = (vf * pf).sum(dim=-1, keepdim=True)
    s_neg = (vf.unsqueeze(1) * nf).sum(dim=-1)
    hardneg_acc = float((s_pos > s_neg).float().mean().item())

    n = vf.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    chunks = (
        [perm[i : i + chunk_size] for i in range(0, n - chunk_size + 1, chunk_size)]
        if n >= chunk_size
        else [perm]
    )
    hits, total = 0, 0
    for idx in chunks:
        idx_t = torch.from_numpy(idx).long()
        sim = vf[idx_t] @ pf[idx_t].T
        preds = sim.argmax(dim=1)
        hits += int((preds == torch.arange(len(idx))).sum().item())
        total += len(idx)
    r_at_1 = hits / max(1, total)
    return {
        "hardneg_acc": round(hardneg_acc, 4),
        "hardneg_acc_pct": round(100.0 * hardneg_acc, 2),
        "r_at_1": round(r_at_1, 4),
        "r_at_1_pct": round(100.0 * r_at_1, 2),
        "sum_score": round(hardneg_acc + r_at_1, 4),
    }


@torch.no_grad()
def encode_scorer_embeddings(
    scorer: GroundingScorer,
    tight: np.ndarray,
    pose: np.ndarray,
    coco: np.ndarray,
    pos_emb: np.ndarray,
    neg_emb: np.ndarray,
    device: str,
    batch_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scorer.eval()
    v_chunks, p_chunks, n_chunks = [], [], []
    n = tight.shape[0]
    for s in range(0, n, batch_size):
        xt = torch.from_numpy(np.ascontiguousarray(tight[s : s + batch_size]).astype(np.float32)).to(device)
        xp = torch.from_numpy(np.ascontiguousarray(pose[s : s + batch_size]).astype(np.float32)).to(device)
        xco = torch.from_numpy(np.ascontiguousarray(coco[s : s + batch_size]).astype(np.float32)).to(device)
        pe = torch.from_numpy(np.ascontiguousarray(pos_emb[s : s + batch_size]).astype(np.float32)).to(device)
        ne = torch.from_numpy(np.ascontiguousarray(neg_emb[s : s + batch_size]).astype(np.float32)).to(device)
        v_chunks.append(scorer.embed_visual(xt, xp, xco).cpu())
        p_chunks.append(scorer.embed_text(pe).cpu())
        n_chunks.append(scorer.embed_text(ne).cpu())
    return torch.cat(v_chunks, dim=0), torch.cat(p_chunks, dim=0), torch.cat(n_chunks, dim=0)


def weight_delta_l2(init_params: dict[str, torch.Tensor], state_dict: dict[str, torch.Tensor]) -> float:
    sq = 0.0
    for name, w0 in init_params.items():
        diff = state_dict[name].detach().float().cpu() - w0
        sq += float((diff * diff).sum().item())
    return float(sq**0.5)


def write_markdown_report(path: Path, report: dict[str, Any]) -> None:
    tr = report["fixed_val"]["trained_scorer"]
    zs = report["fixed_val"]["zero_shot_clip"]
    ho = report["best_holdout"]
    lines = [
        "# Grounding Scorer Report (`v6-grounding-rerank`)",
        "",
        f"- Train samples: {report['n_train']} (holdout: {report['n_holdout']}), epochs: {report['epochs']}, best epoch: {report['best_epoch']}",
        f"- Parameters: {report['param_count']:,} | `||ΔW||_2 = {report['weight_delta_l2']:.4f}`",
        f"- Best holdout: hardneg_acc = {ho['hardneg_acc_pct']:.2f}%, R@1(100) = {ho['r_at_1_pct']:.2f}%",
        "",
        "## N4-Fixed-Val Comparison (1,203 tubes)",
        "",
        "| Scorer | Hard-Neg Acc (%) | V->T R@1 (chunks of 100, %) | Sum |",
        "|---|---:|---:|---:|",
        f"| Zero-shot CLIP (`tight_raw @ W_vis.T` vs `text_embeds`) | {zs['hardneg_acc_pct']:.2f} | {zs['r_at_1_pct']:.2f} | {zs['sum_score']:.4f} |",
        f"| Self-trained `GroundingScorer` | {tr['hardneg_acc_pct']:.2f} | {tr['r_at_1_pct']:.2f} | {tr['sum_score']:.4f} |",
        "",
        "## Pretrained Infrastructure Provenance",
        "",
        (
            f"- Text encoder: `{report['provenance']['clip_text_encoder']['name']}` "
            f"(rev `{report['provenance']['clip_text_encoder']['revision'][:12]}`, "
            f"{report['provenance']['clip_text_encoder']['license']})"
        ),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "output/pt_n4_v5/models")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "output/pt_n4_v6/scorer")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdout-frac", type=float, default=0.1)
    ap.add_argument("--max-train", type=int, default=0, help="Cap train samples (0 = all; for smoke tests)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.monotonic()

    meta = json.loads((args.data_dir / "n4_v5_packed_meta.json").read_text(encoding="utf-8"))
    with np.load(args.data_dir / "n4_v5_packed_cache.npz", allow_pickle=False) as d:
        tr_t = d["tr_t"].astype(np.float32)
        tr_p = d["tr_p"].astype(np.float32)
        tr_co = d["tr_co"].astype(np.float32)
        ns_tight_mean = d["ns_tight_mean"].astype(np.float32)
        ns_tight_std = d["ns_tight_std"].astype(np.float32)
    tr_caps: list[str] = list(meta["tr_caps"])

    if args.max_train > 0:
        cap = min(args.max_train, len(tr_caps))
        tr_t, tr_p, tr_co, tr_caps = tr_t[:cap], tr_p[:cap], tr_co[:cap], tr_caps[:cap]

    clip_dtype = torch.float16 if device == "cuda" else torch.float32
    text_encoder = FrozenClipTextEncoder.from_pretrained(device=device, dtype=clip_dtype, verify=True)
    prov_record = text_encoder.describe()

    pos_emb, neg_emb = load_or_build_text_cache(
        args.out_dir / "text_emb_cache.npz", tr_caps, args.seed, text_encoder
    )

    n_total = len(tr_caps)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_total)
    n_hold = max(1, round(n_total * args.holdout_frac))
    hold_idx, train_idx = perm[:n_hold], perm[n_hold:]
    log(f"Split train={len(train_idx)} holdout={len(hold_idx)} (device={device})")

    scorer = GroundingScorer().to(device)
    init_params = {k: v.detach().float().clone().cpu() for k, v in scorer.named_parameters()}
    param_count = sum(p.numel() for p in scorer.parameters())

    opt = torch.optim.AdamW(scorer.parameters(), lr=args.lr, weight_decay=0.05)
    steps_per_epoch = max(1, (len(train_idx) + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * steps_per_epoch))
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    best_sum = -1.0
    best_epoch = 0
    best_holdout: dict[str, float] = {}
    best_state: dict[str, torch.Tensor] = {}
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        scorer.train()
        order = rng.permutation(train_idx)
        losses: list[float] = []
        for s in range(0, len(order), args.batch_size):
            b_idx = order[s : s + args.batch_size]
            neg_pick = rng.integers(0, 2, size=len(b_idx))
            xt = torch.from_numpy(np.ascontiguousarray(tr_t[b_idx])).to(device)
            xp = torch.from_numpy(np.ascontiguousarray(tr_p[b_idx])).to(device)
            xco = torch.from_numpy(np.ascontiguousarray(tr_co[b_idx])).to(device)
            pe = torch.from_numpy(np.ascontiguousarray(pos_emb[b_idx])).to(device)
            ne = torch.from_numpy(np.ascontiguousarray(neg_emb[b_idx, neg_pick])).to(device)

            opt.zero_grad(set_to_none=True)
            ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
            with ctx:
                v = scorer.embed_visual(xt, xp, xco)
                tp = scorer.embed_text(pe)
                tn = scorer.embed_text(ne)
                loss = grounding_loss(scorer, v, tp, tn)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.item()))

        hv, hp, hn = encode_scorer_embeddings(
            scorer, tr_t[hold_idx], tr_p[hold_idx], tr_co[hold_idx], pos_emb[hold_idx], neg_emb[hold_idx], device
        )
        hm = eval_metrics_from_embeddings(hv, hp, hn, chunk_size=100, seed=args.seed + 17)
        mean_loss = float(np.mean(losses))
        history.append({"epoch": epoch, "train_loss": round(mean_loss, 4), **hm})
        if hm["sum_score"] > best_sum:
            best_sum = hm["sum_score"]
            best_epoch = epoch
            best_holdout = hm
            best_state = {k: v.detach().cpu().clone() for k, v in scorer.state_dict().items()}
        log(
            f"Epoch {epoch:02d}/{args.epochs} loss={mean_loss:.4f} "
            f"holdout hardneg={hm['hardneg_acc_pct']:.2f}% R@1={hm['r_at_1_pct']:.2f}% "
            f"(best ep={best_epoch} sum={best_sum:.4f})"
        )

    scorer.load_state_dict(best_state)
    delta_w = weight_delta_l2(init_params, best_state)

    # Evaluate on N4-Fixed-Val (never Locked-Test)
    va = load_split("va")
    va_rng = np.random.default_rng(args.seed + 1000)
    va_neg_a = [make_hallucination_negative(c, va_rng) for c in va["caps"]]
    va_neg_b = [make_hallucination_negative(c, va_rng) for c in va["caps"]]
    va_pos_emb = text_encoder.encode(va["caps"], batch_size=256).numpy().astype(np.float32)
    va_neg_emb = np.stack(
        [
            text_encoder.encode(va_neg_a, batch_size=256).numpy().astype(np.float32),
            text_encoder.encode(va_neg_b, batch_size=256).numpy().astype(np.float32),
        ],
        axis=1,
    )

    va_v, va_tp, va_tn = encode_scorer_embeddings(
        scorer, va["t"], va["p"], va["co"], va_pos_emb, va_neg_emb, device
    )
    val_trained = eval_metrics_from_embeddings(va_v, va_tp, va_tn, chunk_size=100, seed=args.seed + 99)

    # Zero-shot CLIP score: de-normalised mean-over-T tight @ visual_projection.T vs CLIP text_embeds
    w_vis = load_clip_visual_projection(device="cpu")
    va_t_denorm = va["t"].astype(np.float32) * ns_tight_std + ns_tight_mean
    va_img = F.normalize(torch.from_numpy(va_t_denorm.mean(axis=1)) @ w_vis.T, p=2, dim=-1)
    va_txt_p = F.normalize(torch.from_numpy(va_pos_emb), p=2, dim=-1)
    va_txt_n = F.normalize(torch.from_numpy(va_neg_emb), p=2, dim=-1)
    val_zeroshot = eval_metrics_from_embeddings(va_img, va_txt_p, va_txt_n, chunk_size=100, seed=args.seed + 99)

    log(
        f"[Fixed-Val] Zero-shot CLIP: hardneg={val_zeroshot['hardneg_acc_pct']:.2f}% "
        f"R@1={val_zeroshot['r_at_1_pct']:.2f}% | "
        f"Trained scorer: hardneg={val_trained['hardneg_acc_pct']:.2f}% "
        f"R@1={val_trained['r_at_1_pct']:.2f}% | ||dW||_2={delta_w:.4f} params={param_count:,}"
    )

    report: dict[str, Any] = {
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "holdout_frac": args.holdout_frac,
        "n_train": len(train_idx),
        "n_holdout": len(hold_idx),
        "n_fixed_val": len(va["caps"]),
        "param_count": param_count,
        "weight_delta_l2": round(delta_w, 6),
        "best_epoch": best_epoch,
        "best_holdout": best_holdout,
        "fixed_val": {
            "trained_scorer": val_trained,
            "zero_shot_clip": val_zeroshot,
        },
        "provenance": {"clip_text_encoder": prov_record},
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "history": history,
    }

    ckpt_path = args.out_dir / "grounding_scorer.pt"
    torch.save(
        {
            "config": scorer.config_dict(),
            "state_dict": best_state,
            "metrics": {
                "best_epoch": best_epoch,
                "best_holdout": best_holdout,
                "fixed_val": report["fixed_val"],
                "weight_delta_l2": report["weight_delta_l2"],
                "param_count": param_count,
            },
            "provenance": report["provenance"],
        },
        ckpt_path,
    )
    (args.out_dir / "GROUNDING_SCORER_REPORT.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_markdown_report(args.out_dir / "GROUNDING_SCORER_REPORT.md", report)
    log(f"Saved checkpoint & report -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
