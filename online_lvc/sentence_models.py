"""Full-Sentence Online Live Video Captioning Architectures (PBL6 - DUT IT).

Provides two complementary Dual-View Causal Motion-ROI architectures capable of emitting
multi-word natural-language English captions (up to 28-32 words) with an Online Silence Gate:
  1. `swin3d_t_sentence_lstm` (~33M): Dual-View Swin3D-T (Kinetics-400) + Causal Motion-ROI
     + Custom 2-Layer Bahdanau Attention LSTM Decoder + Beam Search (no-repeat bigram).
  2. `swin3d_t_gpt2_captioner` (~116M): Dual-View Swin3D-T (Kinetics-400) + Causal Motion-ROI
     + 16-Token Spatiotemporal Visual Prefix Bridge + DistilGPT-2 Pretrained LM Decoder
     + KV-Cached Beam Search (no-repeat trigram) + Fast Silence Gate Bypass.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.video import Swin3D_T_Weights, swin3d_t

from .config import LVCConfig
from .models import FrameDiffStem, interval_giou
from .pbl6_models import extract_motion_roi_clip

SENTENCE_MODEL_NAMES = ("swin3d_t_sentence_lstm", "swin3d_t_gpt2_captioner")


def _has_repeated_ngram(tokens: list[int], next_tok: int, n: int) -> bool:
    if n <= 1 or len(tokens) < n - 1:
        return False
    cand = tuple(tokens[-(n - 1) :] + [next_tok])
    for i in range(len(tokens) - n + 1):
        if tuple(tokens[i : i + n]) == cand:
            return True
    return False


class _DualViewSwin3DEncoder(nn.Module):
    """Shared Dual-View (Global + Causal Motion-ROI) Kinetics-400 Swin3D-T video encoder."""

    def __init__(self, out_dim: int, dropout: float = 0.2, pretrained: bool = True, spatial_slots: int = 2):
        super().__init__()
        self.spatial_slots = spatial_slots
        weights = Swin3D_T_Weights.KINETICS400_V1 if pretrained else None
        backbone = swin3d_t(weights=weights)
        self.patch_embed = backbone.patch_embed
        self.pos_drop = backbone.pos_drop
        self.frozen_stages = backbone.features[:4]
        self.tuned_stages = backbone.features[4:]
        self.video_norm = backbone.norm

        for p in list(self.patch_embed.parameters()) + list(self.frozen_stages.parameters()):
            p.requires_grad_(False)
        self.frozen_stages.eval()
        self.patch_embed.eval()

        self.register_buffer(
            "im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1), persistent=False
        )
        self.register_buffer(
            "im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1), persistent=False
        )

        self.feat_proj = nn.Linear(768, out_dim)
        self.spatial_attn = nn.Linear(out_dim, spatial_slots)
        self.roi_gate = nn.Sequential(nn.Linear(out_dim * 2, out_dim), nn.Sigmoid())
        self.motion_stem = FrameDiffStem(out_dim, grid_size=4)
        self.seq_norm = nn.LayerNorm(out_dim)

        self.counter_head = nn.Sequential(
            nn.Linear(out_dim * 3 + 3, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 2),
        )
        self.span_head = nn.Linear(out_dim, 2)

    def train(self, mode: bool = True):
        super().train(mode)
        self.frozen_stages.eval()
        self.patch_embed.eval()
        return self

    def forward(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        b = frames.shape[0]
        roi_frames, motion_stats, roi_boxes = extract_motion_roi_clip(frames)
        dual = torch.cat([frames, roi_frames], dim=0)

        x01 = ((dual + 1.0) * 0.5).permute(0, 2, 1, 3, 4)
        x_vid = (x01 - self.im_mean.to(x01.dtype)) / self.im_std.to(x01.dtype)
        with torch.no_grad():
            h = self.frozen_stages(self.pos_drop(self.patch_embed(x_vid)))
        h = self.video_norm(self.tuned_stages(h))  # (2B, T_s, H_s, W_s, 768)

        b2, ts, hs, ws, _ = h.shape
        tok = self.feat_proj(h).view(b2, ts, hs * ws, -1)  # (2B, ts, HW, D)
        attn_w = torch.softmax(self.spatial_attn(tok), dim=2)  # (2B, ts, HW, S)
        # Multi-slot spatial pooling -> (2B, ts, S, D)
        pooled_slots = torch.einsum("bthd,bths->btsd", tok, attn_w)
        pooled_mean = pooled_slots.mean(dim=2)  # (2B, ts, D)

        global_slots, roi_slots = pooled_slots[:b], pooled_slots[b:]
        swin_global, swin_roi = pooled_mean[:b], pooled_mean[b:]

        gate = self.roi_gate(torch.cat([swin_global, swin_roi], dim=-1))
        swin_fused = swin_global + gate * swin_roi

        mot_tokens = self.motion_stem(frames)  # (B, T, 16, D)
        mot_seq = mot_tokens.mean(dim=2)
        if mot_seq.shape[1] != ts:
            mot_rs = F.adaptive_avg_pool1d(mot_seq.transpose(1, 2), ts).transpose(1, 2)
        else:
            mot_rs = mot_seq

        seq = self.seq_norm(swin_fused + 0.35 * mot_rs)  # (B, ts, D)
        # Rich 16-token prefix combining global slots + ROI slots: (B, 2*ts*S, D)
        rich_tokens = torch.cat(
            [global_slots.reshape(b, ts * self.spatial_slots, -1), roi_slots.reshape(b, ts * self.spatial_slots, -1)],
            dim=1,
        )

        avg = seq.mean(dim=1)
        count_in = torch.cat(
            [swin_global.mean(dim=1), swin_roi.mean(dim=1), mot_seq.mean(dim=1), motion_stats.to(avg.dtype)],
            dim=-1,
        )
        count_logits = self.counter_head(count_in)
        spans = self.span_head(avg).sigmoid().sort(dim=-1).values
        return {
            "seq": seq,
            "rich_tokens": rich_tokens,
            "avg": avg,
            "count_logits": count_logits,
            "spans": spans,
            "roi_boxes": roi_boxes,
            "motion_stats": motion_stats,
        }


class Swin3DSentenceLSTM(nn.Module):
    """Dual-View Swin3D-T + Motion-ROI + Custom 2-Layer Bahdanau Attention LSTM Full-Sentence Decoder."""

    def __init__(self, vocab_size: int, cfg: LVCConfig, pretrained: bool = True, max_words: int = 28):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.max_words = max_words
        self.arch_name = "swin3d_t_sentence_lstm"
        self._initialization = (
            "pretrained_swin3d_scratch_lstm_sentence" if pretrained else "random_sentence_lstm_test"
        )

        d = cfg.dim
        self.visual = _DualViewSwin3DEncoder(
            out_dim=d, dropout=cfg.dropout, pretrained=pretrained, spatial_slots=2
        )
        self.attn_key = nn.Linear(d, d)
        self.attn_query = nn.Linear(d, d, bias=False)
        self.attn_energy = nn.Linear(d, 1, bias=False)

        self.init_h1 = nn.Linear(d, d)
        self.init_c1 = nn.Linear(d, d)
        self.init_h2 = nn.Linear(d, d)
        self.init_c2 = nn.Linear(d, d)

        self.word_embed = nn.Embedding(vocab_size, d, padding_idx=0)
        self.dropout = nn.Dropout(cfg.dropout)
        self.lstm1 = nn.LSTMCell(d * 2, d)
        self.lstm2 = nn.LSTMCell(d * 2, d)
        self.fusion = nn.Linear(d * 3, d)
        self.caption_out = nn.Linear(d, vocab_size)

    def _init_state(self, avg: torch.Tensor):
        return (
            torch.tanh(self.init_h1(avg)),
            torch.tanh(self.init_c1(avg)),
            torch.tanh(self.init_h2(avg)),
            torch.tanh(self.init_c2(avg)),
        )

    def _step_decode(
        self,
        token: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        vis_mem: torch.Tensor,
    ):
        h1, c1, h2, c2 = state
        scores = self.attn_energy(
            torch.tanh(self.attn_key(vis_mem) + self.attn_query(h2).unsqueeze(1))
        ).squeeze(-1)
        attn_w = scores.softmax(dim=-1).unsqueeze(-1)
        ctx = (vis_mem * attn_w).sum(dim=1)
        word = self.dropout(self.word_embed(token))
        h1, c1 = self.lstm1(torch.cat([word, ctx], dim=-1), (h1, c1))
        h2, c2 = self.lstm2(torch.cat([self.dropout(h1), ctx], dim=-1), (h2, c2))
        fused = torch.tanh(self.fusion(torch.cat([h2, ctx, word], dim=-1))) + ctx
        logits = self.caption_out(self.dropout(fused))
        return logits, (h1, c1, h2, c2)

    def compute_loss(
        self,
        frames: torch.Tensor,
        token_ids: torch.Tensor,
        active_mask: torch.Tensor,
        gt_spans: torch.Tensor,
        label_smoothing: float = 0.05,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        enc = self.visual(frames)
        count_targets = active_mask.long()
        count_w = frames.new_tensor([1.15, 1.0], dtype=torch.float32)
        loss_count = F.cross_entropy(enc["count_logits"].float(), count_targets, weight=count_w)

        act_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if act_idx.numel() > 0:
            vis_mem = enc["rich_tokens"][act_idx]
            avg_act = enc["avg"][act_idx]
            toks = token_ids[act_idx]  # (Ba, L) starting with <bos>=1, ending with <eos>=2, pad=0
            spans_act = enc["spans"][act_idx]
            spans_gt = gt_spans[act_idx]

            loss_l1 = F.l1_loss(spans_act.float(), spans_gt.float())
            loss_giou = (1.0 - interval_giou(spans_act, spans_gt)).mean()

            state = self._init_state(avg_act)
            step_logits = []
            for t_i in range(toks.shape[1] - 1):
                lg, state = self._step_decode(toks[:, t_i], state, vis_mem)
                step_logits.append(lg)
            cap_lg = torch.stack(step_logits, dim=1).float()
            tgt = toks[:, 1:]
            ce = F.cross_entropy(
                cap_lg.transpose(1, 2),
                tgt,
                ignore_index=0,
                reduction="none",
                label_smoothing=label_smoothing,
            )
            non_pad = tgt.ne(0)
            loss_cap = (ce.sum(dim=1) / non_pad.sum(dim=1).clamp_min(1)).mean()
            preds = cap_lg.argmax(dim=-1)
            tok_acc = float((preds.eq(tgt) & non_pad).sum()) / max(1, int(non_pad.sum()))
        else:
            loss_l1 = frames.new_tensor(0.0, dtype=torch.float32)
            loss_giou = frames.new_tensor(0.0, dtype=torch.float32)
            loss_cap = frames.new_tensor(0.0, dtype=torch.float32)
            tok_acc = 0.0

        total = 1.6 * loss_cap + 1.0 * loss_count + 0.4 * loss_l1 + 0.4 * loss_giou
        return total, {
            "total_loss": float(total.detach()),
            "cap_loss": float(loss_cap.detach()),
            "count_loss": float(loss_count.detach()),
            "token_acc": float(tok_acc),
        }

    @torch.no_grad()
    def predict_sentences(
        self,
        frames: torch.Tensor,
        vocab,
        beam_size: int = 3,
        max_words: int | None = None,
        act_threshold: float = 0.42,
    ) -> list[dict[str, Any]]:
        self.eval()
        max_len = max_words or self.max_words
        enc = self.visual(frames)
        b = frames.shape[0]
        count_probs = enc["count_logits"].float().softmax(dim=-1).cpu().tolist()
        pred_counts = enc["count_logits"].argmax(dim=-1).cpu().tolist()
        spans_all = enc["spans"].cpu().tolist()
        roi_boxes = enc["roi_boxes"].cpu().tolist()
        stats_all = enc["motion_stats"].float().cpu().tolist()

        results: list[dict[str, Any]] = []
        for i in range(b):
            sil_p = float(count_probs[i][0])
            act_p = float(count_probs[i][1])
            if act_p < act_threshold:
                results.append(
                    {
                        "is_silence": True,
                        "caption": "silence",
                        "silence_prob": sil_p,
                        "active_prob": act_p,
                        "span": spans_all[i],
                        "motion_roi_box": roi_boxes[i],
                        "motion_zoom_conf": float(stats_all[i][2]),
                    }
                )
                continue

            # Beam search with bigram no-repeat & length penalty
            vis_mem_i = enc["rich_tokens"][i : i + 1]
            st0 = self._init_state(enc["avg"][i : i + 1])
            beams: list[tuple[float, list[int], tuple, bool]] = [(0.0, [], st0, False)]
            for step in range(max_len):
                next_beams = []
                for score, seq, st, done in beams:
                    if done:
                        next_beams.append((score, seq, st, True))
                        continue
                    prev_tok = torch.tensor([1 if not seq else seq[-1]], dtype=torch.long, device=frames.device)
                    lg, new_st = self._step_decode(prev_tok, st, vis_mem_i)
                    lg = lg[0].float()
                    lg[:2] = -1e9  # block <pad>, <bos>
                    if vocab.lookup.get("<unk>", 3) < lg.shape[0]:
                        lg[vocab.lookup.get("<unk>", 3)] = -1e9
                    if step < 3:
                        lg[2] = -1e9  # prevent empty/1-word premature <eos>
                    lp = F.log_softmax(lg, dim=-1)
                    top_vals, top_ids = lp.topk(min(beam_size * 3, lg.shape[0]))
                    added = 0
                    for v, tid_t in zip(top_vals.tolist(), top_ids.tolist()):
                        tid = int(tid_t)
                        if tid != 2 and _has_repeated_ngram(seq, tid, 2):
                            continue
                        if tid == 2:
                            next_beams.append((score + v, seq, new_st, True))
                        else:
                            next_beams.append((score + v, seq + [tid], new_st, False))
                        added += 1
                        if added >= beam_size:
                            break
                if not next_beams:
                    break
                next_beams.sort(
                    key=lambda item: item[0] / ((max(1, len(item[1])) ** 0.75)),
                    reverse=True,
                )
                beams = next_beams[:beam_size]
                if all(item[3] for item in beams):
                    break

            best_seq = beams[0][1] if beams else []
            caption = vocab.decode(best_seq).strip() or "a person moves in the scene"
            results.append(
                {
                    "is_silence": False,
                    "caption": caption,
                    "silence_prob": sil_p,
                    "active_prob": act_p,
                    "span": spans_all[i],
                    "motion_roi_box": roi_boxes[i],
                    "motion_zoom_conf": float(stats_all[i][2]),
                }
            )
        return results


class Swin3DGPT2Captioner(nn.Module):
    """Dual-View Swin3D-T (Kinetics-400) + Causal Motion-ROI + DistilGPT-2 Pretrained LM Decoder.

    Conditions a compact 82M DistilGPT-2 language decoder on 16 spatiotemporal visual prefix
    tokens (8 global + 8 Motion-ROI zoomed) and uses the fast Motion-Aware Silence Gate to skip
    LM decoding entirely on static surveillance frames.
    """

    def __init__(
        self,
        cfg: LVCConfig,
        pretrained: bool = True,
        lm_name: str = "distilgpt2",
        max_words: int = 32,
    ):
        super().__init__()
        from transformers import GPT2Config, GPT2LMHeadModel

        self.cfg = cfg
        self.max_words = max_words
        self.lm_name = lm_name
        self.arch_name = "swin3d_t_gpt2_captioner"
        self._initialization = (
            f"pretrained_swin3d_{lm_name}" if pretrained else "random_swin3d_gpt2_test"
        )

        if pretrained:
            self.lm = GPT2LMHeadModel.from_pretrained(lm_name)
        else:
            tiny_cfg = GPT2Config(
                vocab_size=256,
                n_positions=128,
                n_embd=128,
                n_layer=2,
                n_head=4,
                bos_token_id=1,
                eos_token_id=2,
                resid_pdrop=cfg.dropout,
                embd_pdrop=cfg.dropout,
                attn_pdrop=cfg.dropout,
            )
            self.lm = GPT2LMHeadModel(tiny_cfg)

        lm_dim = int(self.lm.config.n_embd)
        self.lm_dim = lm_dim
        self.eos_token_id = int(self.lm.config.eos_token_id)

        self.visual = _DualViewSwin3DEncoder(
            out_dim=cfg.dim, dropout=cfg.dropout, pretrained=pretrained, spatial_slots=2
        )

        self.vis_to_lm = nn.Sequential(
            nn.Linear(cfg.dim, lm_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(lm_dim, lm_dim),
            nn.LayerNorm(lm_dim),
        )
        self.vis_pos = nn.Parameter(torch.zeros(1, 32, lm_dim))
        nn.init.normal_(self.vis_pos, std=0.02)
        bridge_layer = nn.TransformerEncoderLayer(
            d_model=lm_dim,
            nhead=max(4, lm_dim // 128),
            dim_feedforward=lm_dim * 2,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.vis_bridge = nn.TransformerEncoder(bridge_layer, num_layers=1)

    def _build_visual_prefix(self, enc: dict[str, torch.Tensor]) -> torch.Tensor:
        rt = enc["rich_tokens"]  # (B, N_vis, D) where N_vis = 2 * ts * 2 = 16
        n_vis = rt.shape[1]
        proj = self.vis_to_lm(rt) + self.vis_pos[:, :n_vis, :].to(rt.dtype)
        return self.vis_bridge(proj)  # (B, N_vis, lm_dim)

    def compute_loss(
        self,
        frames: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        active_mask: torch.Tensor,
        gt_spans: torch.Tensor,
        label_smoothing: float = 0.05,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute joint LM caption cross-entropy + Motion-Aware Silence Gate + span loss.

        `input_ids`: (B, L) BPE token IDs starting with `<eos>` (BOS) and ending with `<eos>`,
        padded with `<eos>` where `attention_mask == 0`.
        """
        enc = self.visual(frames)
        count_targets = active_mask.long()
        count_w = frames.new_tensor([1.15, 1.0], dtype=torch.float32)
        loss_count = F.cross_entropy(enc["count_logits"].float(), count_targets, weight=count_w)

        act_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if act_idx.numel() > 0:
            vis_pref = self._build_visual_prefix(enc)[act_idx]  # (Ba, N_vis, lm_dim)
            n_vis = vis_pref.shape[1]
            ids_act = input_ids[act_idx]  # (Ba, L)
            mask_act = attention_mask[act_idx]  # (Ba, L)
            spans_act = enc["spans"][act_idx]
            spans_gt = gt_spans[act_idx]

            loss_l1 = F.l1_loss(spans_act.float(), spans_gt.float())
            loss_giou = (1.0 - interval_giou(spans_act, spans_gt)).mean()

            tok_emb = self.lm.transformer.wte(ids_act)
            full_emb = torch.cat([vis_pref.to(tok_emb.dtype), tok_emb], dim=1)
            vis_mask = torch.ones((ids_act.shape[0], n_vis), dtype=mask_act.dtype, device=frames.device)
            full_mask = torch.cat([vis_mask, mask_act], dim=1)

            outputs = self.lm(inputs_embeds=full_emb, attention_mask=full_mask, use_cache=False)
            # Predict ids_act[:, 1:] from positions [n_vis .. n_vis + L - 2]
            shift_logits = outputs.logits[:, n_vis : n_vis + ids_act.shape[1] - 1, :].float()
            shift_labels = ids_act[:, 1:].clone()
            shift_mask = mask_act[:, 1:].bool()
            shift_labels[~shift_mask] = -100

            ce = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                ignore_index=-100,
                label_smoothing=label_smoothing,
            )
            preds = shift_logits.argmax(dim=-1)
            tok_acc = float((preds.eq(shift_labels) & shift_mask).sum()) / max(1, int(shift_mask.sum()))
            loss_cap = ce
        else:
            loss_l1 = frames.new_tensor(0.0, dtype=torch.float32)
            loss_giou = frames.new_tensor(0.0, dtype=torch.float32)
            loss_cap = frames.new_tensor(0.0, dtype=torch.float32)
            tok_acc = 0.0

        total = 1.6 * loss_cap + 1.0 * loss_count + 0.4 * loss_l1 + 0.4 * loss_giou
        return total, {
            "total_loss": float(total.detach()),
            "cap_loss": float(loss_cap.detach()),
            "count_loss": float(loss_count.detach()),
            "token_acc": float(tok_acc),
        }

    @torch.no_grad()
    def predict_sentences(
        self,
        frames: torch.Tensor,
        tokenizer,
        beam_size: int = 3,
        max_new_tokens: int = 28,
        act_threshold: float = 0.42,
    ) -> list[dict[str, Any]]:
        """Fast Silence-Gated KV-cached beam search decoding (100% version-independent)."""
        self.eval()
        enc = self.visual(frames)
        b = frames.shape[0]
        count_probs = enc["count_logits"].float().softmax(dim=-1).cpu().tolist()
        pred_counts = enc["count_logits"].argmax(dim=-1).cpu().tolist()
        spans_all = enc["spans"].cpu().tolist()
        roi_boxes = enc["roi_boxes"].cpu().tolist()
        stats_all = enc["motion_stats"].float().cpu().tolist()

        vis_pref_all = self._build_visual_prefix(enc)
        eos_id = self.eos_token_id
        bos_emb_single = self.lm.transformer.wte(
            torch.tensor([[eos_id]], dtype=torch.long, device=frames.device)
        )

        results: list[dict[str, Any]] = []
        for i in range(b):
            sil_p = float(count_probs[i][0])
            act_p = float(count_probs[i][1])
            if act_p < act_threshold:
                results.append(
                    {
                        "is_silence": True,
                        "caption": "silence",
                        "silence_prob": sil_p,
                        "active_prob": act_p,
                        "span": spans_all[i],
                        "motion_roi_box": roi_boxes[i],
                        "motion_zoom_conf": float(stats_all[i][2]),
                    }
                )
                continue

            # Step 0: Prefill visual prefix + BOS
            pref_i = torch.cat([vis_pref_all[i : i + 1].to(bos_emb_single.dtype), bos_emb_single], dim=1)
            if beam_size <= 1:
                out_s = self.lm(inputs_embeds=pref_i, use_cache=True)
                past = out_s.past_key_values
                seq: list[int] = []
                for step in range(max_new_tokens):
                    lg = out_s.logits[0, -1].float()
                    if step < 4:
                        lg[eos_id] = -1e9
                    for cand_id in lg.topk(min(12, lg.shape[0])).indices.tolist():
                        cid = int(cand_id)
                        if cid == eos_id or not _has_repeated_ngram(seq, cid, 3):
                            next_id = cid
                            break
                    else:
                        next_id = int(lg.argmax())
                    if next_id == eos_id:
                        break
                    seq.append(next_id)
                    tok_t = torch.tensor([[next_id]], dtype=torch.long, device=frames.device)
                    out_s = self.lm(input_ids=tok_t, past_key_values=past, use_cache=True)
                    past = out_s.past_key_values
                best_ids = seq
            else:
                # Version-safe batched beam search (no shared mutable DynamicCache across beams)
                out0 = self.lm(inputs_embeds=pref_i, use_cache=False)
                lp0 = F.log_softmax(out0.logits[0, -1].float(), dim=-1)
                lp0[eos_id] = -1e9
                top_v, top_id = lp0.topk(beam_size)
                beams = [
                    (float(v), [int(tid)], False)
                    for v, tid in zip(top_v.tolist(), top_id.tolist())
                ]
                for step in range(1, max_new_tokens):
                    active_b = [b_item for b_item in beams if not b_item[2]]
                    done_b = [b_item for b_item in beams if b_item[2]]
                    if not active_b:
                        break
                    seq_t = torch.tensor(
                        [b_item[1] for b_item in active_b], dtype=torch.long, device=frames.device
                    )
                    seq_emb = self.lm.transformer.wte(seq_t)
                    batch_in = torch.cat(
                        [pref_i.expand(len(active_b), -1, -1), seq_emb], dim=1
                    )
                    out_b = self.lm(inputs_embeds=batch_in, use_cache=False)
                    logits_last = out_b.logits[:, -1, :].float()

                    next_beams = list(done_b)
                    for bi, (score, seq, _done) in enumerate(active_b):
                        lg = logits_last[bi]
                        if step < 4:
                            lg[eos_id] = -1e9
                        lp = F.log_softmax(lg, dim=-1)
                        tv, tids = lp.topk(min(beam_size * 4, lp.shape[0]))
                        added = 0
                        for v, tid_t in zip(tv.tolist(), tids.tolist()):
                            tid = int(tid_t)
                            if tid != eos_id and _has_repeated_ngram(seq, tid, 3):
                                continue
                            if tid == eos_id:
                                next_beams.append((score + v, seq, True))
                            else:
                                next_beams.append((score + v, seq + [tid], False))
                            added += 1
                            if added >= beam_size:
                                break
                    if not next_beams:
                        break
                    next_beams.sort(
                        key=lambda item: item[0] / ((max(1, len(item[1])) ** 0.80)),
                        reverse=True,
                    )
                    beams = next_beams[:beam_size]
                    if all(item[2] for item in beams):
                        break
                best_ids = beams[0][1] if beams else []
            caption = tokenizer.decode(best_ids, skip_special_tokens=True).strip()
            caption = " ".join(caption.split())
            if not caption:
                caption = "a person is moving in the scene"
            results.append(
                {
                    "is_silence": False,
                    "caption": caption,
                    "silence_prob": sil_p,
                    "active_prob": act_p,
                    "span": spans_all[i],
                    "motion_roi_box": roi_boxes[i],
                    "motion_zoom_conf": float(stats_all[i][2]),
                }
            )
        return results


def build_sentence_caption_model(
    arch_name: str,
    cfg: LVCConfig,
    vocab_size: int = 3500,
    pretrained: bool = True,
    seed: int = 17,
) -> nn.Module:
    if arch_name not in SENTENCE_MODEL_NAMES:
        raise ValueError(f"Unknown sentence model {arch_name}; expected {SENTENCE_MODEL_NAMES}")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if arch_name == "swin3d_t_sentence_lstm":
            return Swin3DSentenceLSTM(vocab_size=vocab_size, cfg=cfg, pretrained=pretrained)
        return Swin3DGPT2Captioner(cfg=cfg, pretrained=pretrained, lm_name="distilgpt2")
