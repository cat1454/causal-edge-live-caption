"""Run 019 — Semantic-Motion Multi-ROI Online Live Video Captioning Architectures (PBL6 - DUT IT).

Combines CLIP ViT-B/16 image-text semantic representations (aligned with arXiv:2406.14206v2)
with strictly causal inter-frame motion (FrameDiffStem), 2D-NMS Multi-Peak Motion-ROI
(for multi-person scenes without center-of-mass collapse), a 2-layer Causal Temporal
Transformer, OnlineTokenMemory (weighted clustering across streaming segments), and
Visual-Text InfoNCE Contrastive Alignment:

  1. `clip_motion_attn_lstm` (~92M total, ~27M trainable): Ultra-fast edge full-sentence
     captioner (~35-45 ms FP16) with custom 2-Layer Bahdanau Attention LSTM decoder.
  2. `clip_motion_gpt2_captioner` (~175M total, ~109M trainable): Rich open-vocabulary
     captioner (~60-75 ms FP16) pairing 20 semantic+multi-ROI prefix tokens with DistilGPT-2.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .config import LVCConfig
from .models import FrameDiffStem, interval_giou, sinusoidal_encoding, weighted_cluster
from .sentence_models import _has_repeated_ngram

SEMANTIC_MODEL_NAMES = ("clip_motion_attn_lstm", "clip_motion_gpt2_captioner")


def extract_multipeak_motion_roi(
    frames: torch.Tensor,
    max_peaks: int = 2,
    noise_thresh: float = 0.055,
    min_half: float = 0.36,
    max_half: float = 0.68,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Segment-causal 2D-NMS Multi-Peak Motion-ROI extractor for multi-person CCTV scenes.

    Solves the single-ROI center-of-mass failure mode (where 2 people on opposite sides of
    a camera pull a single centroid into empty space) by discovering up to `max_peaks`
    spatially separated motion peaks on a 14x14 grid via 2D suppression, then extracting
    2 high-activity keyframe crops per peak (4 crops total when `max_peaks == 2`).

    Returns:
      - `roi_crops`: (B, 2 * max_peaks, C, H, W) zoomed pixel crops for CLIP ViT
      - `motion_stats`: (B, 4) normalized `[max_e, peak_gap_1, zoom_conf_1, zoom_conf_2]`
      - `roi_boxes`: (B, max_peaks, 4) normalized `[x0, y0, x1, y1]` in `[0, 1]`
      - `causal_m14`: (B, T, 196, 1) strictly causal per-frame motion map (`t=0` is zero)
    """
    b, t, c, h, w = frames.shape
    device = frames.device
    grid_n = 14

    # 1. Strictly causal per-frame inter-frame difference |I_t - I_{t-1}|
    per_frame_diff = torch.zeros((b, t, h, w), device=device, dtype=torch.float32)
    if t > 1:
        per_frame_diff[:, 1:] = (frames[:, 1:] - frames[:, :-1]).abs().float().mean(dim=2)

    non_black = (frames.float().mean(dim=(1, 2)) > -0.92).float()  # (B, H, W)
    per_frame_diff = per_frame_diff * non_black.unsqueeze(1)

    causal_m14 = F.adaptive_avg_pool2d(
        per_frame_diff.reshape(b * t, 1, h, w), (grid_n, grid_n)
    ).view(b, t, grid_n * grid_n, 1)

    # 2. Identify the 2 highest-motion keyframes in the current segment [0..T-1]
    if t >= 3:
        frame_energy = per_frame_diff.mean(dim=(2, 3))  # (B, T)
        frame_energy[:, 0] = -1.0  # t=0 has no prior diff
        top2_idx = frame_energy.topk(2, dim=1).indices.sort(dim=1).values  # (B, 2)
    elif t == 2:
        top2_idx = torch.tensor([[0, 1]], device=device).expand(b, 2)
    else:
        top2_idx = torch.zeros((b, 2), dtype=torch.long, device=device)

    # Gather keyframe tensor: (B, 2, C, H, W)
    gather_idx = top2_idx.view(b, 2, 1, 1, 1).expand(b, 2, c, h, w)
    keyframes = torch.gather(frames, dim=1, index=gather_idx)

    # 3. Aggregate segment motion map on 14x14 grid for 2D-NMS Multi-Peak discovery
    seg_m14 = causal_m14[:, 1:].mean(dim=1).squeeze(-1) if t > 1 else causal_m14[:, 0].squeeze(-1)
    seg_m14_2d = seg_m14.view(b, grid_n, grid_n)
    max_e = seg_m14.amax(dim=-1)
    med_e = seg_m14.median(dim=-1).values

    coords = torch.linspace(-1.0, 1.0, grid_n, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(coords, coords, indexing="ij")  # (14, 14)
    gx_flat = gx.reshape(1, -1)
    gy_flat = gy.reshape(1, -1)

    remaining = seg_m14_2d.clone()
    boxes_list: list[torch.Tensor] = []
    crops_list: list[torch.Tensor] = []
    confs_list: list[torch.Tensor] = []
    peak1_gap = torch.zeros((b,), device=device, dtype=torch.float32)

    lin_h = torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
    lin_w = torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)

    prev_cx = torch.zeros((b,), device=device, dtype=torch.float32)
    prev_cy = torch.zeros((b,), device=device, dtype=torch.float32)
    prev_half = torch.full((b,), 0.55, device=device, dtype=torch.float32)

    for p_idx in range(max_peaks):
        rem_flat = remaining.view(b, -1)
        p_max, p_argmax = rem_flat.max(dim=-1)
        p_gap = (p_max - med_e).clamp_min(0.0)
        if p_idx == 0:
            peak1_gap = p_gap
        z_conf = torch.sigmoid(18.0 * (p_gap - noise_thresh))
        confs_list.append(z_conf)

        py_cell = (p_argmax // grid_n).float()
        px_cell = (p_argmax % grid_n).float()
        px_norm = -1.0 + 2.0 * px_cell / float(grid_n - 1)
        py_norm = -1.0 + 2.0 * py_cell / float(grid_n - 1)

        # Compute local Gaussian-windowed centroid & spread around this peak ONLY
        dist2 = (gx_flat - px_norm.unsqueeze(-1)) ** 2 + (gy_flat - py_norm.unsqueeze(-1)) ** 2
        local_win = torch.exp(-dist2 / (2.0 * 0.42 * 0.42))
        local_scores = (rem_flat - med_e.unsqueeze(-1)).clamp_min(0.0) * local_win
        local_probs = torch.softmax(18.0 * local_scores, dim=-1)

        cx_loc = (local_probs * gx_flat).sum(dim=-1)
        cy_loc = (local_probs * gy_flat).sum(dim=-1)
        sx = ((local_probs * (gx_flat - cx_loc.unsqueeze(-1)) ** 2).sum(dim=-1).clamp_min(1e-4)).sqrt()
        sy = ((local_probs * (gy_flat - cy_loc.unsqueeze(-1)) ** 2).sum(dim=-1).clamp_min(1e-4)).sqrt()
        half_loc = torch.maximum(2.1 * sx, 2.1 * sy).clamp(min_half, max_half)

        if p_idx == 0:
            cx = cx_loc * z_conf
            cy = cy_loc * z_conf
            half = half_loc * z_conf + (1.0 - z_conf) * 1.0
            prev_cx, prev_cy, prev_half = cx, cy, half
        else:
            # If Peak #2 is real (second moving person/cluster), crop Peak #2 cleanly;
            # otherwise fall back to a tighter close-up around Peak #1 for fine object detail!
            tight_half = (prev_half * 0.72).clamp(0.28, 0.56)
            use_p2 = (z_conf > 0.35).float()
            cx = use_p2 * cx_loc + (1.0 - use_p2) * prev_cx
            cy = use_p2 * cy_loc + (1.0 - use_p2) * prev_cy
            half = use_p2 * half_loc + (1.0 - use_p2) * tight_half

        cx = torch.minimum(torch.maximum(cx, -1.0 + half), 1.0 - half)
        cy = torch.minimum(torch.maximum(cy, -1.0 + half), 1.0 - half)

        rx = cx.view(b, 1, 1) + half.view(b, 1, 1) * lin_w.view(1, 1, w)
        ry = cy.view(b, 1, 1) + half.view(b, 1, 1) * lin_h.view(1, h, 1)
        grid = torch.stack([rx.expand(b, h, w), ry.expand(b, h, w)], dim=-1)
        grid_b2 = grid.unsqueeze(1).expand(b, 2, h, w, 2).reshape(b * 2, h, w, 2)
        warped = F.grid_sample(
            keyframes.reshape(b * 2, c, h, w).float(),
            grid_b2,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        ).to(frames.dtype).view(b, 2, c, h, w)
        crops_list.append(warped)

        x0 = ((cx - half) * 0.5 + 0.5).clamp(0.0, 1.0)
        y0 = ((cy - half) * 0.5 + 0.5).clamp(0.0, 1.0)
        x1 = ((cx + half) * 0.5 + 0.5).clamp(0.0, 1.0)
        y1 = ((cy + half) * 0.5 + 0.5).clamp(0.0, 1.0)
        boxes_list.append(torch.stack([x0, y0, x1, y1], dim=-1))

        # 2D Spatial NMS suppression (radius = 3.0 cells on 14x14) before discovering Peak #2
        cell_y = torch.arange(grid_n, device=device, dtype=torch.float32).view(1, grid_n, 1)
        cell_x = torch.arange(grid_n, device=device, dtype=torch.float32).view(1, 1, grid_n)
        d2_cell = (cell_y - py_cell.view(b, 1, 1)) ** 2 + (cell_x - px_cell.view(b, 1, 1)) ** 2
        suppress_mask = d2_cell <= (3.2 * 3.2)
        remaining = remaining.masked_fill(suppress_mask, 0.0)

    roi_crops = torch.cat(crops_list, dim=1)  # (B, 2*max_peaks, C, H, W)
    roi_boxes = torch.stack(boxes_list, dim=1)  # (B, max_peaks, 4)
    z1 = confs_list[0]
    z2 = confs_list[1] if len(confs_list) > 1 else torch.zeros_like(z1)
    motion_stats = torch.stack(
        [max_e.clamp(0.0, 2.0), peak1_gap.clamp(0.0, 2.0), z1, z2], dim=-1
    ).to(frames.dtype)
    return roi_crops, motion_stats, roi_boxes, causal_m14


def compute_infonce_loss(
    vis_emb: torch.Tensor,
    txt_emb: torch.Tensor,
    logit_scale: torch.Tensor,
) -> torch.Tensor:
    """Symmetric Visual-Text Contrastive Loss (InfoNCE) to prevent caption mode collapse."""
    if vis_emb.shape[0] < 2:
        return vis_emb.new_tensor(0.0, dtype=torch.float32)
    v = F.normalize(vis_emb.float(), dim=-1)
    t = F.normalize(txt_emb.float(), dim=-1)
    scale = logit_scale.float().exp().clamp(1.0, 30.0)
    logits = scale * (v @ t.t())
    labels = torch.arange(logits.shape[0], device=logits.device, dtype=torch.long)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


class _SemanticMotionMultiROIEncoder(nn.Module):
    """CLIP ViT-B/16 + Motion-Weighted 14x14 Spatial Tokens + Multi-Peak ROI + Causal Temporal + OnlineTokenMemory."""

    def __init__(
        self,
        out_dim: int = 384,
        dropout: float = 0.2,
        pretrained: bool = True,
        clip_name: str = "openai/clip-vit-base-patch16",
        unfreeze_top_layers: int = 3,
        memory_capacity: int = 12,
    ):
        super().__init__()
        from transformers import CLIPVisionConfig, CLIPVisionModel

        self.out_dim = out_dim
        self.clip_name = clip_name
        self.memory_capacity = memory_capacity
        self.pretrained = pretrained

        if pretrained:
            self.vision_model = CLIPVisionModel.from_pretrained(clip_name)
        else:
            tiny_cfg = CLIPVisionConfig(
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=4,
                image_size=224,
                patch_size=32,
            )
            self.vision_model = CLIPVisionModel(tiny_cfg)

        vis_dim = int(self.vision_model.config.hidden_size)
        self.vis_dim = vis_dim
        _core, _layers = self._find_clip_layers()
        self.n_layers = len(_layers)
        self.freeze_until = max(0, self.n_layers - unfreeze_top_layers) if pretrained else 0

        # Freeze ALL early CLIP parameters first, then selectively unfreeze top layers + post norm.
        # 100% version-safe across transformers 4.x and 5.x (independent of internal attribute names).
        if self.freeze_until > 0:
            for p in self.vision_model.parameters():
                p.requires_grad_(False)
            for li in range(self.freeze_until, self.n_layers):
                for p in _layers[li].parameters():
                    p.requires_grad_(True)
            for pname, p in self.vision_model.named_parameters():
                if "post_layernorm" in pname or "post_layer_norm" in pname:
                    p.requires_grad_(True)

        self.register_buffer(
            "clip_mean",
            torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "clip_std",
            torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1),
            persistent=False,
        )

        # Projections for Global CLS, Motion-Weighted Dense Patches, and Zoomed Multi-Peak ROIs
        self.global_proj = nn.Sequential(nn.Linear(vis_dim, out_dim), nn.LayerNorm(out_dim))
        self.patch_proj = nn.Sequential(nn.Linear(vis_dim, out_dim), nn.LayerNorm(out_dim))
        self.roi_proj = nn.Sequential(nn.Linear(vis_dim, out_dim), nn.LayerNorm(out_dim))
        self.patch_attn = nn.Linear(out_dim, 1)
        self.roi_type_emb = nn.Parameter(torch.randn(1, 4, out_dim) * 0.02)

        # Strictly causal inter-frame motion CNN (signed Delta I_t + |Delta I_t|)
        self.motion_stem = FrameDiffStem(out_dim, grid_size=4)
        self.seq_fuse = nn.Sequential(
            nn.Linear(out_dim * 3, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

        # 2-Layer Strictly Causal Temporal Self-Attention Transformer (upper-triangular mask)
        temp_layer = nn.TransformerEncoderLayer(
            d_model=out_dim,
            nhead=max(4, out_dim // 64),
            dim_feedforward=out_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.causal_temporal = nn.TransformerEncoder(temp_layer, num_layers=2)
        self.temp_norm = nn.LayerNorm(out_dim)

        # Cross-segment OnlineTokenMemory fusion (arXiv:2406.14206v2 weighted clustering)
        self.mem_attn = nn.MultiheadAttention(out_dim, num_heads=4, dropout=dropout, batch_first=True)
        self.mem_norm = nn.LayerNorm(out_dim)

        # Motion-Aware Multi-Peak Silence Gate & Span Head
        self.counter_head = nn.Sequential(
            nn.Linear(out_dim * 4 + 4, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, 2),
        )
        self.span_head = nn.Linear(out_dim, 2)

        # Contrastive visual summary head + learnable temperature
        self.vis_contrast_proj = nn.Linear(out_dim, out_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))

    def _find_clip_layers(self) -> tuple[nn.Module, nn.ModuleList]:
        """Locate CLIP vision transformer core & encoder layers cleanly on transformers 4.x and 5.x+."""
        for candidate in (
            getattr(self.vision_model, "vision_model", None),
            getattr(self.vision_model, "model", None),
            self.vision_model,
        ):
            if candidate is not None and hasattr(candidate, "encoder") and hasattr(candidate.encoder, "layers"):
                return candidate, candidate.encoder.layers
        for mod in self.vision_model.modules():
            if hasattr(mod, "layers") and isinstance(mod.layers, nn.ModuleList) and len(mod.layers) >= 2:
                return self.vision_model, mod.layers
        raise AttributeError(
            f"Cannot locate encoder layers in {type(self.vision_model).__name__}: "
            f"children={[n for n, _ in self.vision_model.named_children()]}"
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_until > 0:
            core, layers = self._find_clip_layers()
            self.vision_model.eval()
            if mode:
                for li in range(self.freeze_until, self.n_layers):
                    layers[li].train()
                for mod_name in ("post_layernorm", "post_layer_norm"):
                    mod = getattr(core, mod_name, None)
                    if mod is not None:
                        mod.train()
        return self

    def _run_clip_frames(self, x_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Version-safe CLIPVisionModel forward (works on transformers 4.x and 5.x; frozen layers build zero graph)."""
        out = self.vision_model(pixel_values=x_norm)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return h[:, 0, :], h[:, 1:, :]

    def encode_causal_global_stream(
        self,
        frames: torch.Tensor,
        prev_memory: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Strictly causal per-frame global + dense motion-weighted patch + temporal stream."""
        b, t, c, h, w = frames.shape
        device = frames.device

        # Strictly causal per-frame inter-frame difference map
        per_frame_diff = torch.zeros((b, t, h, w), device=device, dtype=torch.float32)
        if t > 1:
            per_frame_diff[:, 1:] = (frames[:, 1:] - frames[:, :-1]).abs().float().mean(dim=2)

        x01 = (frames.reshape(b * t, c, h, w) + 1.0) * 0.5
        x_norm = (x01 - self.clip_mean.to(x01.dtype)) / self.clip_std.to(x01.dtype)
        cls_g, patch_g = self._run_clip_frames(x_norm)

        n_patches = patch_g.shape[1]
        grid_p = int(round(math.sqrt(n_patches)))
        m_patch = F.adaptive_avg_pool2d(
            per_frame_diff.reshape(b * t, 1, h, w), (grid_p, grid_p)
        ).view(b, t, n_patches, 1)

        cls_proj = self.global_proj(cls_g).view(b, t, self.out_dim)
        p_proj = self.patch_proj(patch_g).view(b, t, n_patches, self.out_dim)
        p_scores = self.patch_attn(p_proj) + 2.0 * m_patch.to(p_proj.dtype)
        p_w = torch.softmax(p_scores, dim=2)
        active_patch_seq = (p_proj * p_w).sum(dim=2)  # (B, T, D) strictly causal

        mot_tokens = self.motion_stem(frames)  # (B, T, 16, D) strictly causal
        mot_seq = mot_tokens.mean(dim=2)

        fused = self.seq_fuse(torch.cat([cls_proj, active_patch_seq, mot_seq], dim=-1))
        pos = sinusoidal_encoding(torch.arange(t, device=device), self.out_dim).to(fused.dtype)
        fused = fused + pos.unsqueeze(0)

        # Strictly causal upper-triangular attention mask (frame t NEVER sees > t)
        causal_mask = torch.triu(
            torch.full((t, t), float("-inf"), device=device, dtype=fused.dtype), diagonal=1
        )
        temp_seq = self.temp_norm(fused + self.causal_temporal(fused, mask=causal_mask))

        # Cross-segment OnlineTokenMemory (arXiv:2406.14206v2)
        if prev_memory is not None and prev_memory.shape[1] > 0:
            mem_out, _ = self.mem_attn(temp_seq, prev_memory.to(temp_seq.dtype), prev_memory.to(temp_seq.dtype))
            temp_seq = self.mem_norm(temp_seq + 0.35 * mem_out)

        # Update OnlineTokenMemory via weighted clustering for next streaming segment
        mem_tok_list, mem_w_list = [], []
        cur_w = torch.ones((t,), device=device, dtype=torch.float32)
        for bi in range(b):
            if prev_memory is not None and prev_weights is not None:
                all_t = torch.cat([prev_memory[bi].to(temp_seq.dtype), temp_seq[bi]], dim=0)
                all_w = torch.cat([prev_weights[bi].float() * 0.85, cur_w], dim=0)
            else:
                all_t = temp_seq[bi]
                all_w = cur_w
            ct, cw = weighted_cluster(all_t, all_w, capacity=self.memory_capacity)
            mem_tok_list.append(ct)
            mem_w_list.append(cw)
        new_mem = torch.stack(mem_tok_list, dim=0)
        new_mem_w = torch.stack(mem_w_list, dim=0)

        return {
            "temp_seq": temp_seq,
            "active_patch_seq": active_patch_seq,
            "mot_seq": mot_seq,
            "mem_tokens": new_mem,
            "mem_weights": new_mem_w,
        }

    def forward(
        self,
        frames: torch.Tensor,
        prev_memory: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b, t, c, h, w = frames.shape
        device = frames.device

        # 1. Segment-causal Multi-Peak Top-2 ROI extraction
        roi_crops, motion_stats, roi_boxes, causal_m14 = extract_multipeak_motion_roi(
            frames, max_peaks=2
        )
        n_roi = roi_crops.shape[1]  # 4 (2 keyframes x 2 peaks)

        # 2. Single batched CLIP ViT-B/16 forward over ALL (8 global + 4 ROI = 12) frames
        all_frames = torch.cat([frames, roi_crops], dim=1)  # (B, T + 4, C, H, W)
        x01 = (all_frames.reshape(b * (t + n_roi), c, h, w) + 1.0) * 0.5
        x_norm = (x01 - self.clip_mean.to(x01.dtype)) / self.clip_std.to(x01.dtype)
        cls_all, patch_all = self._run_clip_frames(x_norm)

        cls_all = cls_all.view(b, t + n_roi, self.vis_dim)
        cls_g = cls_all[:, :t, :]  # (B, T, vis_dim)
        cls_r = cls_all[:, t:, :]  # (B, 4, vis_dim)

        n_patches = patch_all.shape[1]
        patch_g = patch_all.view(b, t + n_roi, n_patches, self.vis_dim)[:, :t, :, :]
        grid_p = int(round(math.sqrt(n_patches)))
        if grid_p == 14:
            m_patch = causal_m14
        else:
            m_patch = F.adaptive_avg_pool2d(
                causal_m14.view(b * t, 1, 14, 14), (grid_p, grid_p)
            ).view(b, t, n_patches, 1)

        cls_proj = self.global_proj(cls_g)
        p_proj = self.patch_proj(patch_g)
        p_scores = self.patch_attn(p_proj) + 2.0 * m_patch.to(p_proj.dtype)
        p_w = torch.softmax(p_scores, dim=2)
        active_patch_seq = (p_proj * p_w).sum(dim=2)  # (B, T, D)

        roi_tokens = self.roi_proj(cls_r) + self.roi_type_emb[:, :n_roi, :].to(cls_proj.dtype)  # (B, 4, D)
        mot_seq = self.motion_stem(frames).mean(dim=2)  # (B, T, D)

        fused = self.seq_fuse(torch.cat([cls_proj, active_patch_seq, mot_seq], dim=-1))
        pos = sinusoidal_encoding(torch.arange(t, device=device), self.out_dim).to(fused.dtype)
        fused = fused + pos.unsqueeze(0)

        causal_mask = torch.triu(
            torch.full((t, t), float("-inf"), device=device, dtype=fused.dtype), diagonal=1
        )
        temp_seq = self.temp_norm(fused + self.causal_temporal(fused, mask=causal_mask))

        if prev_memory is not None and prev_memory.shape[1] > 0:
            mem_out, _ = self.mem_attn(temp_seq, prev_memory.to(temp_seq.dtype), prev_memory.to(temp_seq.dtype))
            temp_seq = self.mem_norm(temp_seq + 0.35 * mem_out)

        mem_tok_list, mem_w_list = [], []
        cur_w = torch.ones((t,), device=device, dtype=torch.float32)
        for bi in range(b):
            if prev_memory is not None and prev_weights is not None:
                all_t = torch.cat([prev_memory[bi].to(temp_seq.dtype), temp_seq[bi]], dim=0)
                all_w = torch.cat([prev_weights[bi].float() * 0.85, cur_w], dim=0)
            else:
                all_t = temp_seq[bi]
                all_w = cur_w
            ct, cw = weighted_cluster(all_t, all_w, capacity=self.memory_capacity)
            mem_tok_list.append(ct)
            mem_w_list.append(cw)
        new_mem = torch.stack(mem_tok_list, dim=0)
        new_mem_w = torch.stack(mem_w_list, dim=0)

        # 20-token Rich Prefix: 8 Causal Global+Motion + 8 Dense Spatial-Active + 4 Multi-Peak Zoomed ROI
        rich_tokens = torch.cat([temp_seq, active_patch_seq, roi_tokens], dim=1)  # (B, 20, D)
        avg = rich_tokens.mean(dim=1)
        vis_contrast = self.vis_contrast_proj(avg)

        roi1_mean = roi_tokens[:, :2, :].mean(dim=1)
        roi2_mean = roi_tokens[:, 2:4, :].mean(dim=1)
        count_in = torch.cat(
            [temp_seq.mean(dim=1), roi1_mean, roi2_mean, mot_seq.mean(dim=1), motion_stats.to(avg.dtype)],
            dim=-1,
        )
        count_logits = self.counter_head(count_in)
        spans = self.span_head(avg).sigmoid().sort(dim=-1).values
        return {
            "seq": temp_seq,
            "rich_tokens": rich_tokens,
            "avg": avg,
            "vis_contrast": vis_contrast,
            "count_logits": count_logits,
            "spans": spans,
            "roi_boxes": roi_boxes[:, 0, :],  # primary ROI box (B, 4) for backwards compatibility
            "roi_boxes_all": roi_boxes,  # both Peak #1 & Peak #2 boxes (B, 2, 4)
            "motion_stats": motion_stats,
            "mem_tokens": new_mem,
            "mem_weights": new_mem_w,
        }


class CLIPMotionSentenceLSTM(nn.Module):
    """Run 019 Model 1: CLIP ViT-B/16 + Multi-Peak ROI + Causal Temporal + 2-Layer Bahdanau Attn-LSTM + InfoNCE."""

    def __init__(
        self,
        vocab_size: int,
        cfg: LVCConfig,
        pretrained: bool = True,
        max_words: int = 28,
        clip_name: str = "openai/clip-vit-base-patch16",
    ):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.max_words = max_words
        self.arch_name = "clip_motion_attn_lstm"
        self._initialization = (
            "pretrained_clip_vitb16_scratch_multiroi_lstm" if pretrained else "random_clip_lstm_test"
        )

        d = cfg.dim
        self.visual = _SemanticMotionMultiROIEncoder(
            out_dim=d, dropout=cfg.dropout, pretrained=pretrained, clip_name=clip_name
        )
        self.attn_key = nn.Linear(d, d)
        self.attn_query = nn.Linear(d, d, bias=False)
        self.attn_energy = nn.Linear(d, 1, bias=False)

        self.init_h1 = nn.Linear(d, d)
        self.init_c1 = nn.Linear(d, d)
        self.init_h2 = nn.Linear(d, d)
        self.init_c2 = nn.Linear(d, d)

        self.word_embed = nn.Embedding(vocab_size, d, padding_idx=0)
        self.txt_contrast_proj = nn.Linear(d, d)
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
        count_w = frames.new_tensor([1.30, 1.0], dtype=torch.float32)
        loss_count = F.cross_entropy(enc["count_logits"].float(), count_targets, weight=count_w)

        act_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if act_idx.numel() > 0:
            vis_mem = enc["rich_tokens"][act_idx]
            avg_act = enc["avg"][act_idx]
            toks = token_ids[act_idx]
            spans_act = enc["spans"][act_idx]
            spans_gt = gt_spans[act_idx]

            loss_l1 = F.l1_loss(spans_act.float(), spans_gt.float())
            loss_giou = (1.0 - interval_giou(spans_act, spans_gt)).mean()

            # Visual-Text InfoNCE Contrastive Alignment (forbids mode collapse!)
            content_mask = (toks > 2).float()
            tok_e = self.word_embed(toks)
            txt_mean = (tok_e * content_mask.unsqueeze(-1)).sum(dim=1) / content_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            txt_emb = self.txt_contrast_proj(txt_mean)
            loss_infonce = compute_infonce_loss(
                enc["vis_contrast"][act_idx], txt_emb, self.visual.logit_scale
            )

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
            loss_infonce = frames.new_tensor(0.0, dtype=torch.float32)
            tok_acc = 0.0

        total = 1.6 * loss_cap + 1.1 * loss_count + 0.25 * loss_infonce + 0.35 * loss_l1 + 0.35 * loss_giou
        return total, {
            "total_loss": float(total.detach()),
            "cap_loss": float(loss_cap.detach()),
            "count_loss": float(loss_count.detach()),
            "infonce_loss": float(loss_infonce.detach()),
            "token_acc": float(tok_acc),
        }

    @torch.no_grad()
    def predict_sentences(
        self,
        frames: torch.Tensor,
        vocab,
        beam_size: int = 3,
        max_words: int | None = None,
        act_threshold: float = 0.45,
        prev_memory: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
    ) -> list[dict[str, Any]]:
        self.eval()
        max_len = max_words or self.max_words
        enc = self.visual(frames, prev_memory=prev_memory, prev_weights=prev_weights)
        self._last_memory = (enc["mem_tokens"], enc["mem_weights"])
        b = frames.shape[0]
        count_probs = enc["count_logits"].float().softmax(dim=-1).cpu().tolist()
        spans_all = enc["spans"].cpu().tolist()
        roi_boxes = enc["roi_boxes"].cpu().tolist()
        roi_boxes_all = enc["roi_boxes_all"].cpu().tolist()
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
                        "motion_roi_boxes": roi_boxes_all[i],
                        "motion_zoom_conf": float(stats_all[i][2]),
                        "second_peak_conf": float(stats_all[i][3]),
                    }
                )
                continue

            vis_mem_i = enc["rich_tokens"][i : i + 1]
            st0 = self._init_state(enc["avg"][i : i + 1])
            if beam_size <= 1:
                st = st0
                seq: list[int] = []
                for step in range(max_len):
                    prev_tok = torch.tensor([1 if not seq else seq[-1]], dtype=torch.long, device=frames.device)
                    lg, st = self._step_decode(prev_tok, st, vis_mem_i)
                    lg = lg[0].float()
                    lg[:2] = -1e9
                    if vocab.lookup.get("<unk>", 3) < lg.shape[0]:
                        lg[vocab.lookup.get("<unk>", 3)] = -1e9
                    if step < 3:
                        lg[2] = -1e9
                    next_id = 2
                    for cid in lg.topk(min(10, lg.shape[0])).indices.tolist():
                        cid_i = int(cid)
                        if cid_i == 2 or not _has_repeated_ngram(seq, cid_i, 2):
                            next_id = cid_i
                            break
                    if next_id == 2:
                        break
                    seq.append(next_id)
                best_seq = seq
            else:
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
                        lg[:2] = -1e9
                        if vocab.lookup.get("<unk>", 3) < lg.shape[0]:
                            lg[vocab.lookup.get("<unk>", 3)] = -1e9
                        if step < 3:
                            lg[2] = -1e9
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
                    "motion_roi_boxes": roi_boxes_all[i],
                    "motion_zoom_conf": float(stats_all[i][2]),
                    "second_peak_conf": float(stats_all[i][3]),
                }
            )
        return results


class CLIPMotionGPT2Captioner(nn.Module):
    """Run 019 Model 2: CLIP ViT-B/16 + Multi-Peak ROI + Causal Temporal + 2-Layer Bridge + DistilGPT-2 + InfoNCE."""

    def __init__(
        self,
        cfg: LVCConfig,
        pretrained: bool = True,
        lm_name: str = "distilgpt2",
        clip_name: str = "openai/clip-vit-base-patch16",
        max_words: int = 32,
    ):
        super().__init__()
        from transformers import GPT2Config, GPT2LMHeadModel

        self.cfg = cfg
        self.max_words = max_words
        self.lm_name = lm_name
        self.arch_name = "clip_motion_gpt2_captioner"
        self._initialization = (
            f"pretrained_clip_vitb16_{lm_name}" if pretrained else "random_clip_gpt2_test"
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

        self.visual = _SemanticMotionMultiROIEncoder(
            out_dim=cfg.dim, dropout=cfg.dropout, pretrained=pretrained, clip_name=clip_name
        )
        self.txt_contrast_proj = nn.Linear(lm_dim, cfg.dim)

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
        self.vis_bridge = nn.TransformerEncoder(bridge_layer, num_layers=2)

    def _build_visual_prefix(self, enc: dict[str, torch.Tensor]) -> torch.Tensor:
        rt = enc["rich_tokens"]  # (B, 20, D)
        n_vis = rt.shape[1]
        proj = self.vis_to_lm(rt) + self.vis_pos[:, :n_vis, :].to(rt.dtype)
        return self.vis_bridge(proj)

    def compute_loss(
        self,
        frames: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        active_mask: torch.Tensor,
        gt_spans: torch.Tensor,
        label_smoothing: float = 0.05,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        enc = self.visual(frames)
        count_targets = active_mask.long()
        count_w = frames.new_tensor([1.30, 1.0], dtype=torch.float32)
        loss_count = F.cross_entropy(enc["count_logits"].float(), count_targets, weight=count_w)

        act_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
        if act_idx.numel() > 0:
            vis_pref = self._build_visual_prefix(enc)[act_idx]
            n_vis = vis_pref.shape[1]
            ids_act = input_ids[act_idx]
            mask_act = attention_mask[act_idx]
            spans_act = enc["spans"][act_idx]
            spans_gt = gt_spans[act_idx]

            loss_l1 = F.l1_loss(spans_act.float(), spans_gt.float())
            loss_giou = (1.0 - interval_giou(spans_act, spans_gt)).mean()

            tok_emb = self.lm.get_input_embeddings()(ids_act)
            # Visual-Text InfoNCE Contrastive Alignment
            content_m = mask_act.float().clone()
            content_m[:, 0] = 0.0  # exclude leading BOS
            txt_mean = (tok_emb * content_m.unsqueeze(-1).to(tok_emb.dtype)).sum(dim=1) / content_m.sum(dim=1, keepdim=True).clamp_min(1.0).to(tok_emb.dtype)
            txt_emb = self.txt_contrast_proj(txt_mean)
            loss_infonce = compute_infonce_loss(
                enc["vis_contrast"][act_idx], txt_emb, self.visual.logit_scale
            )

            full_emb = torch.cat([vis_pref.to(tok_emb.dtype), tok_emb], dim=1)
            vis_mask = torch.ones((ids_act.shape[0], n_vis), dtype=mask_act.dtype, device=frames.device)
            full_mask = torch.cat([vis_mask, mask_act], dim=1)

            outputs = self.lm(inputs_embeds=full_emb, attention_mask=full_mask, use_cache=False)
            shift_logits = outputs.logits[:, n_vis : n_vis + ids_act.shape[1] - 1, :].float()
            shift_labels = ids_act[:, 1:].clone()
            shift_mask = mask_act[:, 1:].bool()
            shift_labels[~shift_mask] = -100

            loss_cap = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                ignore_index=-100,
                label_smoothing=label_smoothing,
            )
            preds = shift_logits.argmax(dim=-1)
            tok_acc = float((preds.eq(shift_labels) & shift_mask).sum()) / max(1, int(shift_mask.sum()))
        else:
            loss_l1 = frames.new_tensor(0.0, dtype=torch.float32)
            loss_giou = frames.new_tensor(0.0, dtype=torch.float32)
            loss_cap = frames.new_tensor(0.0, dtype=torch.float32)
            loss_infonce = frames.new_tensor(0.0, dtype=torch.float32)
            tok_acc = 0.0

        total = 1.6 * loss_cap + 1.1 * loss_count + 0.25 * loss_infonce + 0.35 * loss_l1 + 0.35 * loss_giou
        return total, {
            "total_loss": float(total.detach()),
            "cap_loss": float(loss_cap.detach()),
            "count_loss": float(loss_count.detach()),
            "infonce_loss": float(loss_infonce.detach()),
            "token_acc": float(tok_acc),
        }

    @torch.no_grad()
    def predict_sentences(
        self,
        frames: torch.Tensor,
        tokenizer,
        beam_size: int = 1,
        max_new_tokens: int = 28,
        act_threshold: float = 0.45,
        prev_memory: torch.Tensor | None = None,
        prev_weights: torch.Tensor | None = None,
    ) -> list[dict[str, Any]]:
        """Fast Silence-Gated KV-cached decoding (defaults to beam=1 greedy + no-repeat-3gram)."""
        self.eval()
        enc = self.visual(frames, prev_memory=prev_memory, prev_weights=prev_weights)
        self._last_memory = (enc["mem_tokens"], enc["mem_weights"])
        b = frames.shape[0]
        count_probs = enc["count_logits"].float().softmax(dim=-1).cpu().tolist()
        spans_all = enc["spans"].cpu().tolist()
        roi_boxes = enc["roi_boxes"].cpu().tolist()
        roi_boxes_all = enc["roi_boxes_all"].cpu().tolist()
        stats_all = enc["motion_stats"].float().cpu().tolist()

        vis_pref_all = self._build_visual_prefix(enc)
        eos_id = self.eos_token_id
        wte = self.lm.get_input_embeddings()
        bos_emb_single = wte(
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
                        "motion_roi_boxes": roi_boxes_all[i],
                        "motion_zoom_conf": float(stats_all[i][2]),
                        "second_peak_conf": float(stats_all[i][3]),
                    }
                )
                continue

            pref_i = torch.cat([vis_pref_all[i : i + 1].to(bos_emb_single.dtype), bos_emb_single], dim=1)
            if beam_size <= 1:
                out_s = self.lm(inputs_embeds=pref_i, use_cache=True)
                past = out_s.past_key_values
                seq: list[int] = []
                for step in range(max_new_tokens):
                    lg = out_s.logits[0, -1].float()
                    if step < 4:
                        lg[eos_id] = -1e9
                    next_id = int(lg.argmax())
                    for cand_id in lg.topk(min(12, lg.shape[0])).indices.tolist():
                        cid = int(cand_id)
                        if cid == eos_id or not _has_repeated_ngram(seq, cid, 3):
                            next_id = cid
                            break
                    if next_id == eos_id:
                        break
                    seq.append(next_id)
                    tok_t = torch.tensor([[next_id]], dtype=torch.long, device=frames.device)
                    out_s = self.lm(input_ids=tok_t, past_key_values=past, use_cache=True)
                    past = out_s.past_key_values
                best_ids = seq
            else:
                out0 = self.lm(inputs_embeds=pref_i, use_cache=False)
                lp0 = F.log_softmax(out0.logits[0, -1].float(), dim=-1)
                lp0[eos_id] = -1e9
                top_v, top_id = lp0.topk(beam_size)
                beams = [(float(v), [int(tid)], False) for v, tid in zip(top_v.tolist(), top_id.tolist())]
                for step in range(1, max_new_tokens):
                    active_b = [b_item for b_item in beams if not b_item[2]]
                    done_b = [b_item for b_item in beams if b_item[2]]
                    if not active_b:
                        break
                    seq_t = torch.tensor([b_item[1] for b_item in active_b], dtype=torch.long, device=frames.device)
                    seq_emb = wte(seq_t)
                    batch_in = torch.cat([pref_i.expand(len(active_b), -1, -1), seq_emb], dim=1)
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
                    next_beams.sort(key=lambda item: item[0] / ((max(1, len(item[1])) ** 0.80)), reverse=True)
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
                    "motion_roi_boxes": roi_boxes_all[i],
                    "motion_zoom_conf": float(stats_all[i][2]),
                    "second_peak_conf": float(stats_all[i][3]),
                }
            )
        return results


def load_semantic_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """Load Run 019 checkpoint seamlessly across transformers 4.x <-> 5.x CLIP key prefixes."""
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(state_dict.keys())
    if model_keys == ckpt_keys:
        model.load_state_dict(state_dict)
        return
    p4 = "visual.vision_model.vision_model."
    p5 = "visual.vision_model."
    model_has_p4 = any(k.startswith(p4) for k in model_keys)
    ckpt_has_p4 = any(k.startswith(p4) for k in ckpt_keys)
    remapped: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        nk = k
        if model_has_p4 and not ckpt_has_p4 and k.startswith(p5) and not k.startswith(p4):
            nk = p4 + k[len(p5) :]
        elif ckpt_has_p4 and not model_has_p4 and k.startswith(p4):
            nk = p5 + k[len(p4) :]
        # Also normalize pre_layrnorm <-> pre_layernorm typo across HF versions
        if nk not in model_keys and "pre_layernorm" in nk:
            cand = nk.replace("pre_layernorm", "pre_layrnorm")
            if cand in model_keys:
                nk = cand
        elif nk not in model_keys and "pre_layrnorm" in nk:
            cand = nk.replace("pre_layrnorm", "pre_layernorm")
            if cand in model_keys:
                nk = cand
        remapped[nk] = v
    model.load_state_dict(remapped, strict=True)


def build_semantic_caption_model(
    arch_name: str,
    cfg: LVCConfig,
    vocab_size: int = 4500,
    pretrained: bool = True,
    seed: int = 17,
) -> nn.Module:
    if arch_name not in SEMANTIC_MODEL_NAMES:
        raise ValueError(f"Unknown semantic model {arch_name}; expected {SEMANTIC_MODEL_NAMES}")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if arch_name == "clip_motion_attn_lstm":
            return CLIPMotionSentenceLSTM(vocab_size=vocab_size, cfg=cfg, pretrained=pretrained)
        return CLIPMotionGPT2Captioner(cfg=cfg, pretrained=pretrained, lm_name="distilgpt2")
