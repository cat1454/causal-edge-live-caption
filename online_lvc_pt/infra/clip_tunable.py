"""Partially tunable CLIP-L/14 vision encoder for Stage 2 (`D_cliptune` / `D_control`).

Reuses the pinned revision and safetensors sha256 from `online_lvc_pt/infra/clip_encoder.py`.
Master weights stay in float32. Embeddings, `pre_layrnorm` and layers `0..split-1` (0..21 for CLIP-L/14)
stay frozen in eval mode under `torch.no_grad()` in chunks of at most 128 images. Layers `split..L-1`
(22..23) and `post_layernorm` are trainable when `tune=True`, use activation checkpointing, and keep
dropout disabled.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from online_lvc_pt.infra.clip_encoder import CLIP_L14, CLIP_MEAN, CLIP_STD, INPUT_SIZE
from online_lvc_pt.infra.provenance import ModelProvenance

MAX_CHUNK_SIZE = 128
DEFAULT_UNFREEZE_LAST_K = 2


def normalize_clip_tiles_tensor(tiles_u8: torch.Tensor, device: str | torch.device | None = None) -> torch.Tensor:
    """Convert `[..., H, W, 3]` uint8 RGB tiles into CLIP-normalised `[..., 3, H, W]` float32 on `device`."""
    if tiles_u8.ndim < 3 or tiles_u8.shape[-1] != 3:
        raise ValueError(f"Expected uint8 RGB tiles `[..., H, W, 3]`, got {tuple(tiles_u8.shape)}")
    x = tiles_u8.to(device=device, non_blocking=True) if device is not None else tiles_u8
    x = x.to(dtype=torch.float32).div_(255.0)
    dims = list(range(x.ndim - 3)) + [x.ndim - 1, x.ndim - 3, x.ndim - 2]
    x = x.permute(*dims).contiguous()
    shape = (1,) * (x.ndim - 3) + (3, 1, 1)
    mean = torch.tensor(CLIP_MEAN, device=x.device, dtype=torch.float32).view(shape)
    std = torch.tensor(CLIP_STD, device=x.device, dtype=torch.float32).view(shape)
    return (x - mean) / std


def _disable_all_dropout(module: nn.Module) -> None:
    cfg = getattr(module, "config", None)
    if cfg is not None:
        for attr in ("dropout", "attention_dropout"):
            if hasattr(cfg, attr):
                setattr(cfg, attr, 0.0)
    for sub in module.modules():
        if isinstance(sub, nn.Dropout):
            sub.p = 0.0
        if hasattr(sub, "dropout") and isinstance(sub.dropout, float):
            sub.dropout = 0.0


def _call_layer(layer: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    out = layer(hidden, None)
    return out[0] if isinstance(out, tuple) else out


class TunableClipVisionEncoder(nn.Module):
    """CLIP vision tower with frozen bottom (eval, no_grad, <=128 chunk) and checkpointed tunable top."""

    def __init__(
        self,
        vision: nn.Module,
        *,
        provenance: ModelProvenance = CLIP_L14,
        unfreeze_last_k: int = DEFAULT_UNFREEZE_LAST_K,
        chunk_size: int = MAX_CHUNK_SIZE,
        use_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        if not (1 <= chunk_size <= MAX_CHUNK_SIZE):
            raise ValueError(f"chunk_size must be in [1, {MAX_CHUNK_SIZE}], got {chunk_size}")
        n_layers = len(vision.encoder.layers)  # type: ignore[arg-type]
        if not (0 <= unfreeze_last_k <= n_layers):
            raise ValueError(f"unfreeze_last_k={unfreeze_last_k} out of range for {n_layers} layers")
        self.vision = vision.float()
        self.provenance = provenance
        self.unfreeze_last_k = int(unfreeze_last_k)
        self.split_idx = n_layers - self.unfreeze_last_k
        self.chunk_size = int(chunk_size)
        self.use_checkpointing = bool(use_checkpointing)
        self.hidden_size = int(self.vision.config.hidden_size)  # type: ignore[union-attr]

        _disable_all_dropout(self.vision)
        for p in self.vision.parameters():
            p.requires_grad_(False)
        for mod in self._top_modules():
            for p in mod.parameters():
                p.requires_grad_(True)
        self.train(False)
        self._init_trainable: dict[str, torch.Tensor] = {
            name: p.detach().float().cpu().clone() for name, p in self.named_trainable_parameters()
        }

    def _bottom_modules(self) -> list[nn.Module]:
        layers = self.vision.encoder.layers  # type: ignore[union-attr]
        return [self.vision.embeddings, self.vision.pre_layrnorm, *layers[: self.split_idx]]  # type: ignore[list-item]

    def _top_modules(self) -> list[nn.Module]:
        layers = self.vision.encoder.layers  # type: ignore[union-attr]
        return [*layers[self.split_idx :], self.vision.post_layernorm]  # type: ignore[list-item]

    def _freeze_bottom_eval(self) -> None:
        for mod in self._bottom_modules():
            mod.train(False)

    def train(self, mode: bool = True) -> TunableClipVisionEncoder:
        super().train(mode)
        self._freeze_bottom_eval()
        return self

    def named_trainable_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return [(n, p) for n, p in self.vision.named_parameters() if p.requires_grad]

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for _, p in self.named_trainable_parameters()]

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().float().cpu().clone() for n, p in self.named_trainable_parameters()}

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        named = dict(self.named_trainable_parameters())
        missing = [k for k in named if k not in state]
        extra = [k for k in state if k not in named]
        if missing or extra:
            raise KeyError(f"Trainable CLIP state mismatch: missing={missing[:4]}, extra={extra[:4]}")
        with torch.no_grad():
            for name, param in named.items():
                param.copy_(state[name].to(device=param.device, dtype=param.dtype))

    def snapshot_init_trainable(self) -> dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in self._init_trainable.items()}

    def set_init_trainable(self, init_state: dict[str, torch.Tensor]) -> None:
        self._init_trainable = {k: v.detach().float().cpu().clone() for k, v in init_state.items()}

    def trainable_weight_delta(self) -> float:
        """L2 norm of the change across all trainable CLIP weights since initial load."""
        sq = 0.0
        for name, param in self.named_trainable_parameters():
            diff = param.detach().float().cpu() - self._init_trainable[name]
            sq += float(diff.pow(2).sum().item())
        return math.sqrt(sq)

    @torch.no_grad()
    def _run_bottom(self, pixel_chunk: torch.Tensor) -> torch.Tensor:
        hidden = self.vision.embeddings(pixel_chunk, interpolate_pos_encoding=False)  # type: ignore[operator]
        hidden = self.vision.pre_layrnorm(hidden)  # type: ignore[operator]
        layers = self.vision.encoder.layers  # type: ignore[union-attr]
        for idx in range(self.split_idx):
            hidden = _call_layer(layers[idx], hidden)
        return hidden

    def _run_top(self, hidden: torch.Tensor) -> torch.Tensor:
        layers = self.vision.encoder.layers  # type: ignore[union-attr]
        for idx in range(self.split_idx, len(layers)):
            hidden = _call_layer(layers[idx], hidden)
        return self.vision.post_layernorm(hidden[:, 0, :])  # type: ignore[operator]

    def _top_chunk(self, hidden: torch.Tensor, tune: bool) -> torch.Tensor:
        if not tune:
            with torch.no_grad():
                return self._run_top(hidden)
        if self.use_checkpointing and torch.is_grad_enabled():
            return checkpoint(self._run_top, hidden.detach(), use_reentrant=False)
        return self._run_top(hidden.detach())

    def _empty_out(self) -> torch.Tensor:
        p = next(self.vision.parameters())
        return torch.empty((0, self.hidden_size), device=p.device, dtype=p.dtype)

    def encode(self, pixels: torch.Tensor, tune: bool = False) -> torch.Tensor:
        """Encode CLIP-normalised `[N, 3, H, W]` images -> `pooler_output` `[N, hidden_size]`."""
        n = int(pixels.shape[0])
        if n == 0:
            return self._empty_out()
        p0 = next(self.vision.parameters())
        outs: list[torch.Tensor] = []
        for s in range(0, n, self.chunk_size):
            pix_c = pixels[s : s + self.chunk_size].to(device=p0.device, dtype=p0.dtype)
            outs.append(self._top_chunk(self._run_bottom(pix_c), tune))
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def encode_bottom(self, pixels: torch.Tensor) -> torch.Tensor:
        """Frozen bottom only: `[N, 3, H, W]` -> hidden states `[N, tokens, hidden_size]` after layer `split-1`."""
        p0 = next(self.vision.parameters())
        outs = [
            self._run_bottom(pixels[s : s + self.chunk_size].to(device=p0.device, dtype=p0.dtype))
            for s in range(0, int(pixels.shape[0]), self.chunk_size)
        ]
        return torch.cat(outs, dim=0)

    def encode_from_hidden(self, hidden: torch.Tensor, tune: bool = False) -> torch.Tensor:
        """Run only the top (tunable) part on cached bottom hidden states -> `pooler_output` `[N, hidden_size]`.

        The bottom is frozen, deterministic and dropout-free, so this equals `encode` up to the cache dtype.
        """
        n = int(hidden.shape[0])
        if n == 0:
            return self._empty_out()
        p0 = next(self.vision.parameters())
        outs = [
            self._top_chunk(hidden[s : s + self.chunk_size].to(device=p0.device, dtype=p0.dtype), tune)
            for s in range(0, n, self.chunk_size)
        ]
        return torch.cat(outs, dim=0)

    def forward(self, pixels: torch.Tensor, tune: bool = False) -> torch.Tensor:
        return self.encode(pixels, tune=tune)

    @classmethod
    def from_pretrained(
        cls,
        *,
        provenance: ModelProvenance = CLIP_L14,
        device: str = "cuda",
        verify: bool = True,
        unfreeze_last_k: int = DEFAULT_UNFREEZE_LAST_K,
        chunk_size: int = MAX_CHUNK_SIZE,
        use_checkpointing: bool = True,
        local_files_only: bool = False,
    ) -> TunableClipVisionEncoder:
        from huggingface_hub import hf_hub_download
        from transformers import CLIPVisionModel

        weights = hf_hub_download(
            provenance.name,
            "model.safetensors",
            revision=provenance.revision,
            local_files_only=local_files_only,
        )
        if verify:
            provenance.verify(Path(weights))
        model = CLIPVisionModel.from_pretrained(
            provenance.name,
            revision=provenance.revision,
            local_files_only=local_files_only,
        )
        vision = model.vision_model.to(device=device, dtype=torch.float32)
        return cls(
            vision,
            provenance=provenance,
            unfreeze_last_k=unfreeze_last_k,
            chunk_size=chunk_size,
            use_checkpointing=use_checkpointing,
        )

    def describe(self) -> dict[str, Any]:
        n_layers = len(self.vision.encoder.layers)  # type: ignore[arg-type]
        return {
            **self.provenance.as_record(),
            "master_dtype": "float32",
            "frozen_layers": f"embeddings, pre_layrnorm, layers 0..{self.split_idx - 1}",
            "trainable_layers": f"layers {self.split_idx}..{n_layers - 1}, post_layernorm",
            "chunk_size": self.chunk_size,
            "activation_checkpointing": self.use_checkpointing,
            "dropout": 0.0,
            "input_size": INPUT_SIZE,
        }
