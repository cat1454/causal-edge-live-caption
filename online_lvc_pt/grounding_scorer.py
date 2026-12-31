"""Self-trained visual-text grounding scorer and reranking helpers (`v6-grounding-rerank`).

Strictly causal: `GroundingScorer.embed_visual` only consumes the past-only window it is given.
Pure PyTorch/NumPy; pretrained CLIP text embeddings are extracted separately inside `online_lvc_pt/infra/`.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SMALL_OBJS = ("handbag", "phone", "cup", "pen", "book", "laptop", "bottle", "bowl", "mug", "glass", "utensil")
COLOR_WORDS = ("red", "blue", "green", "yellow", "orange", "purple", "pink")
CLOTHING = ("shirt", "t-shirt", "jacket", "top", "dress", "coat", "sweater", "hoodie", "pants", "jeans")

_CLOTHING_ORDERED = tuple(sorted(CLOTHING, key=len, reverse=True))
_MAX_LOGIT_SCALE = math.log(100.0)


def _obj_pattern(obj: str) -> re.Pattern[str]:
    suffix = "(?:es)?" if obj == "glass" else "s?"
    return re.compile(rf"\b{re.escape(obj)}{suffix}\b", flags=re.IGNORECASE)


_OBJ_PATTERNS: dict[str, re.Pattern[str]] = {obj: _obj_pattern(obj) for obj in SMALL_OBJS}
_COLOR_PATTERNS: dict[str, re.Pattern[str]] = {
    col: re.compile(rf"\b{re.escape(col)}\b", flags=re.IGNORECASE) for col in COLOR_WORDS
}
_CLOTHING_PATTERNS: dict[str, re.Pattern[str]] = {
    item: re.compile(rf"(?<!-)\b{re.escape(item)}\b", flags=re.IGNORECASE) for item in _CLOTHING_ORDERED
}


def _ensure_final_period(text: str) -> str:
    clean = " ".join(text.strip().split())
    if not clean.endswith("."):
        clean = f"{clean}."
    return clean


def _pick_from(choices: list[str], rng: np.random.Generator) -> str:
    return choices[int(rng.integers(0, len(choices)))]


def make_hallucination_negative(caption: str, rng: np.random.Generator) -> str:
    """Create a hard-negative caption that names a plausible object or colour likely absent from the image."""
    text = caption.strip()
    present_objs = [obj for obj in SMALL_OBJS if _OBJ_PATTERNS[obj].search(text)]
    if present_objs:
        src = present_objs[0]
        absent = [obj for obj in SMALL_OBJS if obj not in present_objs]
        rep = _pick_from(absent if absent else [obj for obj in SMALL_OBJS if obj != src], rng)
        out = _OBJ_PATTERNS[src].sub(rep, text, count=1)
        return _ensure_final_period(out)

    present_cols = [col for col in COLOR_WORDS if _COLOR_PATTERNS[col].search(text)]
    if present_cols:
        src = present_cols[0]
        absent = [col for col in COLOR_WORDS if col not in present_cols]
        rep = _pick_from(absent if absent else [col for col in COLOR_WORDS if col != src], rng)
        out = _COLOR_PATTERNS[src].sub(rep, text, count=1)
        return _ensure_final_period(out)

    for item in _CLOTHING_ORDERED:
        m = _CLOTHING_PATTERNS[item].search(text)
        if m is not None:
            col = _pick_from(list(COLOR_WORDS), rng)
            out = f"{text[:m.start()]}{col} {text[m.start():]}"
            return _ensure_final_period(out)

    obj = _pick_from(list(SMALL_OBJS), rng)
    body = text[:-1].rstrip() if text.endswith(".") else text
    return f"{body} while holding a {obj}."


class GroundingScorer(nn.Module):
    """Dual-encoder grounding scorer over a causal person-tube window and a CLIP text embedding."""

    def __init__(
        self,
        clip_dim: int = 1024,
        pose_dim: int = 93,
        coco_dim: int = 15,
        text_dim: int = 768,
        d: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.clip_dim = int(clip_dim)
        self.pose_dim = int(pose_dim)
        self.coco_dim = int(coco_dim)
        self.text_dim = int(text_dim)
        self.d = int(d)
        self.dropout = float(dropout)

        vis_in = 2 * self.clip_dim + self.pose_dim + self.coco_dim
        self.vis_net = nn.Sequential(
            nn.LayerNorm(vis_in),
            nn.Linear(vis_in, 512),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(512, self.d),
        )
        self.txt_net = nn.Sequential(
            nn.LayerNorm(self.text_dim),
            nn.Linear(self.text_dim, 512),
            nn.GELU(),
            nn.Linear(512, self.d),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def config_dict(self) -> dict[str, Any]:
        return {
            "clip_dim": self.clip_dim,
            "pose_dim": self.pose_dim,
            "coco_dim": self.coco_dim,
            "text_dim": self.text_dim,
            "d": self.d,
            "dropout": self.dropout,
        }

    def embed_visual(self, tight: torch.Tensor, pose: torch.Tensor, coco: torch.Tensor) -> torch.Tensor:
        """Encode `[B, T, clip_dim]`, `[B, T, pose_dim]`, `[B, coco_dim]` -> L2-normalised `[B, d]`."""
        vis = torch.cat([tight.mean(dim=1), tight[:, -1, :], pose.mean(dim=1), coco], dim=-1)
        return F.normalize(self.vis_net(vis), p=2, dim=-1)

    def embed_text(self, text_emb: torch.Tensor) -> torch.Tensor:
        """Encode `[..., text_dim]` frozen CLIP text embeddings -> L2-normalised `[..., d]`."""
        return F.normalize(self.txt_net(text_emb), p=2, dim=-1)

    def scale(self) -> torch.Tensor:
        return self.logit_scale.clamp(max=_MAX_LOGIT_SCALE).exp()

    def logits(self, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Scaled similarity matrix `scale * v @ t.T` with logit_scale clamped to `<= log(100)`."""
        return self.scale().to(dtype=v.dtype) * (v @ t.T)


def postprocess_caption(text: str) -> str:
    """Collapse whitespace and keep up to the first period (matches `CausalPersonPrefixLM.generate_captions`)."""
    txt = " ".join(text.strip().split())
    if "." in txt:
        txt = txt.split(".", 1)[0].strip() + "."
    return txt


def fold_of(tube_id: str) -> int:
    """Deterministic 2-fold assignment (`0` or `1`) from `sha1(tube_id)`."""
    digest = hashlib.sha1(tube_id.encode("utf-8")).digest()
    return int(digest[0] & 1)


def crossfit_pick(per_fold_scores: dict[int, dict[float, float]]) -> dict[int, float]:
    """For each fold `f in {0, 1}`, return the `lambda` maximising the criterion on the OTHER fold."""
    if set(per_fold_scores.keys()) != {0, 1}:
        raise ValueError(f"Expected folds {{0, 1}}, got {sorted(per_fold_scores.keys())}")
    picked: dict[int, float] = {}
    for fold in (0, 1):
        other = per_fold_scores[1 - fold]
        if not other:
            raise ValueError(f"Empty score table for fold {1 - fold}")
        best_lam = max(sorted(other.keys()), key=lambda lam: other[lam])
        picked[fold] = float(best_lam)
    return picked
