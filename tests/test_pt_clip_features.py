"""Direction A, E2: frozen CLIP frame encoder (infra) and causal 1 fps feature extraction.

The real CLIP weights are not needed here: the encoder wraps any (vision_model, projection) pair, so tests use a
tiny fake with the same output contract."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from online_lvc_pt.features import (
    CausalFrameSampler,
    load_video_features,
    save_video_features,
)
from online_lvc_pt.infra.clip_encoder import (
    CLIP_L14,
    FrozenClipImageEncoder,
    preprocess_frames,
)
from online_lvc_pt.infra.provenance import ModelProvenance, file_sha256


class _FakeVision(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = nn.Linear(3, 8)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        pooled = self.lin(pixel_values.float().mean(dim=(2, 3)))
        return SimpleNamespace(pooler_output=pooled)


def _encoder() -> FrozenClipImageEncoder:
    torch.manual_seed(0)
    return FrozenClipImageEncoder(_FakeVision(), nn.Linear(8, 4, bias=False), provenance=CLIP_L14)


def test_encoder_is_frozen_and_stays_in_eval():
    enc = _encoder()
    assert all(not p.requires_grad for p in enc.parameters())
    enc.train()
    assert not enc.training and not enc.vision.training


def test_encode_is_per_frame_so_batching_and_future_frames_do_not_matter():
    enc = _encoder()
    frames = torch.rand(5, 3, 224, 224)
    full = enc.encode(frames)
    first_two = enc.encode(frames[:2])
    assert full["cls"].shape == (5, 8) and full["proj"].shape == (5, 4)
    assert torch.allclose(full["cls"][:2], first_two["cls"], atol=1e-6)  # changing later frames changes nothing
    frames2 = frames.clone()
    frames2[3:] = torch.rand(2, 3, 224, 224)
    assert torch.allclose(enc.encode(frames2)["proj"][:3], full["proj"][:3], atol=1e-6)


def test_preprocess_resizes_short_side_center_crops_and_normalises():
    frames = np.zeros((2, 224, 398, 3), dtype=np.uint8)
    frames[:, :, 199:, :] = 255
    px = preprocess_frames(frames)
    assert px.shape == (2, 3, 224, 224) and px.dtype == torch.float32
    tall = preprocess_frames(np.zeros((1, 126, 224, 3), dtype=np.uint8))
    assert tall.shape == (1, 3, 224, 224)


def test_provenance_records_pinned_revision_and_license():
    rec = CLIP_L14.as_record()
    assert rec["revision"] == "32bd64288804d66eefd0ccbe215aa642df71cc41"
    assert rec["license"].startswith("MIT") and rec["weights_sha256"].startswith("a2bf730a")
    assert "WIT" in rec["pretrain_data"]


def test_file_sha256_and_mismatch_detection(tmp_path):
    p = tmp_path / "w.bin"
    p.write_bytes(b"abc")
    assert file_sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    prov = ModelProvenance(name="x", source="s", revision="r", license="MIT", weights_sha256="00", pretrain_data="d")
    with pytest.raises(ValueError):
        prov.verify(p)


def test_sampler_picks_latest_frame_at_or_before_each_second():
    s = CausalFrameSampler(fps=1.0)
    # 3 fps source: frames at 0, 1/3, 2/3, 1, 4/3, ... 2.33
    picked = []
    for k in range(8):
        picked += s.push(k / 3.0, f"f{k}")
    picked += s.finish()
    times = [t for t, _, _ in picked]
    pts = [p for _, p, _ in picked]
    names = [f for _, _, f in picked]
    assert times == [0.0, 1.0, 2.0]
    assert names == ["f0", "f3", "f6"] and all(p <= t + 1e-6 for t, p, _ in picked)
    assert pts == pytest.approx([0.0, 1.0, 2.0])


def test_sampler_never_uses_a_future_frame_when_source_is_sparse():
    s = CausalFrameSampler(fps=1.0)
    out = s.push(0.0, "a") + s.push(2.5, "b") + s.finish()
    assert [(t, f) for t, _, f in out] == [(0.0, "a"), (1.0, "a"), (2.0, "a")]
    s2 = CausalFrameSampler(fps=1.0)
    late = s2.push(0.2, "x") + s2.finish()  # first frame after t=0: kept, with its real pts recorded
    assert [(t, p, f) for t, p, f in late] == [(0.0, 0.2, "x")]


def test_feature_file_round_trip_and_atomic_write(tmp_path):
    cls = np.random.rand(3, 8).astype(np.float32)
    proj = np.random.rand(3, 4).astype(np.float32)
    path = save_video_features(tmp_path, "v_x", cls, proj, times=np.array([0, 1, 2.0]),
                               frame_pts=np.array([0, 1, 2.0]), meta={"fps": 1.0})
    back = load_video_features(path)
    assert back["cls"].dtype == np.float16 and back["cls"].shape == (3, 8)
    assert np.allclose(back["proj"], proj, atol=1e-3) and back["times"].tolist() == [0.0, 1.0, 2.0]
    assert json.loads(back["meta"])["fps"] == 1.0
    assert not list(tmp_path.glob("*.tmp*"))
