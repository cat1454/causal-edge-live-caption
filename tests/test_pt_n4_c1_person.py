"""CPU unit tests for Stage 2 N4: `C1PersonCaptioner` strict causality, COCO encoding, and silver consensus filter."""

from __future__ import annotations

import numpy as np
import torch

from online_lvc_pt.c1_decoding import VocabConstraint, decode_beam
from online_lvc_pt.c1_person_model import (
    C1PersonCaptioner,
    C1PersonConfig,
    encode_coco_nearby_multihot,
)
from online_lvc_v2.bpe import PureBPETokenizer, _pretokenize_words
from scripts.colab_pt_n4_vlm_teacher import USER_PROMPT_TEMPLATE, parse_teacher_json
from scripts.filter_pt_n4_silver import check_silver_consensus
from scripts.train_pt_c1_person import verify_c1_person_causality


def test_c1_person_strict_causality_and_gradients():
    cfg = C1PersonConfig(vocab_size=64, clip_dim=16, d_model=32, n_heads=4, enc_layers=1, dec_layers=1, max_len=16)
    model = C1PersonCaptioner(cfg)
    assert verify_c1_person_causality(model) < 1e-5

    model.train()
    t = torch.randn(3, 8, 16)
    c = torch.randn(3, 8, 16)
    tr = torch.rand(3, 8, 8) * 0.3 + 0.1
    co = torch.from_numpy(np.stack([encode_coco_nearby_multihot(["cup", "laptop"])] * 3))
    mem, mm, cl = model.encode_person(t, c, tr, co)
    assert mem.shape == (3, 9, 32) and cl.shape == (3, 3)
    toks = torch.randint(4, 60, (3, 10))
    loss = model.sequence_nll(toks, mem, mm).mean() + cl.mean()
    loss.backward()
    assert sum(float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None) > 0.0


def test_silver_consensus_filter_catches_privacy_and_kinematics_contradictions():
    good_silver = {"caption": "A person in a dark jacket holds a coffee cup near a table.", "clarity": "high", "parse_ok": True}
    ok, reasons = check_silver_consensus(good_silver, {"displacement": 0.02, "mean_speed": 0.005})
    assert ok and reasons == []

    # Gender leak must be rejected
    bad_priv = {"caption": "A young woman in a red sweater is typing on a laptop.", "clarity": "high", "parse_ok": True}
    ok_p, reasons_p = check_silver_consensus(bad_priv, {"displacement": 0.01, "mean_speed": 0.002})
    assert not ok_p and any(r.startswith("privacy:") for r in reasons_p)

    # Clothing/object color 'black'/'white' is allowed, while 'black person' is rejected
    ok_col, _ = check_silver_consensus(
        {"caption": "A person in a black shirt holds a white coffee cup.", "clarity": "high", "parse_ok": True},
        {"displacement": 0.01, "mean_speed": 0.002},
    )
    assert ok_col
    ok_race, reasons_race = check_silver_consensus(
        {"caption": "A black person walks past a counter.", "clarity": "high", "parse_ok": True},
        {"displacement": 0.1, "mean_speed": 0.02},
    )
    assert not ok_race and any(r.startswith("privacy:") for r in reasons_race)

    # Kinematics contradiction: "running" while displacement == 0
    bad_kin = {"caption": "A person in a blue top is running across the room.", "clarity": "high", "parse_ok": True}
    ok_k, reasons_k = check_silver_consensus(bad_kin, {"displacement": 0.005, "mean_speed": 0.001})
    assert not ok_k and "kinematics_static_vs_fast" in reasons_k


def test_c1_person_bpe_e8_beam_decode():
    caps = [
        "A person in a dark jacket holds a coffee cup near a table.",
        "A person sits at a cafe counter using a laptop.",
        "A person walks across the room carrying a bag.",
    ]
    bpe = PureBPETokenizer.fit(caps, vocab_size=300)
    pieces = {p for cap in caps for p in _pretokenize_words(cap)}
    constraint = VocabConstraint(bpe, pieces)
    cfg = C1PersonConfig(vocab_size=len(bpe), clip_dim=16, d_model=32, n_heads=4, enc_layers=1, dec_layers=1, max_len=20)
    model = C1PersonCaptioner(cfg).eval()
    t = torch.randn(2, 8, 16)
    c = torch.randn(2, 8, 16)
    tr = torch.rand(2, 8, 8) * 0.3 + 0.1
    co = torch.zeros(2, cfg.coco_dim)
    with torch.no_grad():
        mem, mm, _ = model.encode_person(t, c, tr, co)
        out = decode_beam(model, mem, mm, bos=int(bpe.bos_id), eos=int(bpe.eos_id), beam=3, no_repeat=3, constraint=constraint)
    assert out.shape[0] == 2
    decoded = [bpe.decode(row.tolist()) for row in out]
    assert all(isinstance(s, str) for s in decoded)


def test_teacher_prompt_format_and_json_parser():
    prompt = USER_PROMPT_TEMPLATE.format(coco_hint="cup, laptop")
    assert "cup, laptop" in prompt
    assert '{"caption":' in prompt
    parsed = parse_teacher_json('```json\n{"caption": "A person sits holding a cup.", "clarity": "high", "objects": ["cup"], "clothing": "dark jacket"}\n```')
    assert parsed["parse_ok"] is True
    assert parsed["clarity"] == "high"
    assert parsed["objects"] == ["cup"]


def test_c1_person_gpt2_prefix_adapter_strict_causality():
    from online_lvc_pt.c1_person_gpt2 import C1PersonGPT2Config, CausalVisualPrefixAdapter

    cfg = C1PersonGPT2Config(clip_dim=16, d_vis=32, n_heads=4, enc_layers=1, lm_dim=24)
    adapter = CausalVisualPrefixAdapter(cfg).eval()
    g = torch.Generator().manual_seed(0)
    t1 = torch.randn(2, 8, 16, generator=g)
    c1 = torch.randn(2, 8, 16, generator=g)
    tr1 = torch.rand(2, 8, 8, generator=g) * 0.3 + 0.1
    co = torch.zeros(2, cfg.coco_dim)
    t2, c2, tr2 = t1.clone(), c1.clone(), tr1.clone()
    t2[:, 4:] = torch.randn(2, 4, 16, generator=g) * 5.0
    c2[:, 4:] = torch.randn(2, 4, 16, generator=g) * 5.0
    tr2[:, 4:] = torch.rand(2, 4, 8, generator=g) * 0.8 + 0.05
    with torch.no_grad():
        p1, cl1 = adapter(t1, c1, tr1, co)
        p2, _ = adapter(t2, c2, tr2, co)
    assert p1.shape == (2, 9, 24) and cl1.shape == (2, 3)
    assert float((p1[:, :4] - p2[:, :4]).abs().max().item()) < 1e-5
