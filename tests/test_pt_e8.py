"""CPU unit tests for E8 decoding-only controls (`online_lvc_pt/c1_decoding.py` & `scripts/e8_decoding_dev_pt.py`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from online_lvc_pt.c1_data import FeatureBank
from online_lvc_pt.c1_decoding import (
    DecodingConfig,
    VocabConstraint,
    build_train_vocab,
    decode_beam,
    decode_greedy,
    live_predictions_decoded,
    load_train_vocab,
    save_train_vocab,
)
from online_lvc_pt.c1_model import PAD_ID, C1Captioner, C1Config
from online_lvc_v2.bpe import BYTE_OFFSET, PureBPETokenizer, _pretokenize_words
from scripts.e8_decoding_dev_pt import (
    caption_diagnostics,
    check_greedy_sanity,
    has_invented_piece,
    has_repeated_word_trigram,
    select_variant,
)

TRAIN_CAPS = [
    "a man runs.",
    "a woman walks.",
    "the dog jumps.",
    "a man's dog runs.",
]


def _tiny_bpe() -> PureBPETokenizer:
    return PureBPETokenizer.fit(TRAIN_CAPS, vocab_size=280, min_pair_freq=1)


def _tiny_model(vocab_size: int, max_len: int = 12, prefix_len: int = 0, seed: int = 0) -> C1Captioner:
    torch.manual_seed(seed)
    cfg = C1Config(
        feat_dim=4, d_model=32, n_heads=4, enc_layers=1, dec_layers=1,
        dropout=0.0, vocab_size=vocab_size, max_len=max_len, prefix_len=prefix_len,
    )
    return C1Captioner(cfg).eval()


def _with_lm_bias(model: C1Captioner, biases: dict[int, float]) -> C1Captioner:
    """Replace untied lm_head with an explicitly biased Linear head for deterministic logit forcing."""
    head = nn.Linear(model.cfg.d_model, model.cfg.vocab_size, bias=True)
    with torch.no_grad():
        head.weight.copy_(model.lm_head.weight)
        head.bias.zero_()
        for tid, val in biases.items():
            head.bias[tid] = val
    model.lm_head = head
    return model.eval()


def _dummy_memory(model: C1Captioner, batch: int = 3, seed: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(batch, 4, model.cfg.feat_dim, generator=g)
    ages = torch.arange(4).flip(0).float().expand(batch, 4)
    mask = torch.ones(batch, 4, dtype=torch.bool)
    elapsed = torch.arange(batch, dtype=torch.float32) * 4.0
    with torch.no_grad():
        mem = model.encode(feats, ages, mask, elapsed)
    return mem, mask


def _seq_norm_logprob(
    model: C1Captioner, seq: list[int], mem: torch.Tensor, mask: torch.Tensor, eos: int, lp: float
) -> float:
    """Compute sum(log_softmax(logits)) / (gen_len ** lp) under `model` for one decoded row."""
    clean = [seq[0]]
    for tid in seq[1:]:
        if tid == PAD_ID:
            break
        clean.append(tid)
        if tid == eos:
            break
    if len(clean) <= 1:
        return float("-inf")
    tok_t = torch.tensor([clean], dtype=torch.long)
    with torch.no_grad():
        logits = model.logits(tok_t[:, :-1], mem, mask).float()
        lps = torch.log_softmax(logits, dim=-1)[0]
    total = sum(float(lps[i, tid]) for i, tid in enumerate(clean[1:]))
    return total / ((len(clean) - 1) ** lp)


def test_1_decode_greedy_without_options_matches_generate_exactly() -> None:
    model = _tiny_model(vocab_size=64, max_len=10, seed=7)
    mem, mask = _dummy_memory(model, batch=4, seed=11)
    ref = model.generate(mem, mask, bos_id=1, eos_id=2, max_len=10)
    got = decode_greedy(model, mem, mask, bos=1, eos=2, max_len=10)
    assert torch.equal(got, ref)


def test_2_vocab_constraint_blocks_invented_pieces_under_adversarial_bias() -> None:
    bpe = _tiny_bpe()
    train_vocab = {p for s in TRAIN_CAPS for p in _pretokenize_words(s)}
    constraint = VocabConstraint(bpe, train_vocab)
    # Bias heavily toward space + 'm' + forbidden 'z' so unconstrained greedy invents "mz..."
    space_id = BYTE_OFFSET + ord(" ")
    m_id = BYTE_OFFSET + ord("m")
    z_id = BYTE_OFFSET + ord("z")
    model = _with_lm_bias(_tiny_model(len(bpe), max_len=12, seed=3), {z_id: 40.0, m_id: 20.0, space_id: 10.0})
    mem, mask = _dummy_memory(model, batch=3, seed=5)

    raw_ids = decode_greedy(model, mem, mask, bos=bpe.bos_id, eos=bpe.eos_id, max_len=12)
    raw_texts = [bpe.decode(r.tolist()) for r in raw_ids]
    assert any(has_invented_piece(t, train_vocab) for t in raw_texts)

    con_ids = decode_greedy(model, mem, mask, bos=bpe.bos_id, eos=bpe.eos_id, max_len=12, constraint=constraint)
    for row in con_ids:
        text = bpe.decode(row.tolist())
        assert not has_invented_piece(text, train_vocab), f"invented piece in {text!r}"
    # Verify per-state mask caching returns the same cached tensor object.
    assert constraint.allowed_mask(b" m") is constraint.allowed_mask(b" m")


def test_3_eos_blocked_mid_piece_and_allowed_after_complete_piece() -> None:
    bpe = _tiny_bpe()
    train_vocab = {p for s in TRAIN_CAPS for p in _pretokenize_words(s)}
    constraint = VocabConstraint(bpe, train_vocab)
    assert bool(constraint.allowed_mask(b"")[bpe.eos_id])
    assert not bool(constraint.allowed_mask(b" w")[bpe.eos_id])
    assert not bool(constraint.allowed_mask(b" wom")[bpe.eos_id])
    assert bool(constraint.allowed_mask(b" woman")[bpe.eos_id])
    assert bool(constraint.allowed_mask(b".")[bpe.eos_id])

    # End-to-end: force first token to incomplete prefix `b" "` (or `b" w"`), bias EOS huge.
    space_id = BYTE_OFFSET + ord(" ")
    w_id = BYTE_OFFSET + ord("w")
    model = _with_lm_bias(_tiny_model(len(bpe), max_len=12, seed=2), {bpe.eos_id: 30.0, w_id: 10.0})
    mem, mask = _dummy_memory(model, batch=1, seed=2)
    # Start from a model that must choose `b" "` first (by overriding step 0 via bias: space > eos).
    with torch.no_grad():
        model.lm_head.bias[space_id] = 50.0  # step 0 picks `b" "`, which is incomplete!
    out = decode_greedy(model, mem, mask, bos=bpe.bos_id, eos=bpe.eos_id, max_len=12, constraint=constraint)
    toks = out[0].tolist()
    assert toks[1] == space_id
    assert toks[2] != bpe.eos_id  # EOS must be blocked right after incomplete `b" "`
    assert not has_invented_piece(bpe.decode(toks), train_vocab)


def test_4_no_repeat_3_prevents_repeated_token_trigrams() -> None:
    model = _with_lm_bias(_tiny_model(vocab_size=32, max_len=16, seed=4), {7: 40.0, 8: 20.0, 9: 15.0})
    mem, mask = _dummy_memory(model, batch=3, seed=9)
    unconstrained = decode_greedy(model, mem, mask, bos=1, eos=2, max_len=16)
    assert any(row[1:4].tolist() == [7, 7, 7] and row[4].item() == 7 for row in unconstrained)

    out = decode_greedy(model, mem, mask, bos=1, eos=2, max_len=16, no_repeat=3)
    for row in out.tolist():
        gen = [t for t in row[1:] if t not in (PAD_ID, 2)]
        trigrams = [tuple(gen[i:i + 3]) for i in range(len(gen) - 2)]
        assert len(trigrams) == len(set(trigrams)), f"repeated trigram in {gen}"


def test_5_beam_1_equals_greedy_and_beam_3_scores_at_least_greedy() -> None:
    bpe = _tiny_bpe()
    train_vocab = {p for s in TRAIN_CAPS for p in _pretokenize_words(s)}
    constraint = VocabConstraint(bpe, train_vocab)
    model = _with_lm_bias(_tiny_model(len(bpe), max_len=10, seed=13), {bpe.eos_id: 2.0})
    mem, mask = _dummy_memory(model, batch=3, seed=17)

    g_raw = decode_greedy(model, mem, mask, bos=bpe.bos_id, eos=bpe.eos_id, max_len=10)
    b1_raw = decode_beam(model, mem, mask, bos=bpe.bos_id, eos=bpe.eos_id, max_len=10, beam=1)
    assert torch.equal(b1_raw, g_raw)

    g_con = decode_greedy(
        model, mem, mask, bos=bpe.bos_id, eos=bpe.eos_id, max_len=10, constraint=constraint, no_repeat=3
    )
    b1_con = decode_beam(
        model, mem, mask, bos=bpe.bos_id, eos=bpe.eos_id, max_len=10,
        beam=1, constraint=constraint, no_repeat=3,
    )
    assert torch.equal(b1_con, g_con)

    small = _with_lm_bias(_tiny_model(vocab_size=12, max_len=10, seed=13), {2: 1.5})
    smem, smask = _dummy_memory(small, batch=3, seed=17)
    g_small = decode_greedy(small, smem, smask, bos=1, eos=2, max_len=10)
    b3 = decode_beam(small, smem, smask, bos=1, eos=2, max_len=10, beam=3, length_penalty=1.0)
    for r in range(smem.shape[0]):
        assert 2 in g_small[r].tolist() and 2 in b3[r].tolist()
        s_g = _seq_norm_logprob(small, g_small[r].tolist(), smem[r:r + 1], smask[r:r + 1], 2, 1.0)
        s_b = _seq_norm_logprob(small, b3[r].tolist(), smem[r:r + 1], smask[r:r + 1], 2, 1.0)
        assert s_b >= s_g - 1e-5


def test_6_live_predictions_decoded_grid_causality_and_prefix_rejection() -> None:
    bpe = _tiny_bpe()
    train_vocab = {p for s in TRAIN_CAPS for p in _pretokenize_words(s)}
    constraint = VocabConstraint(bpe, train_vocab)
    model = _tiny_model(len(bpe), max_len=10, seed=21)
    rng = np.random.default_rng(0)
    times = np.arange(0, 13, dtype=np.float32)
    bank = FeatureBank.from_arrays({
        "v_a": (rng.normal(size=(13, 4)).astype(np.float32), times, times.copy()),
        "v_b": (rng.normal(size=(9, 4)).astype(np.float32), times[:9], times[:9].copy()),
    })
    durations = {"v_a": 13.0, "v_b": 9.0}
    for cfg in (
        DecodingConfig(constraint=constraint, no_repeat=3),
        DecodingConfig(beam=3, constraint=constraint, no_repeat=3),
    ):
        stats: dict[str, float] = {}
        before = live_predictions_decoded(model, bank, durations, bpe, 32.0, "cpu", cfg, stats=stats)
        assert [s["timestamp"] for s in before["v_a"]] == [[0.0, 4.0], [4.0, 8.0], [8.0, 12.0], [12.0, 13.0]]
        assert [s["timestamp"] for s in before["v_b"]] == [[0.0, 4.0], [4.0, 8.0], [8.0, 9.0]]
        assert stats["n_emissions"] == 7
        bank_mut = FeatureBank.from_arrays({
            "v_a": (bank.feats["v_a"].copy(), times, times.copy()),
            "v_b": (bank.feats["v_b"].copy(), times[:9], times[:9].copy()),
        })
        bank_mut.feats["v_a"][9:] = 99.0  # mutate frames strictly after t = 8.0
        after = live_predictions_decoded(model, bank_mut, durations, bpe, 32.0, "cpu", cfg)
        assert [s["sentence"] for s in after["v_a"][:2]] == [s["sentence"] for s in before["v_a"][:2]]
        assert after["v_b"] == before["v_b"]

    prefix_model = _tiny_model(len(bpe), max_len=10, prefix_len=6, seed=0)
    with pytest.raises(ValueError, match="prefix"):
        live_predictions_decoded(prefix_model, bank, durations, bpe, 32.0, "cpu", DecodingConfig())


def test_7_train_vocab_excludes_dev_only_words() -> None:
    ann = {
        "v_tr1": {"sentences": ["a man runs.", "a dog jumps."]},
        "v_tr2": {"sentences": ["the woman walks."]},
        "v_dev1": {"sentences": ["a platypus swims gracefully."]},
    }
    vocab = build_train_vocab(ann, ["v_tr1", "v_tr2"])
    assert b" man" in vocab and b" jumps" in vocab and b"." in vocab
    assert b" platypus" not in vocab and b" gracefully" not in vocab


def test_8_diagnostics_fallback_and_decision_rule() -> None:
    vocab = {b" a", b" man", b" runs", b"."}
    preds: dict[str, list[dict[str, object]]] = {
        "v1": [
            {"timestamp": [0.0, 4.0], "sentence": "a man runs."},
            {"timestamp": [4.0, 8.0], "sentence": "a man runs."},
            {"timestamp": [8.0, 12.0], "sentence": "a man runs a man runs."},
            {"timestamp": [12.0, 16.0], "sentence": "a foldes runs."},
        ]
    }
    assert has_repeated_word_trigram("a man runs a man runs.")
    assert not has_repeated_word_trigram("a man runs.")
    diag = caption_diagnostics(preds, vocab)
    assert diag["invented_word_rate"] == pytest.approx(0.25)
    assert diag["repeated_trigram_rate"] == pytest.approx(0.25)
    assert diag["flicker"] == pytest.approx(2 / 3, abs=1e-4)

    sanity_ok = check_greedy_sanity({"ls_meteor": 11.60, "gap_meteor": 5.38}, {"ls_meteor": 11.58, "gap_meteor": 5.40})
    assert sanity_ok["ok"] is True
    sanity_bad = check_greedy_sanity({"ls_meteor": 11.40, "gap_meteor": 5.40}, {"ls_meteor": 11.58, "gap_meteor": 5.40})
    assert sanity_bad["ok"] is False

    res: dict[str, dict[str, object]] = {
        "greedy": {"ls_meteor": 11.58, "gap_meteor": 5.40, "invented_word_rate": 0.10, "ms_per_emission": 1.0},
        "greedy+vocab": {"ls_meteor": 11.65, "gap_meteor": 5.20, "invented_word_rate": 0.0, "ms_per_emission": 1.1},
        "greedy+norepeat3": {"ls_meteor": 11.70, "gap_meteor": 5.45, "invented_word_rate": 0.10, "ms_per_emission": 1.1},
        "greedy+vocab+norepeat3": {
            "ls_meteor": 11.65, "gap_meteor": 5.35, "invented_word_rate": 0.0, "ms_per_emission": 1.3
        },
        "beam3+vocab+norepeat3": {
            "ls_meteor": 11.80, "gap_meteor": 5.10, "invented_word_rate": 0.0, "ms_per_emission": 3.5
        },
    }
    chosen, accepted = select_variant(res)
    assert accepted["greedy+vocab"] is True
    assert accepted["greedy+norepeat3"] is False  # invented_word_rate not lower
    assert accepted["beam3+vocab+norepeat3"] is False  # gap drop 0.30 > 0.20
    assert chosen == "greedy+vocab"  # tie on LS-METEOR broken by lower ms_per_emission

    # Fallback triggers when no_repeat=1 bans the only continuation of an incomplete piece.
    class _MiniStub:
        bos_id, eos_id, pad_id, unk_id = 1, 2, 0, 3

        def __init__(self) -> None:
            self.id_to_bytes = {4: b" a", 5: b"a"}

        def __len__(self) -> int:
            return 6

    stub = _MiniStub()
    vc = VocabConstraint(stub, [b" aaa"])
    m = _with_lm_bias(_tiny_model(6, max_len=6, seed=0), {4: 50.0, 5: 40.0, 2: -10.0})
    mem, mask = _dummy_memory(m, batch=1, seed=0)
    stats: dict[str, int] = {}
    out = decode_greedy(m, mem, mask, bos=1, eos=2, max_len=6, constraint=vc, no_repeat=1, stats=stats)
    assert out[0].tolist() == [1, 4, 5, 2]
    assert stats.get("fallbacks", 0) == 1


def test_9_load_train_vocab_roundtrip_sha_and_eval_config(tmp_path) -> None:
    import json

    from scripts.eval_pt_c1_test import build_decoding_config

    bpe = _tiny_bpe()
    pieces = {p for s in TRAIN_CAPS for p in _pretokenize_words(s)}
    vocab_path = tmp_path / "train_vocab.json"
    saved = save_train_vocab(pieces, vocab_path)
    loaded, meta = load_train_vocab(vocab_path)
    assert loaded == pieces
    assert meta["sha256"] == saved["sha256"]

    cfg_none, _, _ = build_decoding_config(bpe, 1, 0, None, 1.0)
    assert cfg_none is None
    cfg, vp, dmeta = build_decoding_config(bpe, 3, 3, vocab_path, 1.0)
    assert cfg is not None and cfg.beam == 3 and cfg.no_repeat == 3 and cfg.constraint is not None
    assert vp == pieces and dmeta is not None and dmeta["beam"] == 3

    bad = json.loads(vocab_path.read_text(encoding="utf-8"))
    bad["sha256"] = "0" * 64
    vocab_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        load_train_vocab(vocab_path)
