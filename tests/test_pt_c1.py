"""Direction A, C1 (scene caption decoder on frozen CLIP features): data contract, causality, losses, model."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from online_lvc_pt.c1_data import (
    FeatureBank,
    build_samples,
    segment_windows,
    window_features,
)
from online_lvc_pt.c1_losses import (
    caption_jaccard,
    grounding_margin,
    pick_negatives,
    word_dropout,
)
from online_lvc_pt.c1_model import C1Captioner, C1Config

ANN = {"v_a": {"duration": 13.0, "timestamps": [[0.0, 5.0], [6.0, 13.0]], "sentences": ["a man runs.", "he stops."]}}


def test_segment_grid_matches_live_inference():
    assert segment_windows(13.0) == [(0.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 13.0)]
    assert segment_windows(8.0) == [(0.0, 4.0), (4.0, 8.0)]
    assert segment_windows(0.5) == [(0.0, 0.5)]


def test_samples_use_the_live_score_reference_set():
    samples = build_samples(ANN, ["v_a"])
    refs = {(s.seg_start, s.seg_end): s.refs for s in samples}
    assert refs[(0.0, 4.0)] == ("a man runs.",)
    assert refs[(4.0, 8.0)] == ("a man runs.", "he stops.")  # both events overlap [4, 8)
    assert refs[(12.0, 13.0)] == ("he stops.",)


def test_segments_without_any_overlapping_event_are_skipped():
    ann = {"v_b": {"duration": 12.0, "timestamps": [[0.0, 3.0]], "sentences": ["x."]}}
    assert [(s.seg_start, s.seg_end) for s in build_samples(ann, ["v_b"])] == [(0.0, 4.0)]


def _bank() -> FeatureBank:
    times = np.arange(0, 13, dtype=np.float32)
    feats = np.arange(13 * 4, dtype=np.float32).reshape(13, 4)
    return FeatureBank.from_arrays({"v_a": (feats, times, times.copy())})


def test_window_only_uses_frames_at_or_before_emission():
    f, ages = window_features(_bank(), "v_a", emit_time=8.0, window_sec=4.0)
    assert f.shape == (4, 4) and ages.tolist() == [3.0, 2.0, 1.0, 0.0]  # frames at 5, 6, 7, 8
    assert f[-1, 0] == 8 * 4  # last row is the frame at t = 8


def test_window_is_unchanged_by_future_frames():
    bank = _bank()
    before, _ = window_features(bank, "v_a", emit_time=6.0, window_sec=32.0)
    bank.feats["v_a"][7:] = -1.0
    after, _ = window_features(bank, "v_a", emit_time=6.0, window_sec=32.0)
    assert np.array_equal(before, after)


def test_word_dropout_keeps_bos_eos_and_pad():
    tok = torch.tensor([[1, 10, 11, 12, 2, 0, 0]])
    out = word_dropout(tok, p=1.0, unk_id=3, generator=torch.Generator().manual_seed(0))
    assert out.tolist() == [[1, 3, 3, 3, 2, 0, 0]]
    assert word_dropout(tok, p=0.0, unk_id=3).tolist() == tok.tolist()


def test_grounding_margin_is_zero_when_own_video_is_clearly_better():
    pos, neg = torch.tensor([1.0, 3.0]), torch.tensor([2.0, 3.0])
    loss = grounding_margin(pos, neg, margin=0.5)
    assert loss.item() == pytest.approx((0.0 + 0.5) / 2)


def test_pick_negatives_prefers_similar_window_with_a_different_caption():
    clip = torch.tensor([[1.0, 0.0], [0.99, 0.1], [0.0, 1.0], [0.98, 0.05]])
    caps = ["a man runs on a track", "a man runs on a track", "a dog swims", "a woman cooks pasta"]
    vids = ["v1", "v2", "v3", "v4"]
    neg = pick_negatives(clip, caps, vids, hard_fraction=1.0, generator=torch.Generator().manual_seed(0))
    assert neg[0].item() == 3  # most similar *different* caption (sample 1 has the same caption)
    assert all(neg[i].item() != i for i in range(4))
    assert caption_jaccard("a man runs", "a man runs") == 1.0


def test_model_shapes_nll_and_causality_of_encoder_input():
    torch.manual_seed(0)
    cfg = C1Config(feat_dim=4, d_model=32, n_heads=4, enc_layers=1, dec_layers=1, vocab_size=50, max_len=8)
    m = C1Captioner(cfg).eval()
    feats, ages = torch.randn(2, 5, 4), torch.arange(5).flip(0).float().expand(2, 5)
    mask = torch.ones(2, 5, dtype=torch.bool)
    elapsed = torch.tensor([10.0, 20.0])
    tok = torch.tensor([[1, 5, 6, 2, 0], [1, 7, 2, 0, 0]])
    mem = m.encode(feats, ages, mask, elapsed)
    assert mem.shape == (2, 5, 32)
    nll = m.sequence_nll(tok, mem, mask)
    assert nll.shape == (2,) and torch.isfinite(nll).all()
    out = m.generate(mem, mask, bos_id=1, eos_id=2, max_len=6)
    assert out.shape[0] == 2 and out.shape[1] <= 6
    feats2 = feats.clone()
    feats2[1] = torch.randn(5, 4)  # changing another sample must not change sample 0
    assert torch.allclose(m.encode(feats2, ages, mask, elapsed)[0], mem[0], atol=1e-5)


def test_knn_nearest_caption_and_causal_key():
    from scripts.e1_knn_baseline_pt import nearest_captions, window_key

    idx = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float16)
    q = np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float32)
    assert nearest_captions(idx, ["left.", "up."], q, device="cpu") == ["left.", "up."]
    bank = _bank()
    k1 = window_key(bank, "v_a", 6.0, 8.0)
    bank.feats["v_a"][7:] = 0.0
    assert np.allclose(k1, window_key(bank, "v_a", 6.0, 8.0))


def test_window_respects_frame_pts_not_just_target_time():
    times = np.array([0.0, 1.0, 2.0], np.float32)
    pts = np.array([0.0, 1.0, 2.6], np.float32)  # the frame used for t=2 is (wrongly) from the future
    bank = FeatureBank.from_arrays({"v": (np.ones((3, 2), np.float32), times, pts)})
    f, _ = window_features(bank, "v", emit_time=2.0, window_sec=8.0)
    assert f.shape[0] == 2


def test_lattice_elapsed_hides_the_video_end():
    from online_lvc_pt.c1_data import lattice_elapsed

    assert lattice_elapsed(12.0) == 12.0 and lattice_elapsed(13.0) == 12.0 and lattice_elapsed(3.9) == 0.0


def test_generate_never_emits_pad_bos_unk():
    torch.manual_seed(0)
    cfg = C1Config(feat_dim=4, d_model=32, n_heads=4, enc_layers=1, dec_layers=1, vocab_size=12, max_len=8)
    m = C1Captioner(cfg).eval()
    with torch.no_grad():
        m.lm_head.weight[[0, 1, 3]] += 50.0  # make the forbidden ids the most likely
    mask = torch.ones(2, 3, dtype=torch.bool)
    mem = m.encode(torch.randn(2, 3, 4), torch.zeros(2, 3), mask, torch.zeros(2))
    out = m.generate(mem, mask, bos_id=1, eos_id=2, max_len=6)[:, 1:]
    assert not ((out == 1) | (out == 3)).any()


# ---- E5: previous-caption prefix (masked) ----

class _StubBPE:
    """Word-level stand-in for PureBPETokenizer (same special ids and encode/decode contract)."""

    bos_id, eos_id, pad_id, unk_id = 1, 2, 0, 3

    def __init__(self, words: list[str]):
        self.vocab = {w: i + 4 for i, w in enumerate(words)}
        self.inv = {i: w for w, i in self.vocab.items()}

    def __len__(self) -> int:
        return len(self.vocab) + 4

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        core = [self.vocab.get(w, 3) for w in text.split()]
        if max_len is not None:
            core = core[: max(0, max_len - 2)]
        return [1] + core + [2]

    def decode(self, ids) -> str:
        words = []
        for i in ids:
            if int(i) == 2:
                break
            if int(i) in self.inv:
                words.append(self.inv[int(i)])
        return " ".join(words)


def test_samples_carry_the_reference_set_of_the_previous_segment():
    by_seg = {(s.seg_start, s.seg_end): s for s in build_samples(ANN, ["v_a"])}
    assert by_seg[(0.0, 4.0)].prev_refs == ()
    assert by_seg[(4.0, 8.0)].prev_refs == ("a man runs.",)
    assert by_seg[(8.0, 12.0)].prev_refs == ("a man runs.", "he stops.")
    ann = {"v_b": {"duration": 16.0, "timestamps": [[0.0, 3.0], [12.5, 16.0]], "sentences": ["x.", "y."]}}
    by_seg = {(s.seg_start, s.seg_end): s for s in build_samples(ann, ["v_b"])}
    assert by_seg[(12.0, 16.0)].prev_refs == ()  # [8, 12) overlaps no event


def _prefix_model(prefix_len: int = 6) -> C1Captioner:
    torch.manual_seed(0)
    cfg = C1Config(feat_dim=4, d_model=32, n_heads=4, enc_layers=1, dec_layers=1, vocab_size=12, max_len=8,
                   prefix_len=prefix_len)
    return C1Captioner(cfg).eval()


def test_config_without_prefix_keeps_the_c1_state_dict():
    m = C1Captioner(C1Config(feat_dim=4, d_model=32, n_heads=4, enc_layers=1, dec_layers=1, vocab_size=12))
    assert not any(k.startswith("prefix") for k in m.state_dict())
    assert C1Config().prefix_len == 0


def test_attach_prefix_appends_masked_text_memory_and_empty_prefix_equals_no_prefix():
    m = _prefix_model()
    mask = torch.tensor([[True, True, False], [True, True, True]])
    mem = m.encode(torch.randn(2, 3, 4), torch.zeros(2, 3), mask, torch.zeros(2))
    prefix = torch.tensor([[1, 5, 6, 2], [0, 0, 0, 0]])
    full, full_mask = m.attach_prefix(mem, mask, prefix)
    assert full.shape == (2, 7, 32)
    assert full_mask.tolist() == [[True, True, False, True, True, True, True],
                                  [True, True, True, False, False, False, False]]
    tok = torch.tensor([[1, 5, 2], [1, 7, 2]])
    with torch.no_grad():
        base = m.logits(tok, mem, mask)
        withp = m.logits(tok, full, full_mask)
    assert torch.allclose(withp[1], base[1], atol=1e-5)  # dropped prefix == model without prefix
    assert not torch.allclose(withp[0], base[0], atol=1e-3)


def test_attach_prefix_truncates_to_prefix_len():
    m = _prefix_model(prefix_len=3)
    mask = torch.ones(1, 2, dtype=torch.bool)
    mem = m.encode(torch.randn(1, 2, 4), torch.zeros(1, 2), mask, torch.zeros(1))
    full, full_mask = m.attach_prefix(mem, mask, torch.tensor([[1, 5, 6, 7, 2]]))
    assert full.shape == (1, 5, 32) and full_mask.shape == (1, 5)


def test_pad_prefixes_keeps_one_column_for_all_empty_batches():
    from online_lvc_pt.c1_infer import pad_prefixes

    out = pad_prefixes([[1, 5, 2], []], prefix_len=2, device="cpu")
    assert out.tolist() == [[1, 5], [0, 0]]
    assert pad_prefixes([[], []], prefix_len=4, device="cpu").tolist() == [[0], [0]]


def test_prefix_live_inference_is_sequential_and_causal():
    from online_lvc_pt.c1_infer import live_predictions

    m = _prefix_model()
    bpe = _StubBPE(["w4", "w5", "w6", "w7", "w8", "w9", "w10", "w11"])
    rng = np.random.default_rng(0)
    times = np.arange(0, 13, dtype=np.float32)
    bank = FeatureBank.from_arrays({"v_a": (rng.normal(size=(13, 4)).astype(np.float32), times, times.copy()),
                                    "v_b": (rng.normal(size=(9, 4)).astype(np.float32), times[:9], times[:9].copy())})
    durations = {"v_a": 13.0, "v_b": 9.0}
    before = live_predictions(m, bank, durations, bpe, window_sec=32.0, device="cpu")
    assert [len(before[v]) for v in ("v_a", "v_b")] == [4, 3]
    assert [s["timestamp"] for s in before["v_a"]] == [[0.0, 4.0], [4.0, 8.0], [8.0, 12.0], [12.0, 13.0]]
    bank.feats["v_a"][9:] = 5.0  # frames after t = 8 change; captions emitted at 4 s and 8 s must not
    after = live_predictions(m, bank, durations, bpe, window_sec=32.0, device="cpu")
    assert [s["sentence"] for s in after["v_a"][:2]] == [s["sentence"] for s in before["v_a"][:2]]
    assert after["v_b"] == before["v_b"]


def test_make_batch_prefix_drop_controls_the_previous_caption():
    import argparse
    import random

    from scripts.train_pt_c1 import Data, make_batch

    bpe = _StubBPE(["a", "man", "runs.", "he", "stops."])
    data = Data(_bank(), build_samples(ANN, ["v_a"]), [], {}, bpe, {})
    second = [s for s in data.train if s.seg_start == 4.0]
    args = argparse.Namespace(window_sec=32.0, max_len=8, prefix_len=6, prefix_drop=0.0)
    kept = make_batch(data, second, args, random.Random(0), "cpu")
    assert kept["prefix"].tolist() == [bpe.encode("a man runs.")]
    dropped = make_batch(data, second, args, random.Random(0), "cpu", prefix_drop=1.0)
    assert dropped["prefix"].tolist() == [[0]]
    no_prefix_args = argparse.Namespace(window_sec=32.0, max_len=8, prefix_len=0, prefix_drop=0.5)
    assert "prefix" not in make_batch(data, second, no_prefix_args, random.Random(0), "cpu")


def test_seed_choice_keeps_nomargin_unless_main_is_clearly_better():
    from scripts.summarize_pt_c1_seeds import choose

    def cfg(ls, ls_sd, gap, gap_sd):
        return {"ls_meteor": {"mean": ls, "std": ls_sd}, "gap_meteor": {"mean": gap, "std": gap_sd}}

    assert choose({"main": cfg(11.3, 0.2, 4.8, 0.2), "nomargin": cfg(11.2, 0.2, 4.8, 0.2)})[0] == "nomargin"
    assert choose({"main": cfg(11.9, 0.2, 4.8, 0.2), "nomargin": cfg(11.2, 0.2, 4.8, 0.2)})[0] == "main"
    assert choose({"main": cfg(11.0, 0.2, 5.6, 0.2), "nomargin": cfg(11.2, 0.2, 4.8, 0.2)})[0] == "main"


def test_seed_summary_treats_missing_flags_as_trainer_defaults():
    from scripts.summarize_pt_c1_seeds import _with_defaults

    old = {"seed": 1, "out_dir": "a", "lr": 3e-4}
    new = {"seed": 2, "out_dir": "b", "lr": 3e-4, "prefix_len": 0, "prefix_drop": 0.5}
    assert _with_defaults(old) == _with_defaults(new)
    assert _with_defaults({**new, "prefix_len": 40}) != _with_defaults(old)
