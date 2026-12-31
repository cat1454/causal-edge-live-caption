"""CPU unit tests for Stage-1 architecture comparison (tiny sizes, zero downloads, CUDA_VISIBLE_DEVICES=-1)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from online_lvc_pt.c1_person_scratch import (
    NEVER_GEN_IDS,
    BPECaptionTokenizer,
    GRUPersonCaptioner,
    TransformerPersonCaptioner,
    _apply_step_penalties,
    batched_beam_search,
)
from online_lvc_v2.bpe import BOS_ID, EOS_ID, PAD_ID
from scripts.compare_pt_c1_arch import evaluate_contrast, session_bootstrap_ci
from scripts.eval_pt_c1_person_v5_paper_suite import generate
from scripts.kaggle_pt_c1_arch_runner import (
    MANIFEST,
    JobSpec,
    choose_lr_mult,
    run_all_waves,
    run_smoke_wave,
    unpack,
)
from scripts.package_kaggle_pt_c1_arch import build_dataset
from scripts.train_pt_c1_person_arch import (
    load_arch_checkpoint,
    run_stem,
    select_train_indices,
    train_arch,
)


def _tiny_models(vocab_size: int = 40) -> list[nn.Module]:
    torch.manual_seed(0)
    a = GRUPersonCaptioner(
        vocab_size=vocab_size, clip_dim=16, pose_dim=8, d_vis=24, enc_hidden=32, dec_hidden=32, attn_dim=16, dropout=0.0, dec_dropout=0.0
    )
    b = TransformerPersonCaptioner(
        vocab_size=vocab_size, clip_dim=16, pose_dim=8, d_vis=24, n_heads=4,
        enc_layers=2, dec_layers=2, ffn_dim=48, dropout=0.0, dec_dropout=0.0,
    )
    return [a.eval(), b.eval()]


def _tiny_inputs(bsz: int = 2, clip_dim: int = 16, pose_dim: int = 8) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(11)
    return (
        torch.randn(bsz, 8, clip_dim, generator=g),
        torch.randn(bsz, 8, clip_dim, generator=g),
        torch.rand(bsz, 8, 8, generator=g) * 0.4 + 0.1,
        torch.zeros(bsz, 15),
        torch.randn(bsz, 8, pose_dim, generator=g),
    )


def _write_synthetic_cache(cache_dir: Path, n_tr: int = 12, n_va: int = 6, n_te: int = 4) -> None:
    rng = np.random.default_rng(123)
    cache_dir.mkdir(parents=True, exist_ok=True)
    caps_pool = [
        "A person in a light-colored t-shirt walks slowly across the room.",
        "A person wearing a dark jacket sits quietly at the table.",
        "A person in blue jeans stands near the doorway looking forward.",
        "A person's hands rest on the counter while standing still.",
    ]

    def _mk(n: int) -> dict[str, np.ndarray]:
        return {
            "t": rng.standard_normal((n, 8, 16)).astype(np.float16),
            "c": rng.standard_normal((n, 8, 16)).astype(np.float16),
            "p": rng.standard_normal((n, 8, 8)).astype(np.float16),
            "tr": rng.uniform(0.1, 0.5, size=(n, 8, 8)).astype(np.float32),
            "co": np.zeros((n, 15), dtype=np.float32),
            "cl": rng.integers(0, 3, size=(n,), dtype=np.int64),
        }

    tr, va, te = _mk(n_tr), _mk(n_va), _mk(n_te)
    arrays: dict[str, np.ndarray] = {
        "ns_tight_mean": np.zeros((1, 1, 16), dtype=np.float32),
        "ns_tight_std": np.ones((1, 1, 16), dtype=np.float32),
        "ns_ctx_mean": np.zeros((1, 1, 16), dtype=np.float32),
        "ns_ctx_std": np.ones((1, 1, 16), dtype=np.float32),
        "ns_pose_mean": np.zeros((1, 1, 8), dtype=np.float32),
        "ns_pose_std": np.ones((1, 1, 8), dtype=np.float32),
        "va_t_raw": va["t"],
        "va_c_raw": va["c"],
        "va_p_raw": va["p"],
    }
    for sp, d in (("tr", tr), ("va", va), ("te", te)):
        for k, v in d.items():
            arrays[f"{sp}_{k}"] = v
    np.savez(cache_dir / "n4_v5_packed_cache.npz", **arrays)
    meta = {
        "mix_summary": {"train_total": n_tr, "fixed_val_total": n_va, "locked_test_total": n_te},
        "tr_caps": [caps_pool[i % len(caps_pool)] for i in range(n_tr)],
        "va_caps": [caps_pool[i % len(caps_pool)] for i in range(n_va)],
        "te_caps": [caps_pool[i % len(caps_pool)] for i in range(n_te)],
    }
    (cache_dir / "n4_v5_packed_meta.json").write_text(json.dumps(meta), encoding="utf-8")


@pytest.mark.parametrize("model_idx", [0, 1])
def test_encoder_and_decoder_causality(model_idx: int) -> None:
    model = _tiny_models()[model_idx]
    t1, c1, tr1, co1, p1 = _tiny_inputs()
    t2, c2, tr2, p2 = t1.clone(), c1.clone(), tr1.clone(), p1.clone()
    t2[:, 4:] += 3.0
    c2[:, 4:] -= 2.5
    tr2[:, 4:] = 0.9
    p2[:, 4:] += 4.0
    with torch.no_grad():
        m1, _ = model.encode_prefix(t1, c1, tr1, co1, p1)
        m2, _ = model.encode_prefix(t2, c2, tr2, co1, p2)
        assert float((m1[:, :4] - m2[:, :4]).abs().max().item()) < 1e-5
        assert float((m1[:, 4:8] - m2[:, 4:8]).abs().max().item()) > 1e-3

        tok1 = torch.tensor([[BOS_ID, 5, 6, 7, 8, 9, 10], [BOS_ID, 11, 12, 13, 14, 15, 16]])
        tok2 = tok1.clone()
        tok2[:, 4:] = torch.tensor([[20, 21, 22], [23, 24, 25]])
        lg1 = model.decode_logits(tok1, m1)
        lg2 = model.decode_logits(tok2, m1)
        assert float((lg1[:, :4] - lg2[:, :4]).abs().max().item()) < 1e-5
        assert float((lg1[:, 4:] - lg2[:, 4:]).abs().max().item()) > 1e-3


@pytest.mark.parametrize("model_idx", [0, 1])
def test_loss_decreases_on_eight_repeated_rows(model_idx: int) -> None:
    model = _tiny_models(vocab_size=300)[model_idx].train()
    tok = BPECaptionTokenizer.fit(["a person in a light-colored shirt sits quietly."] * 4, vocab_size=300)
    t, c, tr, co, p = (x.repeat(4, 1, 1) if x.ndim == 3 else x.repeat(4, 1) for x in _tiny_inputs(bsz=2))
    ids, msk = tok.encode_batch(["a person in a light-colored shirt sits quietly."] * 8, max_len=32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses: list[float] = []
    for _ in range(18):
        opt.zero_grad(set_to_none=True)
        mem, _ = model.encode_prefix(t, c, tr, co, p)
        loss = model.sequence_nll(mem, ids, msk, label_smoothing=0.05).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0] * 0.7


@pytest.mark.parametrize("model_idx", [0, 1])
def test_beam1_equals_greedy_with_same_penalties(model_idx: int) -> None:
    model = _tiny_models(vocab_size=32)[model_idx].eval()
    mem, _ = model.encode_prefix(*_tiny_inputs(bsz=3))
    beam1 = batched_beam_search(model, mem, num_beams=1, max_steps=12, repetition_penalty=1.15, no_repeat_ngram_size=3)

    greedy: list[list[int]] = []
    for r in range(mem.shape[0]):
        seq = [BOS_ID]
        for _ in range(12):
            tok_t = torch.tensor([seq], dtype=torch.long)
            lg = model.decode_logits(tok_t, mem[r : r + 1])[:, -1].float()
            lp = _apply_step_penalties(lg, [seq[1:]], 1.15, 3)
            nxt = int(lp[0].argmax().item())
            seq.append(nxt)
            if nxt == EOS_ID:
                break
        greedy.append(seq)
    assert beam1 == greedy


class _GPT2Shim:
    """Feeds a tiny GPT-2 to our beam search, conditioned on the same prefix embeddings as `generate`."""

    def __init__(self, lm: nn.Module) -> None:
        self.lm = lm

    def init_decode_state(self, memory: torch.Tensor) -> None:
        return None

    def select_decode_state(self, state: Any, indices: torch.Tensor) -> None:
        return None

    def decode_step(self, tokens: torch.Tensor, memory: torch.Tensor, state: Any) -> tuple[torch.Tensor, None]:
        emb = self.lm.transformer.wte(tokens[:, 1:])
        return self.lm(inputs_embeds=torch.cat([memory, emb], dim=1)).logits[:, -1].float(), None


@pytest.mark.parametrize("seed", range(6))
def test_beam_search_equals_hugging_face_generate(seed: int) -> None:
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=40, n_positions=64, n_embd=32, n_layer=2, n_head=2, bos_token_id=BOS_ID, eos_token_id=EOS_ID)
    lm = GPT2LMHeadModel(cfg).eval()
    with torch.no_grad():
        lm.transformer.wte.weight.mul_(12)  # peaked logits, so that some hypotheses end early
    memory = torch.randn(16, 4, 32)
    ours = batched_beam_search(_GPT2Shim(lm), memory, num_beams=2, max_steps=20)
    ref = lm.generate(
        inputs_embeds=memory, attention_mask=torch.ones(memory.shape[:2], dtype=torch.long), max_new_tokens=20, num_beams=2,
        do_sample=False, repetition_penalty=1.15, no_repeat_ngram_size=3, pad_token_id=PAD_ID, eos_token_id=EOS_ID,
        suppress_tokens=list(NEVER_GEN_IDS),
    )
    special = (PAD_ID, EOS_ID)
    assert [[t for t in row[1:] if t not in special] for row in ours] == [[t for t in row if t not in special] for row in ref.tolist()]


@pytest.mark.parametrize("model_idx", [0, 1])
def test_one_training_step_under_autocast(model_idx: int) -> None:
    model = _tiny_models(vocab_size=64)[model_idx].train()
    ids = torch.randint(4, 64, (2, 6))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mem, clg = model.encode_prefix(*_tiny_inputs(bsz=2))
        loss = model.sequence_nll(mem, ids, torch.ones_like(ids)).mean() + clg.float().sum() * 0.0
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_smoke_wave_stops_the_run_on_failure(tmp_path: Path) -> None:
    ok = run_smoke_wave(tmp_path / "a", lambda jobs: {j.name: "ok in 0.1 min" for j in jobs})
    assert len(ok) == 4
    with pytest.raises(RuntimeError, match="smoke wave failed"):
        run_smoke_wave(tmp_path / "b", lambda jobs: {j.name: "failed (1)" if "gpt2_all6" in j.name else "ok" for j in jobs})


def test_tokenizer_round_trip_hyphens_and_apostrophes() -> None:
    captions = [
        "A person in a light-colored t-shirt stands near a long-sleeved jacket.",
        "Someone's person's hand rests on a button-up coat; they don't move at ten o'clock.",
        "A blue-toned, brick-walled corridor with a 1-3 step staircase and a-b-c pattern.",
    ]
    tok = BPECaptionTokenizer.fit(captions, vocab_size=400)
    assert tok.decode(tok.encode_batch(["light-colored t-shirt"])[0][0]) == "light-colored t-shirt"
    assert tok.decode(tok.encode_batch(["person's don't o'clock"])[0][0]) == "person's don't o'clock"
    ids, msk = tok.encode_batch(captions, max_len=200)
    assert int(ids[0, 0]) != BOS_ID
    for i, cap in enumerate(captions):
        real = ids[i, msk[i] == 1].tolist()
        assert real[-1] == EOS_ID
        assert PAD_ID not in real
        dec = tok.decode(ids[i])
        for form in set(re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", cap.lower())):
            assert form in dec
    tok2 = BPECaptionTokenizer.from_dict(tok.to_dict())
    assert tok2.decode(tok2.encode_batch(["light-colored t-shirt"])[0][0]) == "light-colored t-shirt"


def test_parameter_match_a_and_b() -> None:
    a = GRUPersonCaptioner(vocab_size=2048)
    b = TransformerPersonCaptioner(vocab_size=2048)
    pa = sum(p.numel() for p in a.parameters() if p.requires_grad)
    pb = sum(p.numel() for p in b.parameters() if p.requires_grad)
    rel_diff = abs(pa - pb) / max(pa, pb)
    assert rel_diff <= 0.10, f"A={pa:,}, B={pb:,}, rel_diff={rel_diff:.3f}"


def test_nested_fractions() -> None:
    i25 = select_train_indices(7170, 0.25)
    i50 = select_train_indices(7170, 0.5)
    i100 = select_train_indices(7170, 1.0)
    assert len(i25) == round(0.25 * 7170)
    assert len(i50) == round(0.5 * 7170)
    assert len(i100) == 7170
    assert np.array_equal(i25, i50[: len(i25)])
    assert np.array_equal(i50, i100[: len(i50)])
    assert len(set(i100.tolist())) == 7170


def test_lr_choice_rule_and_ties() -> None:
    assert choose_lr_mult({0.5: 10.0, 1.0: 12.5, 2.0: 11.0}) == 1.0
    assert choose_lr_mult({0.5: 12.0, 1.0: 12.0, 2.0: 11.0}) == 0.5
    assert choose_lr_mult({0.5: 10.0, 1.0: 12.0, 2.0: 12.0}) == 1.0
    assert choose_lr_mult({0.5: 12.0, 1.0: 12.0, 2.0: 12.0}) == 0.5


def test_failed_wave1_arm_is_skipped(tmp_path: Path) -> None:
    seen: list[JobSpec] = []

    def fake_exec(jobs: list[JobSpec]) -> dict[str, str]:
        out: dict[str, str] = {}
        for spec in jobs:
            seen.append(spec)
            if spec.arch == "B_transformer" and spec.lr_mult == 2.0:
                out[spec.name] = "failed (1) in 0.1 min"
                continue
            stem = run_stem(spec.arch, spec.seed, spec.lr_mult, spec.fraction)
            score = 20.0 if spec.lr_mult == 0.5 else 15.0
            (tmp_path / f"{stem}.json").write_text(json.dumps({"selection_score": score}), encoding="utf-8")
            out[spec.name] = "ok in 0.1 min"
        return out

    rep = run_all_waves(tmp_path, fake_exec)
    assert "B_transformer" in rep["skipped_arms"]
    assert rep["chosen_lr"]["A_gru"] == 0.5
    assert rep["chosen_lr"]["C_gpt2_top2"] == 0.5
    assert rep["chosen_lr"]["C_gpt2_all6"] == 0.5
    later_b = [j for j in seen if j.arch == "B_transformer" and (j.seed != 42 or j.fraction != 1.0 or j.final)]
    assert later_b == []
    assert any(j.arch == "C_gpt2_all6" and j.seed == 202 for j in seen)


def test_package_has_no_te_rows_and_checks_criteria(tmp_path: Path) -> None:
    cache_src = tmp_path / "cache_src"
    _write_synthetic_cache(cache_src)
    with pytest.raises(FileNotFoundError):
        build_dataset(ds_dir=tmp_path / "ds_fail", cache_src=cache_src, criteria_path=tmp_path / "missing.json")
    crit = tmp_path / "CRITERIA.json"
    crit.write_text('{"stage1": {"ok": true}}\n', encoding="utf-8")
    ds = build_dataset(ds_dir=tmp_path / "ds_ok", cache_src=cache_src, criteria_path=crit)
    with np.load(ds / "output/pt_n4_v5/models/n4_v5_packed_cache.npz", allow_pickle=False) as z:
        te_keys = [k for k in z.files if k.startswith("te_")]
        assert te_keys and all(z[k].shape[0] == 0 for k in te_keys)
    meta = json.loads((ds / "output/pt_n4_v5/models/n4_v5_packed_meta.json").read_text(encoding="utf-8"))
    assert meta["te_caps"] == []
    manifest = json.loads((ds / MANIFEST).read_text(encoding="utf-8"))
    assert manifest["criteria_sha256"] == manifest["sha256"]["output/pt_c1_arch/CRITERIA.json"]
    unpack(ds.parent, tmp_path / "unpacked")


def test_bootstrap_identical_systems_is_zero() -> None:
    keys = [f"sess_{i // 4}" for i in range(40)]
    assert session_bootstrap_ci(np.zeros(40), keys, n_boot=2000, seed=0) == [0.0, 0.0]
    arr = np.linspace(0.1, 0.9, 40)
    per = np.stack([arr, arr, arr], axis=0)
    res = evaluate_contrast(per, per, [50.0, 50.0, 50.0], [50.0, 50.0, 50.0], keys, n_boot=2000, seed=0)
    assert res["mean_delta"] == 0.0
    assert res["ci95"] == [0.0, 0.0]
    assert res["claimed"] is False


@pytest.mark.parametrize("arch", ["A_gru", "B_transformer"])
def test_checkpoint_save_and_load_identical_captions(tmp_path: Path, arch: str) -> None:
    cache_dir, out_dir = tmp_path / "cache", tmp_path / "models"
    _write_synthetic_cache(cache_dir, n_tr=10, n_va=4, n_te=2)
    summary = train_arch(
        arch, seed=42, lr_mult=1.0, fraction=1.0, epochs=2, batch_size=4,
        cache_dir=cache_dir, out_dir=out_dir, device="cpu", d_vis=24, vocab_size=300,
    )
    ckpt = out_dir / summary["ckpt_name"]
    assert ckpt.is_file()
    lm1 = load_arch_checkpoint(ckpt, "cpu")
    lm2 = load_arch_checkpoint(ckpt, "cpu")
    with np.load(cache_dir / "n4_v5_packed_cache.npz", allow_pickle=False) as z:
        p1, _ = generate(lm1, z["va_t"], z["va_c"], z["va_tr"], z["va_co"], z["va_p"], "cpu")
        p2, _ = generate(lm2, z["va_t"], z["va_c"], z["va_tr"], z["va_co"], z["va_p"], "cpu")
    assert p1 == p2 and len(p1) == 4 and all(isinstance(s, str) and s for s in p1)
