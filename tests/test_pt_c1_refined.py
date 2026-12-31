"""CPU unit tests for C1-Person refinement (`word_dropout`, `length_penalty`, `use_ctx`, `c1_arch_loader`, Kaggle packaging)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from online_lvc_pt.c1_arch_loader import load_c1_person_checkpoint
from online_lvc_pt.c1_person_scratch import (
    GRUPersonCaptioner,
    TransformerPersonCaptioner,
    batched_beam_search,
)
from scripts.package_kaggle_pt_c1_refined import build_dataset
from scripts.train_pt_c1_person_arch import _load_extra_train_balanced, _make_scheduler

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("cls_kind", ["gru", "tr"])
def test_word_dropout_train_only_and_use_ctx_false(cls_kind: str) -> None:
    torch.manual_seed(7)
    if cls_kind == "gru":
        m = GRUPersonCaptioner(
            vocab_size=32, clip_dim=16, pose_dim=8, d_vis=16, enc_hidden=24, dec_hidden=24,
            attn_dim=16, dropout=0.0, dec_dropout=0.0, word_dropout=0.5, use_ctx=False,
        )
    else:
        m = TransformerPersonCaptioner(
            vocab_size=32, clip_dim=16, pose_dim=8, d_vis=16, n_heads=4,
            enc_layers=1, dec_layers=1, ffn_dim=32, dropout=0.0, dec_dropout=0.0,
            word_dropout=0.5, use_ctx=False,
        )
    t = torch.randn(2, 8, 16)
    c1 = torch.randn(2, 8, 16)
    c2 = torch.randn(2, 8, 16) * 10.0
    tr = torch.rand(2, 8, 8)
    co = torch.zeros(2, 15)
    p = torch.randn(2, 8, 8)
    ids = torch.tensor([[4, 5, 6, 7, 2], [4, 8, 9, 2, 0]], dtype=torch.long)
    msk = (ids != 0).long()

    m.eval()
    with torch.no_grad():
        pref1, _ = m.encode_prefix(t, c1, tr, co, p)
        pref2, _ = m.encode_prefix(t, c2, tr, co, p)
        torch.testing.assert_close(pref1, pref2)
        ev_a = m.sequence_nll(pref1, ids, msk, label_smoothing=0.0)
        ev_b = m.sequence_nll(pref1, ids, msk, label_smoothing=0.0)
        torch.testing.assert_close(ev_a, ev_b)

    m.train()
    torch.manual_seed(1)
    tr_a = m.sequence_nll(pref1, ids, msk, label_smoothing=0.0)
    torch.manual_seed(2)
    tr_b = m.sequence_nll(pref1, ids, msk, label_smoothing=0.0)
    assert not torch.allclose(tr_a, tr_b)


def test_length_penalty_default_matches_exact_beam() -> None:
    torch.manual_seed(3)
    m = GRUPersonCaptioner(
        vocab_size=32, clip_dim=16, pose_dim=8, d_vis=16, enc_hidden=24, dec_hidden=24,
        attn_dim=16, dropout=0.0, dec_dropout=0.0,
    ).eval()
    mem = torch.randn(2, 9, 24)
    a = batched_beam_search(m, mem, num_beams=2, max_steps=10, length_penalty=1.0)
    b = batched_beam_search(m, mem, num_beams=2, max_steps=10)
    assert a == b


def test_scheduler_warmup_increases_then_decays() -> None:
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1e-3)
    sched = _make_scheduler(opt, total_steps=100, warmup_steps=10)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        sched.step()
    assert lrs[0] < lrs[5] < lrs[9]
    assert lrs[9] > lrs[50] > lrs[99]


def test_load_existing_checkpoints_and_causality() -> None:
    candidates = [
        (ROOT / "output/pt_c1_arch/kaggle_out/out/A_gru_s42_lr0.5_f1.pt", "A_gru", True),
        (ROOT / "output/pt_c1_arch/kaggle_out/out/B_transformer_s42_lr2_f1.pt", "B_transformer", True),
        (ROOT / "output/pt_n4_v5/models/c1_person_v5_distilgpt2_s102.pt", "distilgpt2", False),
    ]
    for path, exp_arch, exp_scratch in candidates:
        if not path.is_file():
            pytest.skip(f"missing {path}")
        loaded = load_c1_person_checkpoint(path, device="cpu", verify_provenance=False)
        assert loaded.arch == exp_arch
        assert loaded.is_scratch == exp_scratch
        t1 = torch.randn(1, 8, 1024)
        c1 = torch.randn(1, 8, 1024)
        tr1 = torch.rand(1, 8, 8)
        co1 = torch.zeros(1, loaded.coco_dim)
        p1 = torch.randn(1, 8, loaded.pose_dim)
        t2, c2, tr2, p2 = t1.clone(), c1.clone(), tr1.clone(), p1.clone()
        t2[:, 4:] += 5.0
        c2[:, 4:] -= 4.0
        tr2[:, 4:] = 0.85
        p2[:, 4:] += 3.0
        with torch.no_grad():
            pr1, _ = loaded.model.encode_prefix(t1, c1, tr1, co1, p1)
            pr2, _ = loaded.model.encode_prefix(t2, c2, tr2, co1, p2)
            assert float((pr1[:, :4] - pr2[:, :4]).abs().max().item()) < 1e-5


def test_extra_train_balance_and_kaggle_strip_locked_test(tmp_path: Path) -> None:
    ex_dir = ROOT / "output/pt_c1_v9_cctvneg"
    val_manifest = ROOT / "output/pt_n4_v5/models/n4_fixed_val_manifest.jsonl"
    if ex_dir.is_dir():
        arrs, caps, stats, _ = _load_extra_train_balanced(ex_dir, val_manifest)
        assert len(caps) == len(arrs["t"])
        assert stats["n_cctv_fall_lie"] <= stats["n_cctv_walk_run"]

    # Synthetic cache to verify te_* keys are stripped in build_dataset
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    np.savez(
        cache_dir / "n4_v5_packed_cache.npz",
        tr_t=np.zeros((2, 8, 4), np.float16),
        va_t=np.zeros((2, 8, 4), np.float16),
        te_t=np.zeros((2, 8, 4), np.float16),
    )
    (cache_dir / "n4_v5_packed_meta.json").write_text(
        json.dumps({"tr_caps": ["a", "b"], "va_caps": ["c", "d"], "te_caps": ["e", "f"]}),
        encoding="utf-8",
    )
    (cache_dir / "n4_locked_test_manifest.jsonl").write_text('{"id":"secret"}\n', encoding="utf-8")
    ds = build_dataset(
        ds_dir=tmp_path / "ds",
        cache_src=cache_dir,
        include_eval_banks=False,
    )
    with np.load(ds / "output/pt_n4_v5/models/n4_v5_packed_cache.npz") as z:
        assert all(len(z[k]) == 0 for k in z.files if k.startswith("te_"))
    meta = json.loads((ds / "output/pt_n4_v5/models/n4_v5_packed_meta.json").read_text(encoding="utf-8"))
    assert meta["te_caps"] == []
    assert not (ds / "output/pt_n4_v5/models/n4_locked_test_manifest.jsonl").exists()
