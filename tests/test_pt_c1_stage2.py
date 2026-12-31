"""CPU-only unit tests for Stage 2 CLIP top-2 fine-tuning (tiny random models, zero downloads, zero real data)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn
from transformers import CLIPVisionConfig, CLIPVisionModel

from online_lvc_pt.c1_crop_dataset import (
    TubeCropDataset,
    norm_tensors,
    select_kept_indices,
    verify_full_path_causality,
)
from online_lvc_pt.c1_crop_recut import (
    EXCLUDED_LOCAL_REL,
    STEPS,
    crop_filename,
    save_tube_webp,
)
from online_lvc_pt.c1_person_scratch import BPECaptionTokenizer, GRUPersonCaptioner
from online_lvc_pt.infra.clip_encoder import FrozenClipImageEncoder
from online_lvc_pt.infra.clip_tunable import TunableClipVisionEncoder
from scripts.compare_pt_c1_stage2 import (
    build_stage2_report,
    evaluate_stage2_verdict,
    render_markdown,
)
from scripts.kaggle_pt_c1_stage2_runner import (
    MANIFEST,
    Stage2Job,
    check_crop_gate,
    is_job_finished,
    run_stage2_waves,
    unpack_and_verify,
    wave1_job_order,
)
from scripts.package_kaggle_pt_c1_stage2 import (
    DS_SLUG,
    KERNEL_SLUG,
    PART1_KERNEL_SOURCE,
    STAGE1_KERNEL_SOURCE,
    STAGE2_ENTRYPOINTS,
    build_dataset,
    build_kernel,
)
from scripts.package_kaggle_pt_c1_stage2_crops import (
    assert_no_locked_test_in_package,
    collect_first_party_imports,
    verify_isolated_package_imports,
)
from scripts.train_pt_c1_stage2_clip import train_stage2
from tests.fresh_process import WIN_PYTEST_CLOSURE_REASON, run_body_in_fresh_process

TINY_TILE, TINY_CLIP_DIM, TINY_POSE_DIM = 28, 32, 8


def _tiny_clip_vision(seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    cfg = CLIPVisionConfig(
        hidden_size=TINY_CLIP_DIM, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, image_size=TINY_TILE, patch_size=14, attention_dropout=0.1,
    )
    return CLIPVisionModel(cfg).vision_model


def _write_fake_cache(cache_dir: Path, rng: np.random.Generator, n_tr: int, n_va: int) -> dict[str, Any]:
    caps = [
        "A person in a dark coat walks slowly across the room.",
        "A person wearing jeans sits quietly at the table.",
        "A person in a white shirt stands still near the wall.",
        "A person turns their head while holding nothing.",
    ]
    cache_dir.mkdir(parents=True)

    def _mk_split(n: int) -> dict[str, np.ndarray]:
        return {
            "t": rng.standard_normal((n, STEPS, TINY_CLIP_DIM)).astype(np.float16),
            "c": rng.standard_normal((n, STEPS, TINY_CLIP_DIM)).astype(np.float16),
            "p": rng.standard_normal((n, STEPS, TINY_POSE_DIM)).astype(np.float16),
            "tr": rng.uniform(0.1, 0.5, size=(n, STEPS, 8)).astype(np.float32),
            "co": np.zeros((n, 15), dtype=np.float32), "cl": rng.integers(0, 3, size=(n,), dtype=np.int64),
        }

    tr, va, te = _mk_split(n_tr), _mk_split(n_va), _mk_split(3)
    arrays: dict[str, np.ndarray] = {
        "ns_tight_mean": np.zeros((1, 1, TINY_CLIP_DIM), dtype=np.float32),
        "ns_tight_std": np.ones((1, 1, TINY_CLIP_DIM), dtype=np.float32),
        "ns_ctx_mean": np.zeros((1, 1, TINY_CLIP_DIM), dtype=np.float32),
        "ns_ctx_std": np.ones((1, 1, TINY_CLIP_DIM), dtype=np.float32),
        "ns_pose_mean": np.zeros((1, 1, TINY_POSE_DIM), dtype=np.float32),
        "ns_pose_std": np.ones((1, 1, TINY_POSE_DIM), dtype=np.float32),
        "va_t_raw": va["t"], "va_c_raw": va["c"], "va_p_raw": va["p"],
    }
    for sp, d in (("tr", tr), ("va", va), ("te", te)):
        for k, v in d.items():
            arrays[f"{sp}_{k}"] = v
    np.savez(cache_dir / "n4_v5_packed_cache.npz", **arrays)
    meta = {
        "mix_summary": {"train_total": n_tr, "fixed_val_total": n_va, "locked_test_total": 3},
        "tr_caps": [caps[i % len(caps)] for i in range(n_tr)],
        "va_caps": [caps[i % len(caps)] for i in range(n_va)],
        "te_caps": ["SECRET_LOCKED_CAPTION"] * 3,
    }
    (cache_dir / "n4_v5_packed_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def _make_fake_stage2_fixture(tmp_path: Path, *, n_tr: int = 6, n_va: int = 4, bad_tr: tuple[int, ...] = (1,)) -> dict[str, Path]:
    rng = np.random.default_rng(77)
    cache_dir, crops_root, stage1_dir = tmp_path / "cache", tmp_path / "part1", tmp_path / "stage1"
    stage1_dir.mkdir(parents=True)
    meta = _write_fake_cache(cache_dir, rng, n_tr, n_va)
    for part, n in (("tr", n_tr), ("va", n_va)):
        for i in range(n):
            tight = rng.integers(0, 256, size=(STEPS, TINY_TILE, TINY_TILE, 3), dtype=np.uint8)
            ctx = rng.integers(0, 256, size=(STEPS, TINY_TILE, TINY_TILE, 3), dtype=np.uint8)
            save_tube_webp(crops_root / "crops" / crop_filename(part, i), tight, ctx)
    tr_cos = np.full((n_tr, STEPS), 0.99, dtype=np.float32)
    for b in bad_tr:
        tr_cos[b] = 0.65
    va_cos = np.full((n_va, STEPS), 0.99, dtype=np.float32)
    va_cos[0] = 0.50  # Fixed-Val below 0.80 must NEVER be dropped
    np.savez(
        crops_root / "COSINE.npz", tr_tight=tr_cos, tr_ctx=tr_cos, tr_ok=np.ones((n_tr,), dtype=bool),
        va_tight=va_cos, va_ctx=va_cos, va_ok=np.ones((n_va,), dtype=bool),
    )
    (crops_root / "CROP_CHECK.json").write_text(json.dumps({"gate": {"decision": "PASS", "reasons": []}}), encoding="utf-8")
    tok = BPECaptionTokenizer.fit(meta["tr_caps"], vocab_size=300)
    mk = {"clip_dim": TINY_CLIP_DIM, "pose_dim": TINY_POSE_DIM, "d_vis": 24, "enc_hidden": 32,
          "dec_hidden": 32, "attn_dim": 16, "enc_layers": 2, "dec_layers": 2, "dropout": 0.0, "dec_dropout": 0.0}
    torch.manual_seed(42)
    gru = GRUPersonCaptioner(vocab_size=len(tok), **mk)
    torch.save({
        "arch": "A_gru", "settings": {"model_kwargs": mk},
        "state_dict_trainable": {k: v.cpu() for k, v in gru.state_dict().items()}, "tokenizer": tok.to_dict(),
    }, stage1_dir / "A_gru_s42_lr0.5_f1.pt")
    return {"cache": cache_dir, "crops": crops_root, "stage1": stage1_dir}


def test_clip_tunable_parity_grads_eval_and_checkpointing() -> None:
    vision = _tiny_clip_vision(seed=3)
    frozen = FrozenClipImageEncoder(copy.deepcopy(vision), nn.Linear(TINY_CLIP_DIM, 16, bias=False))
    tunable_ckpt = TunableClipVisionEncoder(copy.deepcopy(vision), unfreeze_last_k=2, chunk_size=3, use_checkpointing=True)
    tunable_plain = TunableClipVisionEncoder(copy.deepcopy(vision), unfreeze_last_k=2, chunk_size=3, use_checkpointing=False)

    torch.manual_seed(11)
    pix = torch.randn(5, 3, TINY_TILE, TINY_TILE)
    ref_cls = frozen.encode(pix)["cls"]
    got_cls = tunable_ckpt.encode(pix, tune=False)
    assert float((ref_cls - got_cls).abs().max().item()) < 1e-5
    assert tunable_ckpt.trainable_weight_delta() == 0.0

    tunable_ckpt.train()
    tunable_plain.train()
    assert not tunable_ckpt.vision.embeddings.training
    assert not tunable_ckpt.vision.pre_layrnorm.training
    assert all(not tunable_ckpt.vision.encoder.layers[i].training for i in (0, 1))

    loss_ckpt = tunable_ckpt.encode(pix, tune=True).pow(2).mean()
    loss_ckpt.backward()
    loss_plain = tunable_plain.encode(pix, tune=True).pow(2).mean()
    loss_plain.backward()

    for name, p in tunable_ckpt.vision.named_parameters():
        is_top = name.startswith(("encoder.layers.2.", "encoder.layers.3.", "post_layernorm."))
        if is_top:
            assert p.grad is not None and float(p.grad.abs().max().item()) > 0.0, f"Missing grad on {name}"
        else:
            assert p.grad is None, f"Unexpected grad on frozen bottom param {name}"

    for (n1, p1), (_, p2) in zip(tunable_ckpt.named_trainable_parameters(), tunable_plain.named_trainable_parameters(), strict=True):
        assert p1.grad is not None and p2.grad is not None
        assert float((p1.grad - p2.grad).abs().max().item()) < 1e-5, f"Checkpointed grad mismatch on {n1}"

    opt = torch.optim.SGD(tunable_ckpt.trainable_parameters(), lr=1e-2)
    opt.step()
    assert tunable_ckpt.trainable_weight_delta() > 0.0


def test_one_step_both_arms_cpu_bfloat16_and_dropped_tubes(tmp_path: Path) -> None:
    fx = _make_fake_stage2_fixture(tmp_path, n_tr=6, n_va=4, bad_tr=(1, 4))
    cos = fx["crops"] / "COSINE.npz"
    tr_kept, tr_drop = select_kept_indices("tr", 6, cos)
    va_kept, va_drop = select_kept_indices("va", 4, cos)
    assert tr_drop.tolist() == [1, 4] and tr_kept.tolist() == [0, 2, 3, 5]
    assert va_drop.tolist() == [] and va_kept.tolist() == [0, 1, 2, 3]

    ds = TubeCropDataset(fx["crops"] / "crops", "tr", tr_kept, tile_size=TINY_TILE)
    tiles, ridx = ds[0]
    assert tiles.shape == (2 * STEPS, TINY_TILE, TINY_TILE, 3) and tiles.dtype == torch.uint8 and ridx == 0
    with pytest.raises(ValueError, match="Locked-Test"):
        TubeCropDataset(fx["crops"] / "crops", "te", [0], tile_size=TINY_TILE)

    v_base = _tiny_clip_vision(seed=5)
    clip_tune = TunableClipVisionEncoder(copy.deepcopy(v_base), unfreeze_last_k=2, chunk_size=16, use_checkpointing=True)
    clip_ctrl = TunableClipVisionEncoder(copy.deepcopy(v_base), unfreeze_last_k=2, chunk_size=16, use_checkpointing=True)
    ctrl_before = {k: v.clone() for k, v in clip_ctrl.vision.state_dict().items()}

    out_t, out_c = tmp_path / "out_tune", tmp_path / "out_ctrl"
    sum_t = train_stage2(
        "D_cliptune", seed=42, epochs=1, crops_dir=fx["crops"], stage1_dir=fx["stage1"], out_dir=out_t,
        cache_dir=fx["cache"], batch_size=4, num_workers=0, device="cpu", amp_dt=torch.bfloat16,
        clip_encoder=clip_tune, tile_size=TINY_TILE,
    )
    sum_c = train_stage2(
        "D_control", seed=42, epochs=1, crops_dir=fx["crops"], stage1_dir=fx["stage1"], out_dir=out_c,
        cache_dir=fx["cache"], batch_size=4, num_workers=0, device="cpu", amp_dt=torch.bfloat16,
        clip_encoder=clip_ctrl, tile_size=TINY_TILE,
    )
    assert sum_t["n_train_rows"] == sum_c["n_train_rows"] == 4
    assert sum_t["dropped_train_tubes"] == sum_c["dropped_train_tubes"] == 2
    assert sum_t["trained_clip_weight_delta"] > 0.0 and sum_t["captioner_weight_delta"] > 0.0
    assert sum_c["clip_weight_delta"] == 0.0 and sum_c["captioner_weight_delta"] > 0.0
    assert all(torch.equal(ctrl_before[k], v) for k, v in clip_ctrl.vision.state_dict().items())
    caps_t = json.loads((out_t / "captions_D_cliptune_s42.json").read_text(encoding="utf-8"))
    assert len(caps_t["fixed_val"]) == 4 and set(caps_t["prefixes"]) == {str(k) for k in range(1, STEPS + 1)}


def test_full_path_causality_real_passes_and_leaking_fails() -> None:
    clip = TunableClipVisionEncoder(_tiny_clip_vision(seed=9), unfreeze_last_k=2, chunk_size=8)
    gru = GRUPersonCaptioner(
        vocab_size=64, clip_dim=TINY_CLIP_DIM, pose_dim=TINY_POSE_DIM, d_vis=24, enc_hidden=32,
        dec_hidden=32, attn_dim=16, dropout=0.0, dec_dropout=0.0,
    )
    ns = {k: np.zeros((1, 1, TINY_CLIP_DIM), dtype=np.float32) if "mean" in k else np.ones((1, 1, TINY_CLIP_DIM), dtype=np.float32)
          for k in ("tight_mean", "tight_std", "ctx_mean", "ctx_std")}
    nt = norm_tensors(ns, "cpu")
    assert verify_full_path_causality(clip, gru, nt, "cpu", tile_size=TINY_TILE, pose_dim=TINY_POSE_DIM) < 1e-5

    class _LeakingClip(nn.Module):
        def encode(self, pixels: torch.Tensor, tune: bool = False) -> torch.Tensor:
            raw = clip.encode(pixels, tune=False).view(2, 2 * STEPS, -1)
            return (raw + raw.mean(dim=1, keepdim=True)).flatten(0, 1)

    assert verify_full_path_causality(_LeakingClip(), gru, nt, "cpu", tile_size=TINY_TILE, pose_dim=TINY_POSE_DIM) > 1e-3


def test_resume_after_epoch2_matches_uninterrupted_run(tmp_path: Path) -> None:
    fx = _make_fake_stage2_fixture(tmp_path, n_tr=6, n_va=4, bad_tr=(1,))
    v0 = _tiny_clip_vision(seed=21)
    out_full, out_res = tmp_path / "full", tmp_path / "resumed"

    s_full = train_stage2(
        "D_cliptune", seed=42, epochs=4, crops_dir=fx["crops"], stage1_dir=fx["stage1"], out_dir=out_full,
        cache_dir=fx["cache"], batch_size=2, num_workers=0, device="cpu",
        clip_encoder=TunableClipVisionEncoder(copy.deepcopy(v0), chunk_size=16), tile_size=TINY_TILE,
    )
    part = train_stage2(
        "D_cliptune", seed=42, epochs=4, crops_dir=fx["crops"], stage1_dir=fx["stage1"], out_dir=out_res,
        cache_dir=fx["cache"], batch_size=2, num_workers=0, device="cpu", stop_after_epoch=2,
        clip_encoder=TunableClipVisionEncoder(copy.deepcopy(v0), chunk_size=16), tile_size=TINY_TILE,
    )
    assert part["stopped_at_epoch"] == 2
    rp = Path(part["resume_path"])
    assert rp.is_file()
    ck = torch.load(rp, map_location="cpu", weights_only=False)
    assert ck["epoch"] == 2 and len(ck["opt_sd"]["state"]) > 0

    s_res = train_stage2(
        "D_cliptune", seed=42, epochs=4, crops_dir=fx["crops"], stage1_dir=fx["stage1"], out_dir=out_res,
        cache_dir=fx["cache"], batch_size=2, num_workers=0, device="cpu",
        clip_encoder=TunableClipVisionEncoder(copy.deepcopy(v0), chunk_size=16), tile_size=TINY_TILE,
    )
    assert not rp.exists()
    assert [h["epoch"] for h in s_res["history"]] == [0, 1, 2, 3, 4]
    for h1, h2 in zip(s_full["history"][1:], s_res["history"][1:], strict=True):
        assert abs(float(h1["train_loss"]) - float(h2["train_loss"])) < 1e-4


def test_scorer_adopt_and_single_rule_rejections() -> None:
    sess = [f"s{i // 4}" for i in range(40)]
    ctrl = np.full((3, 40), 0.24, dtype=np.float64)
    tune = np.full((3, 40), 0.27, dtype=np.float64)
    base_kw: dict[str, Any] = {
        "halluc_ctrl": [12.0, 12.2, 11.8], "halluc_tune": [12.5, 12.6, 12.4],
        "causality_ctrl": [0.0, 0.0, 0.0], "causality_tune": [1e-7, 2e-7, 0.0],
        "clip_delta_ctrl": [0.0, 0.0, 0.0], "clip_delta_tune": [0.15, 0.14, 0.16], "n_boot": 500,
    }
    ok = evaluate_stage2_verdict(ctrl, tune, [24.0, 24.0, 24.0], [27.0, 27.0, 27.0], sess, **base_kw)
    assert ok["verdict"] == "ADOPT" and all(r["pass"] for r in ok["rules"].values())

    # Rule 1a: one seed negative
    r1a = evaluate_stage2_verdict(ctrl, tune, [24.0, 24.0, 24.0], [27.0, 27.0, 23.9], sess, **base_kw)
    assert r1a["verdict"] == "REJECT" and not r1a["rules"]["better_than_control"]["pass"]

    # Rule 1b: CI95 crosses zero despite positive seed means
    noisy_tune = ctrl.copy()
    noisy_tune[:, :20] += 0.05
    noisy_tune[:, 20:] -= 0.048
    r1b = evaluate_stage2_verdict(ctrl, noisy_tune, [24.0, 24.0, 24.0], [24.1, 24.1, 24.1], sess, **base_kw)
    assert r1b["verdict"] == "REJECT" and not r1b["rules"]["better_than_control"]["pass"]

    # Rule 2: hallucination > +1.0 pt
    r2 = evaluate_stage2_verdict(ctrl, tune, [24.0] * 3, [27.0] * 3, sess, **{**base_kw, "halluc_tune": [13.5, 13.5, 13.5]})
    assert r2["verdict"] == "REJECT" and not r2["rules"]["no_more_hallucination"]["pass"]

    # Rule 3: causality >= 1e-5
    r3 = evaluate_stage2_verdict(ctrl, tune, [24.0] * 3, [27.0] * 3, sess, **{**base_kw, "causality_tune": [0.0, 2e-5, 0.0]})
    assert r3["verdict"] == "REJECT" and not r3["rules"]["causal"]["pass"]

    # Rule 4: CLIP delta zero for D_cliptune or non-zero for D_control
    r4a = evaluate_stage2_verdict(ctrl, tune, [24.0] * 3, [27.0] * 3, sess, **{**base_kw, "clip_delta_tune": [0.1, 0.0, 0.1]})
    r4b = evaluate_stage2_verdict(ctrl, tune, [24.0] * 3, [27.0] * 3, sess, **{**base_kw, "clip_delta_ctrl": [0.0, 1e-4, 0.0]})
    assert r4a["verdict"] == "REJECT" and not r4a["rules"]["really_tuned"]["pass"]
    assert r4b["verdict"] == "REJECT" and not r4b["rules"]["really_tuned"]["pass"]


def test_scorer_end_to_end_markdown_and_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "scripts.eval_pt_c1_person_v5_paper_suite._tokenize",
        lambda caps_d: {k: [x["caption"] for x in v] for k, v in caps_d.items()},
    )
    models, runs = tmp_path / "models", tmp_path / "runs"
    models.mkdir()
    runs.mkdir()
    sources = ["ava_v22_qwen32b", "charades_bal", "meva_8b_bal", "local_32b"] * 2
    caps = ["a person stands quietly." for _ in sources]
    man = [
        {"caption": c, "source": s, "domain": s, "session_key": f"sk_{i}", "coco_nearby": []}
        for i, (c, s) in enumerate(zip(caps, sources, strict=True))
    ]
    (models / "n4_fixed_val_manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in man), encoding="utf-8")
    (models / "n4_v5_packed_meta.json").write_text(json.dumps({"va_caps": caps}), encoding="utf-8")
    (runs / "CROP_CHECK.json").write_text(json.dumps({
        "gate": {"decision": "PASS", "reasons": []}, "total_dropped_tr_below_080": 5,
        "by_source": {"ava": {"tubes": 100, "failed_tubes": 0, "tight_median": 0.998}},
    }), encoding="utf-8")

    for arm, pred_txt, cd in (("D_cliptune", "a person stands quietly.", 0.12), ("D_control", "a person walks away.", 0.0)):
        for sd in (42, 102, 202):
            preds = [pred_txt for _ in caps]
            (runs / f"captions_{arm}_s{sd}.json").write_text(json.dumps({
                "ms_per_person": 12.5, "fixed_val": preds, "prefixes": {str(k): preds for k in range(1, STEPS + 1)},
            }), encoding="utf-8")
            (runs / f"{arm}_s{sd}.json").write_text(json.dumps({
                "selection_score": 55.0, "best_epoch": 3, "causality_diff": 0.0, "clip_weight_delta": cd,
                "captioner_weight_delta": 1.2, "minutes": 60.0, "settings": {"epochs": 6},
            }), encoding="utf-8")

    class _FakeScorer:
        def __init__(self, m: str | list[str]) -> None:
            self.m = m

        def compute_score(self, gts: dict, res: dict) -> tuple[Any, Any]:
            arr = [1.0 if gts[i][0] == res[i][0] else 0.5 for i in range(len(gts))]
            mean = float(np.mean(arr))
            return ([mean] * len(self.m), [arr] * len(self.m)) if isinstance(self.m, list) else (mean, arr)

    fake_scorers = [(_FakeScorer(["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]), ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4"]),
                    (_FakeScorer("METEOR"), "METEOR"), (_FakeScorer("ROUGE_L"), "ROUGE_L"), (_FakeScorer("CIDEr"), "CIDEr")]
    rep = build_stage2_report(runs, models, n_boot=200, scorers=fake_scorers)
    assert rep["verdict"] == "ADOPT"
    assert set(rep["per_source_meteor"]) == {"ava", "charades", "meva", "local"}
    md = render_markdown(rep)
    assert "Verdict: **ADOPT**" in md and "Part-1 Crop Check Table" in md


def test_package_no_locked_test_and_runner_gates(tmp_path: Path) -> None:
    fx = _make_fake_stage2_fixture(tmp_path)
    crit = tmp_path / "CRITERIA_STAGE2.json"
    crit.write_text('{"ok": true}\n', encoding="utf-8")
    ds_dir, k_dir = tmp_path / "inputs" / "ds", tmp_path / "kernel"
    build_dataset(ds_dir=ds_dir, cache_src=fx["cache"], criteria_path=crit)
    assert_no_locked_test_in_package(ds_dir)
    assert list(ds_dir.rglob("*.gz")) == []
    for p in ds_dir.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".jsonl") and p.name != MANIFEST:
            assert "SECRET_LOCKED_CAPTION" not in p.read_text(encoding="utf-8")
    unpack_and_verify(ds_dir.parent, tmp_path / "unpacked")

    dm = json.loads((ds_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert dm["id"] == f"pipilegend/{DS_SLUG}" == "pipilegend/pbl6-c1-stage2-cliptune"
    assert dm["title"] == "PBL6 C1 stage2 cliptune"
    assert dm["title"].lower().replace(" ", "-") == dm["id"].split("/", 1)[1]

    build_kernel(kernel_dir=k_dir)
    assert list(k_dir.rglob("*.gz")) == []
    km = json.loads((k_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert km["id"].endswith(f"/{KERNEL_SLUG}") and km["is_private"] and km["enable_gpu"] and km["enable_internet"]
    assert km["title"] == "PBL6 PT C1 stage2 cliptune"
    assert km["title"].lower().replace(" ", "-") == km["id"].split("/", 1)[1]
    assert km["dataset_sources"] == [dm["id"]]
    assert km["kernel_sources"] == [STAGE1_KERNEL_SOURCE, PART1_KERNEL_SOURCE]

    # Wave 1 schedules D_cliptune first
    w1 = wave1_job_order(epochs=6)
    assert [j.arm for j in w1] == ["D_cliptune"] * 3 + ["D_control"] * 3

    # Runner stops if CROP_CHECK != PASS
    bad_crops = tmp_path / "bad_crops"
    bad_crops.mkdir()
    (bad_crops / "CROP_CHECK.json").write_text(json.dumps({"gate": {"decision": "STOP", "reasons": ["ava"]}}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="did not PASS"):
        run_stage2_waves(tmp_path / "run_bad", bad_crops, 7000, lambda _: {}, lambda _: {})

    # Runner stops before Wave 1 if estimated D_cliptune epoch > 25 min
    def _slow_smoke(jobs: list[Stage2Job]) -> dict[str, str]:
        out_s = tmp_path / "run_slow" / "smoke"
        payload = json.dumps({"sec_per_step": 12.0, "n_train_rows": 200, "history": [{"minutes": 2.0}]})
        for j in jobs:
            (out_s / f"{j.name}.json").write_text(payload, encoding="utf-8")
        return {j.name: "ok in 0.5 min" for j in jobs}

    with pytest.raises(RuntimeError, match="exceeds 25.0 min"):
        run_stage2_waves(tmp_path / "run_slow", fx["crops"], 7170, _slow_smoke, lambda _: {})

    done_dir = tmp_path / "done_check"
    done_dir.mkdir()
    spec = Stage2Job("D_cliptune", 42)
    assert not is_job_finished(done_dir, spec)
    (done_dir / "D_cliptune_s42.json").write_text("{}", encoding="utf-8")
    (done_dir / "captions_D_cliptune_s42.json").write_text("{}", encoding="utf-8")
    assert is_job_finished(done_dir, spec)


def _stage2_package_isolated_imports_all_closure_modules_body(tmp_path: Path) -> None:
    fx = _make_fake_stage2_fixture(tmp_path)
    crit = tmp_path / "CRITERIA_STAGE2.json"
    crit.write_text('{"ok": true}\n', encoding="utf-8")
    ds_dir = tmp_path / "pkg_stage2"
    build_dataset(ds_dir=ds_dir, cache_src=fx["cache"], criteria_path=crit)

    closure = collect_first_party_imports(STAGE2_ENTRYPOINTS)
    for expected in (
        "scratch_caption.common",
        "online_lvc_pt.infra.clip_tunable",
        "scripts.train_pt_c1_person_arch",
        "scripts.train_pt_c1_person_v5",
        "scripts.eval_pt_c1_person_v5_paper_suite",
        "scripts.densevid_eval_py3",
        "scripts.compare_pt_c1_stage2",
    ):
        assert expected in closure
        assert (ds_dir / closure[expected]).is_file()
    assert not (ds_dir / "third_party").exists()
    assert not any("soda" in p.parts for p in ds_dir.rglob("*"))

    ok = verify_isolated_package_imports(ds_dir, list(closure))
    assert ok.returncode == 0, f"Isolated import failed:\nSTDOUT:\n{ok.stdout}\nSTDERR:\n{ok.stderr}"

    (ds_dir / "scratch_caption/common.py").unlink()
    bad = verify_isolated_package_imports(ds_dir, ["scripts.fetch_meva_kf1_subset"])
    assert bad.returncode != 0 and "ModuleNotFoundError" in bad.stderr


def test_stage2_nolocal_package_runner_and_trainer_end_to_end(tmp_path: Path) -> None:
    fx = _make_fake_stage2_fixture(tmp_path, n_tr=5, n_va=3, bad_tr=(0,))
    idx_rows = [
        {"part": "tr", "i": 0, "source": "ava", "tube_id": "a0", "video": "v0"},
        {"part": "tr", "i": 1, "source": "local", "tube_id": "loc_tr1", "video": "l1.mp4"},
        {"part": "tr", "i": 2, "source": "meva", "tube_id": "m2", "video": "v2"},
        {"part": "tr", "i": 3, "source": "charades", "tube_id": "c3", "video": "v3"},
        {"part": "tr", "i": 4, "source": "local", "tube_id": "loc_tr4", "video": "l4.mp4"},
        {"part": "va", "i": 0, "source": "ava", "tube_id": "va0", "video": "v0"},
        {"part": "va", "i": 1, "source": "local", "tube_id": "loc_va1", "video": "lv1.mp4"},
        {"part": "va", "i": 2, "source": "meva", "tube_id": "vm2", "video": "v2"},
    ]
    idx_path = tmp_path / "index.jsonl"
    idx_path.write_text("".join(json.dumps(r) + "\n" for r in idx_rows), encoding="utf-8")
    crit = tmp_path / "CRITERIA_STAGE2.json"
    crit.write_text('{"ok": true}\n', encoding="utf-8")

    ds_nl = tmp_path / "inputs" / "ds_nl"
    build_dataset(ds_dir=ds_nl, cache_src=fx["cache"], criteria_path=crit, index_path=idx_path, exclude_local=True)
    work = unpack_and_verify(ds_nl.parent, tmp_path / "unpacked_nl")
    assert json.loads((work / MANIFEST).read_text(encoding="utf-8")).get("exclude_local") is True
    excl = json.loads((work / EXCLUDED_LOCAL_REL).read_text(encoding="utf-8"))
    assert excl["counts"] == {"tr": 2, "va": 1, "total": 3}
    assert excl["tr_tube_ids"] == ["loc_tr1", "loc_tr4"] and excl["va_tube_ids"] == ["loc_va1"]

    # Matching nolocal crops output (3 tr, 2 va, zero local WebPs)
    rng = np.random.default_rng(19)
    crops_nl = tmp_path / "part1_nl"
    for part, n in (("tr", 3), ("va", 2)):
        for i in range(n):
            t = rng.integers(0, 256, size=(STEPS, TINY_TILE, TINY_TILE, 3), dtype=np.uint8)
            c = rng.integers(0, 256, size=(STEPS, TINY_TILE, TINY_TILE, 3), dtype=np.uint8)
            save_tube_webp(crops_nl / "crops" / crop_filename(part, i), t, c)
    np.savez(
        crops_nl / "COSINE.npz",
        tr_tight=np.full((3, STEPS), 0.99, dtype=np.float32), tr_ctx=np.full((3, STEPS), 0.99, dtype=np.float32),
        tr_ok=np.ones((3,), dtype=bool),
        va_tight=np.full((2, STEPS), 0.99, dtype=np.float32), va_ctx=np.full((2, STEPS), 0.99, dtype=np.float32),
        va_ok=np.ones((2,), dtype=bool),
    )
    (crops_nl / "CROP_CHECK.json").write_text(
        json.dumps({"exclude_local": True, "gate": {"decision": "PASS", "reasons": []}}), encoding="utf-8"
    )
    check_crop_gate(crops_nl, expected_exclude_local=True)
    with pytest.raises(RuntimeError, match="exclude_local mismatch"):
        check_crop_gate(crops_nl, expected_exclude_local=False)
    with pytest.raises(ValueError, match="expected 5"):
        select_kept_indices("tr", 5, crops_nl / "COSINE.npz")

    v_base = _tiny_clip_vision(seed=31)
    nl_cache = work / "output/pt_n4_v5/models"
    for arm in ("D_cliptune", "D_control"):
        res = train_stage2(
            arm, seed=42, epochs=1, crops_dir=crops_nl, stage1_dir=fx["stage1"], out_dir=tmp_path / f"out_{arm}",
            cache_dir=nl_cache, batch_size=2, num_workers=0, device="cpu",
            clip_encoder=TunableClipVisionEncoder(copy.deepcopy(v_base), chunk_size=16), tile_size=TINY_TILE,
        )
        assert res["n_train_rows"] == 3 and res["n_fixed_val"] == 2 and res["dropped_train_tubes"] == 0


@pytest.mark.skipif(sys.platform == "win32", reason=WIN_PYTEST_CLOSURE_REASON)
def test_stage2_package_isolated_imports_all_closure_modules(tmp_path: Path) -> None:
    run_body_in_fresh_process('tests.test_pt_c1_stage2', '_stage2_package_isolated_imports_all_closure_modules_body', tmp_path)


def test_hidden_cache_top_only_matches_full_path_outputs_and_grads() -> None:
    from online_lvc_pt.c1_hidden_cache import CACHE_DTYPE

    vision = _tiny_clip_vision(seed=13)
    full = TunableClipVisionEncoder(copy.deepcopy(vision), unfreeze_last_k=2, chunk_size=3, use_checkpointing=True)
    cached = TunableClipVisionEncoder(copy.deepcopy(vision), unfreeze_last_k=2, chunk_size=3, use_checkpointing=True)
    torch.manual_seed(5)
    pix = torch.randn(7, 3, TINY_TILE, TINY_TILE)

    hidden = cached.encode_bottom(pix)
    assert hidden.shape[0] == 7 and not hidden.requires_grad
    ref = full.encode(pix, tune=False)
    assert float((ref - cached.encode_from_hidden(hidden, tune=False)).abs().max().item()) < 1e-6
    hid16 = torch.from_numpy(hidden.numpy().astype(CACHE_DTYPE))
    assert float((ref - cached.encode_from_hidden(hid16, tune=False)).abs().max().item()) < 5e-3

    full.train()
    cached.train()
    full.encode(pix, tune=True).pow(2).mean().backward()
    cached.encode_from_hidden(hidden, tune=True).pow(2).mean().backward()
    for (name, p1), (_, p2) in zip(full.named_trainable_parameters(), cached.named_trainable_parameters(), strict=True):
        assert p1.grad is not None and p2.grad is not None
        assert float((p1.grad - p2.grad).abs().max().item()) < 1e-6, f"grad mismatch on {name}"
    assert all(p.grad is None for n, p in cached.vision.named_parameters() if not p.requires_grad)


def test_hidden_cache_builds_reuses_and_rebuilds_on_key_change(tmp_path: Path) -> None:
    from online_lvc_pt.c1_hidden_cache import (
        build_or_load_hidden_cache,
        hidden_cache_paths,
        hidden_cache_ready,
    )

    fx = _make_fake_stage2_fixture(tmp_path, n_tr=6, n_va=4, bad_tr=(1,))
    clip = TunableClipVisionEncoder(_tiny_clip_vision(seed=4), unfreeze_last_k=2, chunk_size=8)
    ds = TubeCropDataset(fx["crops"] / "crops", "tr", [0, 2, 3, 5], tile_size=TINY_TILE)
    hc_dir, logs = tmp_path / "hc", []
    assert not hidden_cache_ready(hc_dir)

    hds, build_min = build_or_load_hidden_cache(clip, ds, hc_dir, "cpu", batch_size=3, log=logs.append)
    data_path, meta_path = hidden_cache_paths(hc_dir, "tr")
    assert build_min > 0.0 and data_path.is_file() and meta_path.is_file()
    assert not data_path.with_name(data_path.stem + ".tmp.npy").exists()
    assert len(hds) == 4 and hds.row_indices.tolist() == [0, 2, 3, 5]
    hid, ridx = hds[2]
    tiles, _ = ds[2]
    from online_lvc_pt.infra.clip_tunable import normalize_clip_tiles_tensor

    expect = clip.encode_bottom(normalize_clip_tiles_tensor(tiles))
    assert ridx == 3 and hid.dtype == torch.float16 and hid.shape == expect.shape
    assert float((hid.float() - expect).abs().max().item()) < 5e-3

    _, again = build_or_load_hidden_cache(clip, ds, hc_dir, "cpu", batch_size=3, log=logs.append)
    assert again == 0.0 and any("reuse" in m for m in logs)

    del hds  # Windows cannot replace a file that an open memmap still maps
    import gc

    gc.collect()
    ds_other = TubeCropDataset(fx["crops"] / "crops", "tr", [0, 2, 3], tile_size=TINY_TILE)
    hds2, rebuilt = build_or_load_hidden_cache(clip, ds_other, hc_dir, "cpu", batch_size=3, log=logs.append)
    assert rebuilt > 0.0 and len(hds2) == 3 and any("mismatch" in m for m in logs)
    assert not hidden_cache_ready(hc_dir)  # va cache not built yet


def test_cliptune_with_hidden_cache_tracks_pixel_path_and_records_build(tmp_path: Path) -> None:
    fx = _make_fake_stage2_fixture(tmp_path, n_tr=6, n_va=4, bad_tr=(1,))
    v0 = _tiny_clip_vision(seed=31)
    common = {"seed": 42, "epochs": 2, "crops_dir": fx["crops"], "stage1_dir": fx["stage1"], "cache_dir": fx["cache"],
              "batch_size": 2, "num_workers": 0, "device": "cpu", "tile_size": TINY_TILE}
    s_pix = train_stage2("D_cliptune", out_dir=tmp_path / "pix",
                         clip_encoder=TunableClipVisionEncoder(copy.deepcopy(v0), chunk_size=16), **common)
    s_hc = train_stage2("D_cliptune", out_dir=tmp_path / "hc_out", hidden_cache_dir=tmp_path / "hc",
                        clip_encoder=TunableClipVisionEncoder(copy.deepcopy(v0), chunk_size=16), **common)
    assert s_hc["settings"]["clip_bottom_cache"] == "float16 disk memmap"
    assert s_pix["settings"]["clip_bottom_cache"] == "none"
    assert s_hc["hidden_cache_build_min"] > 0.0 and s_pix["hidden_cache_build_min"] == 0.0
    assert s_hc["trained_clip_weight_delta"] > 0.0 and s_hc["causality_diff"] < 1e-5
    for h1, h2 in zip(s_pix["history"][1:], s_hc["history"][1:], strict=True):
        assert abs(float(h1["train_loss"]) - float(h2["train_loss"])) < 1e-2
    caps = json.loads((tmp_path / "hc_out" / "captions_D_cliptune_s42.json").read_text(encoding="utf-8"))
    assert len(caps["fixed_val"]) == 4
