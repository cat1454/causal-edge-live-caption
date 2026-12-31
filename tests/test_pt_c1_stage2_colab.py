"""CPU-only unit tests for Stage-2 Colab CPU crop recutting and T4 GPU training pipelines."""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch
from transformers import CLIPVisionConfig, CLIPVisionModel

from online_lvc_pt.c1_crop_recut import STEPS, TILE_SIZE, crop_filename, save_tube_webp
from online_lvc_pt.c1_hidden_cache import hidden_cache_paths
from online_lvc_pt.c1_person_scratch import BPECaptionTokenizer, GRUPersonCaptioner
from online_lvc_pt.c1_stage2_colab import (
    PARTS_MANIFEST_NAME,
    assert_tar_safe,
    is_valid_webp,
    pack_tar_parts,
    verify_and_unpack_tar_parts,
)
from online_lvc_pt.infra.clip_tunable import TunableClipVisionEncoder
from scripts.build_pt_c1_stage2_crops_local import (
    run_charades_cut,
    run_local_source_sync,
)
from scripts.colab_pt_c1_stage2_train_runner import (
    HIDDEN_CACHE_BUILD_MIN,
    JOB_OVERHEAD_MIN,
    extract_measured_epoch_min,
    job_extra_minutes,
    parse_jobs_spec,
    project_job_minutes,
    run_gate_pass,
    run_stage2_colab,
    should_start_job,
)
from scripts.kaggle_pt_c1_stage2_runner import Stage2Job
from scripts.supervise_colab_pt_c1_stage2_cut import (
    build_already_cut_list,
    build_cut_code_tar,
    build_cut_sources_json,
)
from scripts.supervise_colab_pt_c1_stage2_train import (
    RUNNER_DONE_NAME,
    PeriodicFetcher,
    _resolve_gate_files_local,
    build_crops_upload_parts,
    build_train_package_tar,
    build_verify_script,
    copy_to_merged,
    fetch_new_outputs,
    merge_run_outputs,
    select_downloadable_files,
    upload_all_verified,
    upload_with_retry,
    wait_for_runner_done,
    write_train_bootstrap,
)
from scripts.train_pt_c1_stage2_clip import train_stage2
from tests.fresh_process import WIN_PYTEST_CLOSURE_REASON, run_body_in_fresh_process

TINY_TILE, TINY_CLIP_DIM, TINY_POSE_DIM = 28, 32, 8


def _tiny_clip(seed: int = 0) -> TunableClipVisionEncoder:
    torch.manual_seed(seed)
    cfg = CLIPVisionConfig(
        hidden_size=TINY_CLIP_DIM,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        image_size=TINY_TILE,
        patch_size=14,
        attention_dropout=0.0,
    )
    return TunableClipVisionEncoder(CLIPVisionModel(cfg).vision_model, unfreeze_last_k=2, chunk_size=16)


def _write_fake_video(path: Path, n_frames: int = 40, w: int = 160, h: int = 120, fps: float = 10.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    for i in range(n_frames):
        frame = np.full((h, w, 3), (i * 6 + 20) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _write_synthetic_stage2_sources(tmp_path: Path) -> dict[str, Path]:
    idx_rows = [
        {"part": "tr", "i": 0, "source": "ava", "tube_id": "ava_t0", "video": "v_ava"},
        {"part": "tr", "i": 1, "source": "meva", "tube_id": "meva_t0", "video": "v_meva"},
        {"part": "tr", "i": 2, "source": "charades", "tube_id": "ch_t0", "video": "CH0.avi"},
        {"part": "tr", "i": 3, "source": "local", "tube_id": "loc_t0", "video": "loc0.avi"},
        {"part": "va", "i": 0, "source": "ava", "tube_id": "ava_v0", "video": "v_ava"},
        {"part": "va", "i": 1, "source": "meva", "tube_id": "meva_v0", "video": "v_meva"},
        {"part": "va", "i": 2, "source": "charades", "tube_id": "ch_v0", "video": "CH1.avi"},
        {"part": "va", "i": 3, "source": "local", "tube_id": "loc_v0", "video": "loc1.avi"},
        {"part": "te", "i": 0, "source": "local", "tube_id": "LOCKED_SECRET", "video": "place_F.mp4"},
    ]
    index_path = tmp_path / "index.jsonl"
    index_path.write_text("".join(json.dumps(r) + "\n" for r in idx_rows), encoding="utf-8", newline="\n")

    models = tmp_path / "models"
    models.mkdir()
    rng = np.random.default_rng(13)
    caps = [
        "A person stands quietly near the doorway.",
        "A person walks slowly across the room.",
        "A person sits down beside a wooden table.",
        "A person turns around while keeping hands empty.",
    ]

    def _split(n: int) -> dict[str, np.ndarray]:
        return {
            "t": rng.standard_normal((n, STEPS, TINY_CLIP_DIM)).astype(np.float16),
            "c": rng.standard_normal((n, STEPS, TINY_CLIP_DIM)).astype(np.float16),
            "p": rng.standard_normal((n, STEPS, TINY_POSE_DIM)).astype(np.float16),
            "tr": np.full((n, STEPS, 8), 0.4, dtype=np.float32),
            "co": np.zeros((n, 15), dtype=np.float32),
            "cl": np.arange(n, dtype=np.int64) % 3,
        }

    tr, va, te = _split(4), _split(4), _split(2)
    arrays: dict[str, np.ndarray] = {
        "ns_tight_mean": np.zeros((1, 1, TINY_CLIP_DIM), dtype=np.float32),
        "ns_tight_std": np.ones((1, 1, TINY_CLIP_DIM), dtype=np.float32),
        "ns_ctx_mean": np.zeros((1, 1, TINY_CLIP_DIM), dtype=np.float32),
        "ns_ctx_std": np.ones((1, 1, TINY_CLIP_DIM), dtype=np.float32),
        "ns_pose_mean": np.zeros((1, 1, TINY_POSE_DIM), dtype=np.float32),
        "ns_pose_std": np.ones((1, 1, TINY_POSE_DIM), dtype=np.float32),
        "va_t_raw": va["t"],
        "va_c_raw": va["c"],
        "va_p_raw": va["p"],
    }
    for sp, d in (("tr", tr), ("va", va), ("te", te)):
        for k, v in d.items():
            arrays[f"{sp}_{k}"] = v
    np.savez(models / "n4_v5_packed_cache.npz", **arrays)
    meta = {
        "mix_summary": {"train_total": 4, "fixed_val_total": 4, "locked_test_total": 2},
        "tr_caps": caps,
        "va_caps": caps,
        "te_caps": ["SECRET_LOCKED_CAPTION"] * 2,
    }
    (models / "n4_v5_packed_meta.json").write_text(json.dumps(meta), encoding="utf-8", newline="\n")

    ava_dir = tmp_path / "ava_plans"
    ava_dir.mkdir()
    ava_plan = {
        "movies": [{
            "video_id": "v_ava",
            "s3_file": "v_ava.mp4",
            "tubes": [
                {"tube_id": "ava_t0", "person_id": "p1", "ts_list": [900, 901], "boxes_norm": [[0.1, 0.1, 0.4, 0.8]] * 2},
                {"tube_id": "ava_v0", "person_id": "p2", "ts_list": [902, 903], "boxes_norm": [[0.2, 0.2, 0.5, 0.9]] * 2},
            ],
        }]
    }
    with gzip.open(ava_dir / "ava_v22_shard0.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(ava_plan, fh)

    meva_gz = tmp_path / "meva_v4_candidates.json.gz"
    meva_plan = {
        "videos": [{
            "video_id": "v_meva",
            "s3_key": "k/v_meva.avi",
            "events": [
                {"tube_id": "meva_t0", "frame_indices": list(range(STEPS)), "gt_frame_boxes": [[10.0, 10.0, 60.0, 120.0]] * STEPS},
                {"tube_id": "meva_v0", "frame_indices": list(range(STEPS)), "gt_frame_boxes": [[12.0, 12.0, 62.0, 122.0]] * STEPS},
            ],
        }]
    }
    with gzip.open(meva_gz, "wt", encoding="utf-8") as fh:
        json.dump(meva_plan, fh)

    crit = tmp_path / "CRITERIA_STAGE2.json"
    crit.write_text('{"ok": true}\n', encoding="utf-8", newline="\n")
    return {"index": index_path, "models": models, "ava": ava_dir, "meva": meva_gz, "crit": crit}


def test_tar_parts_pack_unpack_sha256_roundtrip(tmp_path: Path) -> None:
    src_dir = tmp_path / "src_files"
    rng = np.random.default_rng(101)
    entries: list[tuple[Path, str]] = []
    expected_bytes: dict[str, bytes] = {}
    for k in range(6):
        rel = f"ava/tr_{k}.webp" if k < 3 else f"meva/va_{k - 3}.webp"
        p = src_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = rng.integers(0, 256, size=(4500,), dtype=np.uint8).tobytes()
        p.write_bytes(payload)
        entries.append((p, rel))
        expected_bytes[rel] = payload

    parts_dir = tmp_path / "parts"
    manifest = pack_tar_parts(entries, parts_dir, prefix="test_part", max_part_bytes=20480)
    assert len(manifest["parts"]) >= 2
    assert manifest["total_files"] == 6
    for part in manifest["parts"]:
        pp = parts_dir / part["name"]
        assert pp.is_file()
        assert pp.stat().st_size <= 20480
        assert len(part["sha256"]) == 64

    dst_dir = tmp_path / "unpacked"
    res = verify_and_unpack_tar_parts(parts_dir, dst_dir)
    assert res["parts_verified"] == len(manifest["parts"])
    assert res["files_extracted"] == 6
    for rel, payload in expected_bytes.items():
        assert (dst_dir / rel).read_bytes() == payload

    # Corrupt 1 byte of part 0 -> sha256 verification must fail
    p0 = parts_dir / manifest["parts"][0]["name"]
    raw = bytearray(p0.read_bytes())
    raw[-1] ^= 0xFF
    p0.write_bytes(bytes(raw))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_and_unpack_tar_parts(parts_dir, tmp_path / "unpacked_bad")


def test_job_list_parsing() -> None:
    run_gate, jobs = parse_jobs_spec("gate,D_control:42,D_control:102,D_control:202,D_cliptune:42")
    assert run_gate is True
    assert [(j.arm, j.seed, j.epochs) for j in jobs] == [
        ("D_control", 42, 6),
        ("D_control", 102, 6),
        ("D_control", 202, 6),
        ("D_cliptune", 42, 6),
    ]

    run_gate2, jobs2 = parse_jobs_spec("D_cliptune:102, D_cliptune:202", epochs=4)
    assert run_gate2 is False
    assert [(j.arm, j.seed, j.epochs) for j in jobs2] == [("D_cliptune", 102, 4), ("D_cliptune", 202, 4)]

    run_gate3, jobs3 = parse_jobs_spec("gate")
    assert run_gate3 is True and jobs3 == []

    for bad in ("", "   ", "D_control:42,gate", "D_control:42,D_control:42", "B_transformer:42", "D_cliptune:abc", "D_cliptune", "D_control:-1"):
        with pytest.raises(ValueError):
            parse_jobs_spec(bad)


def test_budget_stop_rule_measured_epoch_time_and_skipped_status(tmp_path: Path) -> None:
    assert should_start_job(elapsed_min=70.0, projected_job_min=90.0, budget_min=165.0) is True
    assert should_start_job(elapsed_min=80.0, projected_job_min=90.0, budget_min=165.0) is False
    assert project_job_minutes("D_cliptune", 6, {"D_cliptune": 16.5}) == 99.0

    crops_root = tmp_path / "crops_bundle"
    (crops_root / "crops").mkdir(parents=True)
    (crops_root / "CROP_CHECK.json").write_text(json.dumps({"gate": {"decision": "PASS", "reasons": []}}), encoding="utf-8")
    np.savez(crops_root / "COSINE.npz", tr_tight=np.ones((2, STEPS), dtype=np.float32), tr_ok=np.ones((2,), dtype=bool))
    out_dir = tmp_path / "out"

    clock = [0.0]

    def _now() -> float:
        return clock[0]

    executed: list[str] = []

    hc_dir = tmp_path / "hidden"

    def _fake_exec(spec: Stage2Job, _feats: Path | None) -> tuple[int, dict[str, Any]]:
        executed.append(spec.name)
        # First D_cliptune job takes 96 min (16 min/epoch for 6 epochs) and leaves a finished bottom cache
        clock[0] += 96.0 * 60.0
        hc_dir.mkdir(exist_ok=True)
        for part in ("tr", "va"):
            hidden_cache_paths(hc_dir, part)[1].write_text("{}", encoding="utf-8")
        summary = {"arm": spec.arm, "seed": spec.seed, "minutes": 96.0, "history": [{"epoch": 6, "minutes": 96.0}]}
        (out_dir / f"{spec.name}.json").write_text(json.dumps(summary), encoding="utf-8")
        (out_dir / f"captions_{spec.name}.json").write_text("{}", encoding="utf-8")
        return 0, summary

    rc, status = run_stage2_colab(
        jobs_spec="D_cliptune:42,D_cliptune:102,D_cliptune:202",
        work=tmp_path,
        crops_root=crops_root,
        stage1_dir=tmp_path,
        out_dir=out_dir,
        budget_min=165.0,
        hidden_cache_dir=hc_dir,
        epochs=6,
        device="cpu",
        job_executor=_fake_exec,
        now_fn=_now,
    )
    assert rc == 0
    assert executed == ["D_cliptune_s42"]
    assert status["measured_epoch_min"]["D_cliptune"] == 16.0
    assert [s["job"] for s in status["skipped_jobs"]] == ["D_cliptune_s102", "D_cliptune_s202"]
    # 6 x 16 measured + 7 finalize overhead; the cache is already built so no build minutes are added
    assert all(s["projected_job_min"] == 103.0 and s["reason"] == "budget_exceeded" for s in status["skipped_jobs"])
    saved = json.loads((out_dir / "STATUS.json").read_text(encoding="utf-8"))
    assert [s["job"] for s in saved["skipped_jobs"]] == ["D_cliptune_s102", "D_cliptune_s202"]


def test_run_without_gate_refuses_when_gate_files_missing(tmp_path: Path) -> None:
    crops_root = tmp_path / "crops_empty"
    (crops_root / "crops").mkdir(parents=True)
    called: list[str] = []

    def _never_called(spec: Stage2Job, _feats: Path | None) -> tuple[int, dict[str, Any]]:
        called.append(spec.name)
        return 0, {}

    # Both CROP_CHECK.json and COSINE.npz missing
    with pytest.raises(FileNotFoundError, match="missing"):
        run_stage2_colab(
            jobs_spec="D_control:42",
            work=tmp_path,
            crops_root=crops_root,
            stage1_dir=tmp_path,
            out_dir=tmp_path / "out1",
            device="cpu",
            job_executor=_never_called,
        )
    assert called == []

    # CROP_CHECK.json present, COSINE.npz still missing
    (crops_root / "CROP_CHECK.json").write_text(json.dumps({"gate": {"decision": "PASS", "reasons": []}}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="COSINE.npz"):
        run_stage2_colab(
            jobs_spec="D_control:42",
            work=tmp_path,
            crops_root=crops_root,
            stage1_dir=tmp_path,
            out_dir=tmp_path / "out2",
            device="cpu",
            job_executor=_never_called,
        )
    assert called == []

    # Supervisor preflight also refuses before Colab allocation
    with pytest.raises(FileNotFoundError, match="missing"):
        _resolve_gate_files_local(False, crops_root, tmp_path / "merged")


def test_gate_stop_trains_nothing_and_gate_pass_reuses_frozen_features(tmp_path: Path) -> None:
    syn = _write_synthetic_stage2_sources(tmp_path)
    rng = np.random.default_rng(55)
    crops_root = tmp_path / "crops_bundle"
    for part in ("tr", "va"):
        for idx in range(4):
            t = rng.integers(0, 256, size=(STEPS, TINY_TILE, TINY_TILE, 3), dtype=np.uint8)
            c = rng.integers(0, 256, size=(STEPS, TINY_TILE, TINY_TILE, 3), dtype=np.uint8)
            save_tube_webp(crops_root / "crops" / crop_filename(part, idx), t, c)

    # 1) Gate STOP: random stored features won't match tiny CLIP -> cosine << 0.90 -> STOP, exit 2, trains nothing
    work = tmp_path / "work"
    (work / "data").mkdir(parents=True)
    (work / "output/pt_n4_v5/models").mkdir(parents=True)
    (work / "data/index_tr_va.jsonl").write_text(syn["index"].read_text(encoding="utf-8"), encoding="utf-8")
    for fn in ("n4_v5_packed_cache.npz", "n4_v5_packed_meta.json"):
        (work / "output/pt_n4_v5/models" / fn).write_bytes((syn["models"] / fn).read_bytes())

    clip_enc = _tiny_clip(seed=7)
    trained_on_stop: list[str] = []
    out_stop = tmp_path / "out_stop"
    rc_stop, st_stop = run_stage2_colab(
        jobs_spec="gate,D_control:42,D_cliptune:42",
        work=work,
        crops_root=crops_root,
        stage1_dir=tmp_path,
        out_dir=out_stop,
        device="cpu",
        gate_executor=lambda: run_gate_pass(
            index_path=work / "data/index_tr_va.jsonl",
            cache_path=work / "output/pt_n4_v5/models/n4_v5_packed_cache.npz",
            crops_root=crops_root,
            out_dir=out_stop,
            frozen_features_path=work / "frozen_stop.npz",
            device="cpu",
            tile_size=TINY_TILE,
            clip_encoder=copy.deepcopy(clip_enc),
        ),
        job_executor=lambda spec, _f: (trained_on_stop.append(spec.name) or 0, {}),
    )
    assert rc_stop == 2
    assert st_stop["gate_decision"] == "STOP"
    assert trained_on_stop == []
    assert not (work / "frozen_stop.npz").exists()
    assert (out_stop / "CROP_CHECK.json").is_file() and (out_stop / "COSINE.npz").is_file()

    # 2) Gate PASS: overwrite stored cache features with exact tiny CLIP outputs -> PASS & D_control reuses frozen npz
    from online_lvc_pt.c1_crop_dataset import (
        TubeCropDataset,
        encode_dataset_features,
        norm_tensors,
    )

    ns = {
        k: np.zeros((1, 1, TINY_CLIP_DIM), dtype=np.float32) if "mean" in k else np.ones((1, 1, TINY_CLIP_DIM), dtype=np.float32)
        for k in ("tight_mean", "tight_std", "ctx_mean", "ctx_std")
    }
    nt = norm_tensors(ns, "cpu")
    tr_t, tr_c, _ = encode_dataset_features(clip_enc, TubeCropDataset(crops_root / "crops", "tr", [0, 1, 2, 3], tile_size=TINY_TILE), nt, "cpu", batch_size=4)
    va_t, va_c, _ = encode_dataset_features(clip_enc, TubeCropDataset(crops_root / "crops", "va", [0, 1, 2, 3], tile_size=TINY_TILE), nt, "cpu", batch_size=4)
    cache_p = work / "output/pt_n4_v5/models/n4_v5_packed_cache.npz"
    with np.load(cache_p, allow_pickle=False) as z:
        upd = {k: z[k] for k in z.files}
    upd["tr_t"], upd["tr_c"] = tr_t.astype(np.float16), tr_c.astype(np.float16)
    upd["va_t"], upd["va_c"] = va_t.astype(np.float16), va_c.astype(np.float16)
    upd["va_t_raw"], upd["va_c_raw"] = va_t.astype(np.float16), va_c.astype(np.float16)
    np.savez(cache_p, **upd)

    stage1_dir = tmp_path / "stage1"
    stage1_dir.mkdir()
    meta = json.loads((work / "output/pt_n4_v5/models/n4_v5_packed_meta.json").read_text(encoding="utf-8"))
    tok = BPECaptionTokenizer.fit(meta["tr_caps"], vocab_size=300)
    mk = {"clip_dim": TINY_CLIP_DIM, "pose_dim": TINY_POSE_DIM, "d_vis": 24, "enc_hidden": 32,
          "dec_hidden": 32, "attn_dim": 16, "enc_layers": 2, "dec_layers": 2, "dropout": 0.0, "dec_dropout": 0.0}
    torch.manual_seed(42)
    gru = GRUPersonCaptioner(vocab_size=len(tok), **mk)
    torch.save({
        "arch": "A_gru", "settings": {"model_kwargs": mk},
        "state_dict_trainable": {k: v.cpu() for k, v in gru.state_dict().items()}, "tokenizer": tok.to_dict(),
    }, stage1_dir / "A_gru_s42_lr0.5_f1.pt")

    out_pass = tmp_path / "out_pass"
    frozen_p = work / "frozen_pass.npz"
    seen_feats: list[Path | None] = []

    def _run_d_control(spec: Stage2Job, feats: Path | None) -> tuple[int, dict[str, Any]]:
        seen_feats.append(feats)
        summary = train_stage2(
            spec.arm, seed=spec.seed, epochs=1, crops_dir=crops_root, stage1_dir=stage1_dir, out_dir=out_pass,
            cache_dir=work / "output/pt_n4_v5/models", batch_size=4, num_workers=0, device="cpu",
            clip_encoder=copy.deepcopy(clip_enc), tile_size=TINY_TILE, frozen_features_path=feats,
        )
        return 0, summary

    rc_pass, st_pass = run_stage2_colab(
        jobs_spec="gate,D_control:42",
        work=work,
        crops_root=crops_root,
        stage1_dir=stage1_dir,
        out_dir=out_pass,
        epochs=1,
        device="cpu",
        gate_executor=lambda: run_gate_pass(
            index_path=work / "data/index_tr_va.jsonl",
            cache_path=cache_p,
            crops_root=crops_root,
            out_dir=out_pass,
            frozen_features_path=frozen_p,
            device="cpu",
            tile_size=TINY_TILE,
            clip_encoder=copy.deepcopy(clip_enc),
        ),
        job_executor=_run_d_control,
    )
    assert rc_pass == 0
    assert st_pass["gate_decision"] == "PASS"
    assert frozen_p.is_file() and seen_feats == [frozen_p]
    assert (out_pass / "D_control_s42.json").is_file() and (out_pass / "captions_D_control_s42.json").is_file()


def _colab_code_tars_build_body(tmp_path: Path) -> None:
    """Build and unpack both Colab tars; write their closures for the verify step."""
    cut_tar, cut_closure = build_cut_code_tar(tmp_path / "stage2_cut_code.tar.gz")
    with tarfile.open(cut_tar, "r:gz") as tf:
        tf.extractall(tmp_path / "unpacked_cut", filter="data")
    syn = _write_synthetic_stage2_sources(tmp_path)
    train_tar, train_closure = build_train_package_tar(
        tmp_path / "stage2_pkg.tar",
        stage_dir=tmp_path / "train_stage",
        cache_src=syn["models"],
        criteria_path=syn["crit"],
        index_path=syn["index"],
    )
    with tarfile.open(train_tar, "r") as tf:
        tf.extractall(tmp_path / "unpacked_train", filter="data")
    closures = {"unpacked_cut": sorted(cut_closure), "unpacked_train": sorted(train_closure)}
    (tmp_path / "closures.json").write_text(json.dumps(closures), encoding="utf-8")


def test_no_secrets_and_no_locked_test_in_any_uploaded_tar(tmp_path: Path) -> None:
    syn = _write_synthetic_stage2_sources(tmp_path)

    # Step B cut tar + cut sources JSON
    cut_tar, _ = build_cut_code_tar(tmp_path / "cut_code.tar.gz")
    assert_tar_safe(cut_tar, inspect_contents=True)
    cut_sources_p = tmp_path / "cut_sources.json"
    cut_sources = build_cut_sources_json(
        cut_sources_p,
        index_path=syn["index"],
        cache_path=syn["models"] / "n4_v5_packed_cache.npz",
        ava_plans_dir=syn["ava"],
        meva_cands_path=syn["meva"],
    )
    assert "LOCKED_SECRET" not in cut_sources_p.read_text(encoding="utf-8")
    assert len(cut_sources["ava"]) == 1 and len(cut_sources["meva"]) == 1
    assert all("traj" in tb for v in cut_sources["meva"] for tb in v["tubes"])

    # Step C package tar + crops tar parts
    train_tar, _ = build_train_package_tar(
        tmp_path / "train_pkg.tar",
        stage_dir=tmp_path / "stage",
        cache_src=syn["models"],
        criteria_path=syn["crit"],
        index_path=syn["index"],
    )
    assert_tar_safe(train_tar, inspect_contents=True)

    crops_root = tmp_path / "crops_root"
    zeros = np.zeros((STEPS, TINY_TILE, TINY_TILE, 3), dtype=np.uint8)
    save_tube_webp(crops_root / "ava" / crop_filename("tr", 0), zeros, zeros)
    save_tube_webp(crops_root / "meva" / crop_filename("tr", 1), zeros, zeros)
    save_tube_webp(crops_root / "charades" / crop_filename("tr", 2), zeros, zeros)
    save_tube_webp(crops_root / "local" / crop_filename("tr", 3), zeros, zeros)
    crops_parts_dir = tmp_path / "crops_parts"
    mf = build_crops_upload_parts(crops_root, crops_parts_dir, max_part_bytes=100_000)
    assert mf["total_files"] == 4
    for part in mf["parts"]:
        assert_tar_safe(crops_parts_dir / part["name"], inspect_contents=True)

    # Guard must actively reject secrets and Locked-Test files in any tar
    bad_secret_tar = tmp_path / "bad_secret.tar"
    secret_f = tmp_path / "openai_teacher.json"
    secret_f.write_text('{"api_key": "nope"}', encoding="utf-8")
    with tarfile.open(bad_secret_tar, "w") as tf:
        tf.add(secret_f, arcname=".secrets/openai_teacher.json")
    with pytest.raises(RuntimeError, match="secret"):
        assert_tar_safe(bad_secret_tar)

    bad_te_tar = tmp_path / "bad_te.tar"
    te_f = tmp_path / "te_0.webp"
    te_f.write_bytes(b"RIFF1234WEBP")
    with tarfile.open(bad_te_tar, "w") as tf:
        tf.add(te_f, arcname="crops/te_0.webp")
    with pytest.raises(RuntimeError, match="Locked-Test"):
        assert_tar_safe(bad_te_tar)

    bad_npz_tar = tmp_path / "bad_npz.tar"
    bad_npz = tmp_path / "leak.npz"
    np.savez(bad_npz, te_t=np.ones((2, 4), dtype=np.float32))
    with tarfile.open(bad_npz_tar, "w") as tf:
        tf.add(bad_npz, arcname="output/pt_n4_v5/models/n4_v5_packed_cache.npz")
    with pytest.raises(RuntimeError, match="Locked-Test"):
        assert_tar_safe(bad_npz_tar)

    # Download size filter & output merge sanity
    to_dl, skipped = select_downloadable_files({
        "files": [
            {"name": "D_cliptune_s42.json", "size_bytes": 1000},
            {"name": "D_cliptune_s42.pt", "size_bytes": 160 * 1024 * 1024},
            {"name": "resume_D_cliptune_s42.pt", "size_bytes": 250 * 1024 * 1024},
        ]
    }, keep_ckpt=False)
    assert to_dl == ["D_cliptune_s42.json", "D_cliptune_s42.pt"]
    assert skipped == ["resume_D_cliptune_s42.pt"]
    to_dl_keep, skipped_keep = select_downloadable_files({
        "files": [{"name": "resume_D_cliptune_s42.pt", "size_bytes": 250 * 1024 * 1024}]
    }, keep_ckpt=True)
    assert to_dl_keep == ["resume_D_cliptune_s42.pt"] and skipped_keep == []

    run_out, merged_out = tmp_path / "run_out", tmp_path / "merged_out"
    run_out.mkdir()
    (run_out / "D_control_s42.json").write_text('{"ok": true}\n', encoding="utf-8")
    (run_out / "STATUS.json").write_text('{"gate_decision": "PASS"}\n', encoding="utf-8")
    merge_run_outputs(run_out, merged_out, run_id="r1")
    assert (merged_out / "D_control_s42.json").is_file()
    assert (merged_out / "STATUS_r1.json").is_file()
    assert (merged_out / "MERGED_RUNS.json").is_file()


def test_charades_source_resume_on_two_fake_videos_and_local_sync(tmp_path: Path) -> None:
    videos_dir = tmp_path / "charades_videos"
    _write_fake_video(videos_dir / "CH0.avi", n_frames=45)
    _write_fake_video(videos_dir / "CH1.avi", n_frames=45)

    idx_rows = [
        {"part": "tr", "i": 0, "source": "charades", "tube_id": "ch_tr_0", "video": "CH0.avi"},
        {"part": "va", "i": 0, "source": "charades", "tube_id": "ch_va_0", "video": "CH1.avi"},
        {"part": "tr", "i": 1, "source": "local", "tube_id": "loc_tr_1", "video": "loc.avi"},
        {"part": "te", "i": 0, "source": "charades", "tube_id": "ch_te_0", "video": "CH0.avi"},
    ]
    index_path = tmp_path / "index.jsonl"
    index_path.write_text("".join(json.dumps(r) + "\n" for r in idx_rows), encoding="utf-8", newline="\n")

    ch_man = tmp_path / "charades_v3_manifest.jsonl"
    ch_man.write_text(
        json.dumps({"tube_id": "ch_tr_0", "video_id": "CH0.avi", "start_sec": 0.5, "end_sec": 3.5, "split": "train"}) + "\n"
        + json.dumps({"tube_id": "ch_va_0", "video_id": "CH1.avi", "start_sec": 0.5, "end_sec": 3.5, "split": "val"}) + "\n"
        + json.dumps({"tube_id": "ch_te_0", "video_id": "CH0.avi", "start_sec": 0.5, "end_sec": 3.5, "split": "locked_test"}) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    cache_path = tmp_path / "n4_v5_packed_cache.npz"
    np.savez(
        cache_path,
        tr_tr=np.full((2, STEPS, 8), 0.5, dtype=np.float32),
        va_tr=np.full((1, STEPS, 8), 0.5, dtype=np.float32),
        te_tr=np.full((1, STEPS, 8), 0.5, dtype=np.float32),
    )

    crops_root = tmp_path / "CROPS_ROOT"
    st1 = run_charades_cut(
        out_root=crops_root,
        videos_dir=videos_dir,
        workers=2,
        index_path=index_path,
        cache_path=cache_path,
        charades_manifest=ch_man,
    )
    ch_dir = crops_root / "charades"
    f0, f1 = ch_dir / "tr_0.webp", ch_dir / "va_0.webp"
    assert st1["total_rows"] == 2 and st1["newly_written"] == 2 and st1["skipped_existing"] == 0 and st1["complete"] is True
    assert is_valid_webp(f0) and is_valid_webp(f1)
    assert not (ch_dir / "te_0.webp").exists()
    assert (ch_dir / "CUT_STATUS.json").is_file() and (ch_dir / "FAILED_CUTS.jsonl").is_file()

    # Corrupt f1 (0-byte), keep f0 untouched -> rerun must skip f0 and recut f1 only
    f0_bytes = f0.read_bytes()
    f0_mtime = f0.stat().st_mtime_ns
    f1.write_bytes(b"")
    st2 = run_charades_cut(
        out_root=crops_root,
        videos_dir=videos_dir,
        workers=2,
        index_path=index_path,
        cache_path=cache_path,
        charades_manifest=ch_man,
    )
    assert st2["skipped_existing"] == 1 and st2["newly_written"] == 1 and st2["complete"] is True
    assert f0.read_bytes() == f0_bytes and f0.stat().st_mtime_ns == f0_mtime
    assert is_valid_webp(f1)

    # Third run: both tiles present and valid -> skip all
    st3 = run_charades_cut(
        out_root=crops_root,
        videos_dir=videos_dir,
        workers=2,
        index_path=index_path,
        cache_path=cache_path,
        charades_manifest=ch_man,
    )
    assert st3["skipped_existing"] == 2 and st3["newly_written"] == 0 and st3["complete"] is True

    # --source local copy + resume
    local_src = tmp_path / "existing_local"
    zeros = np.zeros((STEPS, TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)
    save_tube_webp(local_src / "tr_1.webp", zeros, zeros)
    ls1 = run_local_source_sync(out_root=crops_root, local_src=local_src, workers=2, index_path=index_path, cache_path=cache_path)
    assert ls1["copied_existing"] == 1 and ls1["skipped_existing"] == 0 and ls1["complete"] is True
    ls2 = run_local_source_sync(out_root=crops_root, local_src=local_src, workers=2, index_path=index_path, cache_path=cache_path)
    assert ls2["copied_existing"] == 0 and ls2["skipped_existing"] == 1 and ls2["complete"] is True

    # Already-cut list builder for Step B --resume
    save_tube_webp(crops_root / "ava" / "tr_0.webp", zeros, zeros)
    skip_p = tmp_path / "already_cut.json"
    done = build_already_cut_list(crops_root, skip_p)
    assert done == {"ava": ["tr_0.webp"], "meva": []}
    assert PARTS_MANIFEST_NAME == "PARTS_MANIFEST.json"


def _gate_rows_and_cos(missing_va: bool) -> tuple[list[dict[str, Any]], dict, dict]:
    rows: list[dict[str, Any]] = []
    tight: dict[tuple[str, int], np.ndarray] = {}
    ctx: dict[tuple[str, int], np.ndarray] = {}
    for k, src in enumerate(("ava", "charades", "meva", "local")):
        for part in ("tr", "va"):
            rows.append({"part": part, "i": k, "source": src, "tube_id": f"{src}_{part}_{k}", "video": "v"})
            if missing_va and part == "va" and src == "charades":
                continue
            tight[(part, k)] = np.full((STEPS,), 0.999, dtype=np.float32)
            ctx[(part, k)] = np.full((STEPS,), 0.999, dtype=np.float32)
    return rows, tight, ctx


def test_gate_passes_when_every_fixed_val_crop_is_present(tmp_path: Path) -> None:
    from scripts.kaggle_pt_c1_stage2_crops_runner import merge_and_gate

    rows, tight, ctx = _gate_rows_and_cos(missing_va=False)

    check = merge_and_gate(rows, tight, ctx, tmp_path)

    assert check["gate"]["decision"] == "PASS"
    assert check["n_va_missing"] == 0


def test_gate_stops_when_a_fixed_val_crop_is_missing(tmp_path: Path) -> None:
    from scripts.kaggle_pt_c1_stage2_crops_runner import merge_and_gate

    rows, tight, ctx = _gate_rows_and_cos(missing_va=True)

    check = merge_and_gate(rows, tight, ctx, tmp_path)

    assert check["gate"]["decision"] == "STOP"
    assert "fixed_val_missing:1" in check["gate"]["reasons"]
    saved = json.loads((tmp_path / "CROP_CHECK.json").read_text(encoding="utf-8"))
    assert saved["gate"]["decision"] == "STOP"


@pytest.mark.skipif(sys.platform == "win32", reason=WIN_PYTEST_CLOSURE_REASON)
def test_colab_code_tars_isolated_import_closure(tmp_path: Path) -> None:
    # Build and verify run in separate fresh processes: building and then importing torch in a child
    # from the same Windows process hits an access violation on this machine.
    run_body_in_fresh_process('tests.test_pt_c1_stage2_colab', '_colab_code_tars_build_body', tmp_path)
    run_body_in_fresh_process('tests.fresh_process', 'verify_closures_json', tmp_path)


def _write_tiny_pkg_tar(tmp_path: Path, a_body: str) -> Path:
    src = tmp_path / "tiny_src" / "pkgx"
    src.mkdir(parents=True)
    (src / "__init__.py").write_text("", encoding="utf-8")
    (src / "a.py").write_text(a_body, encoding="utf-8")
    tar_path = tmp_path / "tiny.tar"
    with tarfile.open(tar_path, "w") as tf:
        tf.add(src, arcname="pkgx")
    return tar_path


def test_preflight_passes_when_every_module_imports(tmp_path: Path) -> None:
    from scripts.package_kaggle_pt_c1_stage2_crops import preflight_tar_imports

    tar_path = _write_tiny_pkg_tar(tmp_path, "VALUE = 1\n")

    preflight_tar_imports(tar_path, ["pkgx", "pkgx.a"], tmp_path / "scratch")


def test_preflight_raises_before_any_session_when_a_module_is_missing(tmp_path: Path) -> None:
    from scripts.package_kaggle_pt_c1_stage2_crops import preflight_tar_imports

    tar_path = _write_tiny_pkg_tar(tmp_path, "from pkgx import missing_mod  # noqa: F401\n")

    with pytest.raises(RuntimeError, match="Pre-flight import check failed"):
        preflight_tar_imports(tar_path, ["pkgx.a"], tmp_path / "scratch")


def test_split_and_join_script_rebuilds_the_exact_file(tmp_path: Path) -> None:
    import hashlib
    import subprocess

    from online_lvc_pt.c1_stage2_colab import build_join_script, split_file_chunks

    src = tmp_path / "pkg.tar"
    src.write_bytes(np.random.default_rng(0).integers(0, 256, size=2500, dtype=np.uint8).tobytes())
    expected = hashlib.sha256(src.read_bytes()).hexdigest()

    chunks = split_file_chunks(src, tmp_path / "chunks", chunk_bytes=1000)
    sizes = [c.stat().st_size for c in chunks]
    target = tmp_path / "remote" / "pkg.tar"
    marker = tmp_path / "remote" / "pkg.tar.join_ok"
    script = build_join_script(str(target), [str(c) for c in chunks], expected, str(marker))
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)

    assert sizes == [1000, 1000, 500]
    assert res.returncode == 0, res.stderr
    assert target.read_bytes() == src.read_bytes()
    assert marker.read_text(encoding="utf-8") == expected
    assert not any(c.exists() for c in chunks)


def test_join_script_refuses_a_wrong_sha256_and_writes_no_marker(tmp_path: Path) -> None:
    import subprocess

    from online_lvc_pt.c1_stage2_colab import build_join_script, split_file_chunks

    src = tmp_path / "pkg.tar"
    src.write_bytes(b"x" * 1500)
    chunks = split_file_chunks(src, tmp_path / "chunks", chunk_bytes=1000)
    marker = tmp_path / "pkg.tar.join_ok"
    script = build_join_script(str(tmp_path / "out.tar"), [str(c) for c in chunks], "0" * 64, str(marker))

    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)

    assert res.returncode != 0
    assert "sha256 mismatch" in res.stderr
    assert not marker.exists()


def test_job_extra_minutes_and_measured_epoch_ignore_cache_build() -> None:
    assert job_extra_minutes("D_cliptune", cache_ready=False) == JOB_OVERHEAD_MIN["D_cliptune"] + HIDDEN_CACHE_BUILD_MIN
    assert job_extra_minutes("D_cliptune", cache_ready=True) == JOB_OVERHEAD_MIN["D_cliptune"]
    assert job_extra_minutes("D_control", cache_ready=False) == JOB_OVERHEAD_MIN["D_control"]
    summary = {"minutes": 106.0, "hidden_cache_build_min": 34.0, "history": []}
    assert extract_measured_epoch_min(summary, 6) == 12.0
    assert extract_measured_epoch_min({"minutes": 60.0}, 6) == 10.0


class _FakeVm:
    """Fake `colab download`: the runner log grows by `growth` bytes per poll; done after `done_at` polls."""

    def __init__(self, done_at: int | None, growth: int = 10) -> None:
        self.done_at, self.growth, self.polls, self.log = done_at, growth, 0, ""

    def download(self, remote: str, local: Path) -> bool:
        if remote.endswith(RUNNER_DONE_NAME):
            self.polls += 1
            if self.done_at is not None and self.polls >= self.done_at:
                local.write_text("0", encoding="utf-8")
                return True
            return False
        self.log += "x" * self.growth
        local.write_text(self.log, encoding="utf-8")
        return True


def test_wait_for_runner_done_returns_when_marker_appears(tmp_path: Path) -> None:
    vm, clock = _FakeVm(done_at=3), [0.0]
    ok = wait_for_runner_done(
        vm.download, tmp_path / RUNNER_DONE_NAME, tmp_path / "log.txt",
        deadline=1e9, poll_sec=300.0, now_fn=lambda: clock[0], sleep_fn=lambda s: clock.__setitem__(0, clock[0] + s),
    )
    assert ok and vm.polls == 3
    assert (tmp_path / RUNNER_DONE_NAME).read_text(encoding="utf-8") == "0"


def test_wait_for_runner_done_gives_up_when_log_stalls_or_deadline_passes(tmp_path: Path) -> None:
    clock = [0.0]
    advance = lambda s: clock.__setitem__(0, clock[0] + s)
    stalled = _FakeVm(done_at=None, growth=0)
    assert not wait_for_runner_done(
        stalled.download, tmp_path / "a", tmp_path / "a.log", deadline=1e9, now_fn=lambda: clock[0], sleep_fn=advance,
    )
    assert stalled.polls == 3  # first poll sets the size, then two still polls
    busy, clock[0] = _FakeVm(done_at=None, growth=10), 0.0
    assert not wait_for_runner_done(
        busy.download, tmp_path / "b", tmp_path / "b.log", deadline=900.0, poll_sec=300.0,
        now_fn=lambda: clock[0], sleep_fn=advance,
    )
    assert busy.polls == 4  # polls at t=0, 300, 600, 900


def test_train_bootstrap_writes_runner_done_marker(tmp_path: Path) -> None:
    script = write_train_bootstrap(
        tmp_path / "b.py", jobs_spec="D_cliptune:42", budget_min=210.0, epochs=6, has_gate_dir=False,
    ).read_text(encoding="utf-8")
    assert f"'{RUNNER_DONE_NAME}').write_text(str(rc)" in script
    assert script.index(RUNNER_DONE_NAME) > script.index("rc = proc.wait()")
    compile(script, "bootstrap", "exec")


def test_upload_with_retry_retries_then_raises() -> None:
    calls: list[tuple] = []
    sleeps: list[float] = []

    def flaky(*args: str, check: bool = True) -> int:
        calls.append(args)
        return 0 if len(calls) == 3 else 1

    upload_with_retry("s", "/mnt/x", "/content/x", attempts=4, backoff_sec=30.0, run_fn=flaky, sleep_fn=sleeps.append)
    assert len(calls) == 3 and sleeps == [30.0, 60.0]
    assert calls[0] == ("upload", "-s", "s", "/mnt/x", "/content/x")

    with pytest.raises(RuntimeError, match="failed 2 times"):
        upload_with_retry("s", "/mnt/x", "/content/x", attempts=2, run_fn=lambda *a, check=True: 1, sleep_fn=lambda _s: None)


def test_upload_all_verified_resends_only_what_a_vm_reset_wiped(tmp_path: Path) -> None:
    files = []
    for i in range(3):
        f = tmp_path / f"f{i}.bin"
        f.write_bytes(b"x" * (i + 1))
        files.append((f, f"/content/d/f{i}.bin"))
    vm: dict[str, int] = {}
    log: list[str] = []
    fail_once = {"/content/d/f1.bin"}

    def upload(local: Path, remote: str) -> None:
        log.append(remote)
        if remote in fail_once:  # timeout that resets the VM and wipes earlier uploads
            fail_once.discard(remote)
            vm.clear()
            raise RuntimeError("Connection timed out")
        vm[remote] = local.stat().st_size

    upload_all_verified(
        files,
        upload_fn=upload,
        verify_fn=lambda exp: [r for r, n in exp.items() if vm.get(r) != n],
        ensure_dirs_fn=lambda: log.append("mkdir"),
    )
    assert vm == {r: f.stat().st_size for f, r in files}
    # round 1 stops at the failed f1 (f2 is not tried); round 2 re-sends all three
    assert log == ["mkdir", "/content/d/f0.bin", "/content/d/f1.bin", "mkdir", *[r for _, r in files]]


def test_upload_all_verified_raises_after_rounds(tmp_path: Path) -> None:
    f = tmp_path / "a.bin"
    f.write_bytes(b"abc")
    with pytest.raises(RuntimeError, match="after 2 rounds"):
        upload_all_verified(
            [(f, "/content/a.bin")], upload_fn=lambda _l, _r: None,
            verify_fn=lambda exp: list(exp), ensure_dirs_fn=lambda: None, rounds=2,
        )


def test_build_verify_script_lists_missing_and_wrong_size(tmp_path: Path) -> None:
    good, short = tmp_path / "good.bin", tmp_path / "short.bin"
    good.write_bytes(b"1234")
    short.write_bytes(b"12")
    marker = tmp_path / "m.json"
    expected = {str(good): 4, str(short): 4, str(tmp_path / "absent.bin"): 1}
    exec(compile(build_verify_script(expected, str(marker)), "verify", "exec"), {})  # noqa: S102
    assert sorted(json.loads(marker.read_text(encoding="utf-8"))) == sorted([str(short), str(tmp_path / "absent.bin")])


def test_fetch_new_outputs_pulls_only_new_or_changed_files(tmp_path: Path) -> None:
    run_out = tmp_path / "run"
    run_out.mkdir()
    remote: dict[str, bytes] = {}
    pulled: list[str] = []

    def publish(files: dict[str, bytes]) -> None:
        remote.update(files)
        entries = [
            {"name": n, "size_bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
            for n, b in remote.items() if n != "OUT_MANIFEST.json"
        ]
        remote["OUT_MANIFEST.json"] = json.dumps({"files": entries}).encode()

    def download(path: str, local: Path) -> bool:
        name = path.rsplit("/", 1)[1]
        if name not in remote:
            return False
        pulled.append(name)
        local.write_bytes(remote[name])
        return True

    seen: dict[str, str] = {}
    publish({"STATUS.json": b"{}", "D_cliptune_s42.json": b"a", "D_cliptune_s42.pt": b"x" * 10})
    got = fetch_new_outputs(download, run_out, seen)
    assert sorted(got) == ["D_cliptune_s42.json", "D_cliptune_s42.pt", "STATUS.json"]
    pulled.clear()
    publish({"STATUS.json": b'{"jobs": 1}', "captions_D_cliptune_s42.json": b"c"})
    got = fetch_new_outputs(download, run_out, seen)
    assert sorted(got) == ["STATUS.json", "captions_D_cliptune_s42.json"]
    assert "D_cliptune_s42.json" not in pulled
    merged = tmp_path / "merged"
    copy_to_merged(run_out, merged, got)
    assert sorted(p.name for p in merged.iterdir()) == ["captions_D_cliptune_s42.json"]


def test_fetch_new_outputs_returns_empty_when_vm_unreachable(tmp_path: Path) -> None:
    assert fetch_new_outputs(lambda _r, _l: False, tmp_path, {}) == []


def test_periodic_fetcher_survives_errors_and_stops() -> None:
    calls: list[int] = []

    def flaky() -> list[str]:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return []

    f = PeriodicFetcher(flaky, every_sec=0.01)
    f.start()
    deadline = time.monotonic() + 5.0
    while len(calls) < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    f.stop()
    assert len(calls) >= 3
