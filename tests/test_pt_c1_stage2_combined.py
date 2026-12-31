"""CPU-only unit and smoke tests for the combined Stage-2 Kaggle package and runner (zero downloads, zero media in working)."""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch

from online_lvc_pt.c1_crop_recut import (
    EXCLUDED_LOCAL_REL,
    FORBIDDEN_MEDIA_EXTS,
    STEPS,
    TILE_SIZE,
    crop_filename,
    load_tr_va_rows,
    save_tube_webp,
)
from scripts.kaggle_pt_c1_stage2_combined_runner import (
    FORBIDDEN_WORKING_EXTS,
    INDEX_REL,
    MANIFEST,
    run_combined,
    unpack_and_verify_packages,
)
from scripts.kaggle_pt_c1_stage2_runner import Stage2Job, wave1_job_order
from scripts.package_kaggle_pt_c1_stage2 import STAGE1_KERNEL_SOURCE
from scripts.package_kaggle_pt_c1_stage2 import build_dataset as build_stage2_dataset
from scripts.package_kaggle_pt_c1_stage2_combined import (
    COMBINED_ENTRYPOINTS,
    DS_SLUG,
    DS_TITLE,
    KERNEL_SLUG,
    KERNEL_TITLE,
    build_dataset,
    build_kernel,
)
from scripts.package_kaggle_pt_c1_stage2_crops import (
    CHARADES_DS_SLUG,
    assert_no_locked_test_in_package,
    collect_first_party_imports,
    verify_isolated_package_imports,
)
from scripts.package_kaggle_pt_c1_stage2_crops import (
    build_dataset as build_crops_dataset,
)


def _write_synthetic_combined_inputs(tmp_path: Path) -> dict[str, Path]:
    idx_rows = [
        {"part": "tr", "i": 0, "source": "ava", "tube_id": "ava_t0", "video": "v_ava"},
        {"part": "tr", "i": 1, "source": "local", "tube_id": "loc_t0", "video": "loc_tr.mp4"},
        {"part": "tr", "i": 2, "source": "meva", "tube_id": "meva_t0", "video": "v_meva"},
        {"part": "tr", "i": 3, "source": "charades", "tube_id": "ch_t0", "video": "CH0.mp4"},
        {"part": "va", "i": 0, "source": "charades", "tube_id": "ch_v0", "video": "CH0.mp4"},
        {"part": "va", "i": 1, "source": "local", "tube_id": "loc_v0", "video": "loc_va.mp4"},
        {"part": "va", "i": 2, "source": "ava", "tube_id": "ava_v0", "video": "v_ava"},
        {"part": "va", "i": 3, "source": "meva", "tube_id": "meva_v0", "video": "v_meva"},
        {"part": "te", "i": 0, "source": "local", "tube_id": "LOCKED_SECRET", "video": "place_F.mp4"},
    ]
    index_path = tmp_path / "index.jsonl"
    index_path.write_text("".join(json.dumps(r) + "\n" for r in idx_rows), encoding="utf-8")
    models = tmp_path / "models"
    models.mkdir()
    np.savez(
        models / "n4_v5_packed_cache.npz",
        ns_tight_mean=np.zeros((1, 1, 1024), dtype=np.float32), ns_tight_std=np.ones((1, 1, 1024), dtype=np.float32),
        ns_ctx_mean=np.zeros((1, 1, 1024), dtype=np.float32), ns_ctx_std=np.ones((1, 1, 1024), dtype=np.float32),
        ns_pose_mean=np.zeros((1, 1, 93), dtype=np.float32), ns_pose_std=np.ones((1, 1, 93), dtype=np.float32),
        tr_t=np.zeros((4, STEPS, 1024), dtype=np.float16), tr_c=np.zeros((4, STEPS, 1024), dtype=np.float16),
        tr_p=np.zeros((4, STEPS, 93), dtype=np.float16), tr_tr=np.full((4, STEPS, 8), 0.5, dtype=np.float32),
        tr_co=np.zeros((4, 15), dtype=np.float32), tr_cl=np.zeros((4,), dtype=np.int64),
        va_t_raw=np.zeros((4, STEPS, 1024), dtype=np.float16), va_c_raw=np.zeros((4, STEPS, 1024), dtype=np.float16),
        va_p_raw=np.zeros((4, STEPS, 93), dtype=np.float16), va_t=np.zeros((4, STEPS, 1024), dtype=np.float16),
        va_c=np.zeros((4, STEPS, 1024), dtype=np.float16), va_p=np.zeros((4, STEPS, 93), dtype=np.float16),
        va_tr=np.full((4, STEPS, 8), 0.5, dtype=np.float32), va_co=np.zeros((4, 15), dtype=np.float32),
        va_cl=np.zeros((4,), dtype=np.int64),
        te_t=np.ones((2, STEPS, 1024), dtype=np.float16), te_tr=np.ones((2, STEPS, 8), dtype=np.float32),
    )
    meta = {
        "mix_summary": {"train_total": 4, "fixed_val_total": 4, "locked_test_total": 2},
        "tr_caps": ["a person stands.", "a person walks.", "a person sits.", "a person turns."],
        "va_caps": ["a person turns.", "a person stands.", "a person walks.", "a person sits."],
        "te_caps": ["LOCKED_CAPTION"] * 2,
    }
    (models / "n4_v5_packed_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    ava_dir = tmp_path / "ava_plans"
    ava_dir.mkdir()
    with gzip.open(ava_dir / "ava_v22_shard0.json.gz", "wt", encoding="utf-8") as fh:
        json.dump({"movies": [{"video_id": "v_ava", "s3_file": "v_ava.mp4", "tubes": [
            {"tube_id": "ava_t0", "person_id": "p1", "ts_list": [900, 901], "boxes_norm": [[0.1, 0.1, 0.4, 0.8]] * 2},
            {"tube_id": "ava_v0", "person_id": "p2", "ts_list": [902, 903], "boxes_norm": [[0.2, 0.2, 0.5, 0.9]] * 2},
        ]}]}, fh)
    meva_gz = tmp_path / "meva_v4_candidates.json.gz"
    with gzip.open(meva_gz, "wt", encoding="utf-8") as fh:
        json.dump({"videos": [{"video_id": "v_meva", "s3_key": "k/v.avi", "events": [
            {"tube_id": "meva_t0", "frame_indices": list(range(STEPS)), "gt_frame_boxes": [[10.0, 10.0, 60.0, 120.0]] * STEPS},
            {"tube_id": "meva_v0", "frame_indices": list(range(STEPS)), "gt_frame_boxes": [[10.0, 10.0, 60.0, 120.0]] * STEPS},
        ]}]}, fh)
    ch_man = tmp_path / "charades_v3_manifest.jsonl"
    ch_man.write_text(
        json.dumps({"tube_id": "ch_t0", "video_id": "CH0.mp4", "start_sec": 0.2, "end_sec": 2.0, "split": "train"}) + "\n"
        + json.dumps({"tube_id": "ch_v0", "video_id": "CH0.mp4", "start_sec": 0.2, "end_sec": 2.0, "split": "val"}) + "\n",
        encoding="utf-8",
    )
    crit = tmp_path / "CRITERIA_STAGE2.json"
    crit.write_text('{"ok": true}\n', encoding="utf-8")
    return {"index": index_path, "models": models, "ava": ava_dir, "meva": meva_gz, "ch": ch_man, "crit": crit}


def _write_tiny_charades_mp4(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(30):
        writer.write(np.full((120, 160, 3), (i * 7) % 255, dtype=np.uint8))
    writer.release()


def _make_fake_inputs_tree(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    inp = _write_synthetic_combined_inputs(tmp_path)
    inputs_root = tmp_path / "kaggle_input"
    ds_dir = inputs_root / "combined_ds"
    build_dataset(
        ds_dir=ds_dir, index_path=inp["index"], models_src=inp["models"], ava_plans_dir=inp["ava"],
        meva_cands_path=inp["meva"], charades_manifest=inp["ch"], criteria_path=inp["crit"],
    )
    # Keep AVA and MEVA empty in stage2_sources so cut_all_remote_sources makes zero network calls while Charades cuts real WebPs.
    src_path = ds_dir / "data/stage2_sources.json"
    sources = json.loads(src_path.read_text(encoding="utf-8"))
    sources["ava"], sources["meva"] = [], []
    src_path.write_text(json.dumps(sources) + "\n", encoding="utf-8", newline="\n")
    mf = json.loads((ds_dir / MANIFEST).read_text(encoding="utf-8"))
    import hashlib

    mf["sha256"]["data/stage2_sources.json"] = hashlib.sha256(src_path.read_bytes()).hexdigest()
    (ds_dir / MANIFEST).write_text(json.dumps(mf, indent=1) + "\n", encoding="utf-8", newline="\n")

    _write_tiny_charades_mp4(inputs_root / "charades-sta" / "Charades_v1_480" / "CH0.mp4")
    stage1_dir = inputs_root / "pbl6-pt-c1-arch-comparison" / "out"
    stage1_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"arch": "A_gru"}, stage1_dir / "A_gru_s42_lr0.5_f1.pt")
    work_dir = tmp_path / "tmp_area" / "work"
    crops_root = tmp_path / "tmp_area" / "crops_root"
    working_root = tmp_path / "kaggle_working"
    return inputs_root, work_dir, crops_root, working_root


def _fake_encode(work: Path, crops_root: Path, _n_gpus: int, *, ava_val: float = 0.996) -> tuple[dict[Any, Any], dict[Any, Any]]:
    rows = load_tr_va_rows(work / INDEX_REL)
    zeros = np.zeros((STEPS, TILE_SIZE, TILE_SIZE, 3), dtype=np.uint8)
    tc, cc = {}, {}
    for r in rows:
        part, idx = str(r["part"]), int(r["i"])
        wp = crops_root / "crops" / crop_filename(part, idx)
        if not wp.is_file():
            save_tube_webp(wp, zeros, zeros)
        val = ava_val if r["source"] == "ava" else 0.996
        tc[(part, idx)] = np.full((STEPS,), val, dtype=np.float32)
        cc[(part, idx)] = np.full((STEPS,), val, dtype=np.float32)
    return tc, cc


def _fake_wave_exec(out_dir: Path) -> Any:
    def _run(jobs: list[Stage2Job]) -> dict[str, str]:
        out_dir.mkdir(parents=True, exist_ok=True)
        for j in jobs:
            (out_dir / f"{j.name}.json").write_text(
                json.dumps({"sec_per_step": 0.5, "n_train_rows": 3, "peak_mem_mb": 128.0, "history": [{"minutes": 0.1}]}),
                encoding="utf-8",
            )
            (out_dir / f"captions_{j.name}.json").write_text(json.dumps({"fixed_val": ["a person stands."]}), encoding="utf-8")
        return {j.name: "ok in 0.1 min" for j in jobs}

    return _run


def test_combined_package_union_no_media_and_title_slug(tmp_path: Path) -> None:
    inp = _write_synthetic_combined_inputs(tmp_path)
    kw = {
        "index_path": inp["index"], "models_src": inp["models"], "ava_plans_dir": inp["ava"],
        "meva_cands_path": inp["meva"], "charades_manifest": inp["ch"],
    }
    comb_ds, crops_nl, s2_nl = tmp_path / "comb_ds", tmp_path / "crops_nl", tmp_path / "s2_nl"
    info = build_dataset(ds_dir=comb_ds, criteria_path=inp["crit"], **kw)
    build_crops_dataset(ds_dir=crops_nl, exclude_local=True, **kw)
    build_stage2_dataset(ds_dir=s2_nl, cache_src=inp["models"], criteria_path=inp["crit"], index_path=inp["index"], exclude_local=True)

    assert_no_locked_test_in_package(comb_ds)
    assert list(comb_ds.rglob("*.gz")) == []
    assert [p for p in comb_ds.rglob("*") if p.is_file() and p.suffix.lower() in FORBIDDEN_MEDIA_EXTS] == []
    assert info["exclude_local"] is True and info["local_crops"] == 0 and info["rows_tr_va"] == 6

    comb_files = set(json.loads((comb_ds / MANIFEST).read_text(encoding="utf-8"))["sha256"])
    crops_files = set(json.loads((crops_nl / MANIFEST).read_text(encoding="utf-8"))["sha256"])
    s2_files = set(json.loads((s2_nl / MANIFEST).read_text(encoding="utf-8"))["sha256"])
    assert crops_files <= comb_files and s2_files <= comb_files
    assert "scripts/kaggle_pt_c1_stage2_combined_runner.py" in comb_files

    dm = json.loads((comb_ds / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert dm["id"] == f"pipilegend/{DS_SLUG}" == "pipilegend/pbl6-c1-stage2-combined-nolocal"
    assert dm["title"] == DS_TITLE == "PBL6 C1 stage2 combined nolocal"
    assert dm["title"].lower().replace(" ", "-") == dm["id"].split("/", 1)[1]

    k_dir = build_kernel(kernel_dir=tmp_path / "comb_kernel")
    km = json.loads((k_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert km["id"] == f"pipilegend/{KERNEL_SLUG}" == "pipilegend/pbl6-pt-c1-stage2-combined"
    assert km["title"] == KERNEL_TITLE == "PBL6 PT C1 stage2 combined"
    assert km["title"].lower().replace(" ", "-") == km["id"].split("/", 1)[1]
    assert km["is_private"] is True and km["enable_gpu"] is True and km["enable_internet"] is True
    assert km["machine_shape"] == "NvidiaTeslaT4"
    assert km["dataset_sources"] == [dm["id"], CHARADES_DS_SLUG]
    assert km["kernel_sources"] == [STAGE1_KERNEL_SOURCE]


def test_combined_package_import_closure_and_unpack_modes(tmp_path: Path) -> None:
    inp = _write_synthetic_combined_inputs(tmp_path)
    kw = {
        "index_path": inp["index"], "models_src": inp["models"], "ava_plans_dir": inp["ava"],
        "meva_cands_path": inp["meva"], "charades_manifest": inp["ch"],
    }
    comb_ds = tmp_path / "comb_ds"
    build_dataset(ds_dir=comb_ds, **kw)
    closure = collect_first_party_imports(COMBINED_ENTRYPOINTS)
    for expected in (
        "scripts.kaggle_pt_c1_stage2_combined_runner", "scripts.kaggle_pt_c1_stage2_crops_runner",
        "scripts.kaggle_pt_c1_stage2_runner", "scripts.train_pt_c1_stage2_clip",
        "scripts.compare_pt_c1_stage2", "online_lvc_pt.infra.clip_tunable", "online_lvc_pt.c1_crop_recut",
    ):
        assert expected in closure and (comb_ds / closure[expected]).is_file()
    res = verify_isolated_package_imports(comb_ds, list(closure))
    assert res.returncode == 0, f"Isolated import failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    w_comb, mf_comb = unpack_and_verify_packages(comb_ds, tmp_path / "u_comb")
    assert mf_comb["exclude_local"] is True and (w_comb / EXCLUDED_LOCAL_REL).is_file()

    sep_inputs = tmp_path / "sep_inputs"
    build_crops_dataset(ds_dir=sep_inputs / "p1", exclude_local=True, **kw)
    build_stage2_dataset(ds_dir=sep_inputs / "p2", cache_src=inp["models"], index_path=inp["index"], exclude_local=True)
    w_sep, mf_sep = unpack_and_verify_packages(sep_inputs, tmp_path / "u_sep")
    assert mf_sep["exclude_local"] is True
    assert (w_sep / "data/stage2_sources.json").is_file() and (w_sep / "scripts/train_pt_c1_stage2_clip.py").is_file()


def test_combined_runner_cpu_smoke_success_stop_and_injected_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    inputs_root, work_dir, crops_root, working_root = _make_fake_inputs_tree(tmp_path)
    out_dir = working_root / "out"

    # 1. Success path: Charades WebP cut into /tmp, Wave 0 + Wave 1 succeed, zero media in working_root
    rc = run_combined(
        inputs=inputs_root, work=work_dir, crops_root=crops_root, out=out_dir, working_root=working_root,
        epochs=1, allow_cpu=True, skip_pip=True, skip_prefetch=True,
        encode_fn=_fake_encode, smoke_executor=_fake_wave_exec(out_dir / "smoke"), wave1_executor=_fake_wave_exec(out_dir),
    )
    assert rc == 0
    assert len(list((crops_root / "crops").glob("*.webp"))) == 6
    assert [p for p in working_root.rglob("*") if p.is_file() and p.suffix.lower() in FORBIDDEN_WORKING_EXTS] == []
    st = json.loads((out_dir / "STATUS.json").read_text(encoding="utf-8"))
    assert st["crop_gate"] == "PASS" and st["exclude_local"] is True
    assert len(st["wave1_jobs"]) == 6 and all(v.startswith("ok") for v in st["wave1_jobs"].values())
    assert (out_dir / "CROP_CHECK.json").is_file() and (out_dir / "COSINE.npz").is_file()

    # 2. STOP path: low AVA cosine -> exit 2, CROP_CHECK.json & STATUS.json written, zero training called
    out_stop, work_stop, crops_stop = tmp_path / "w_stop" / "out", tmp_path / "t_stop" / "w", tmp_path / "t_stop" / "c"
    train_called = False

    def _never(_jobs: list[Stage2Job]) -> dict[str, str]:
        nonlocal train_called
        train_called = True
        return {}

    rc_stop = run_combined(
        inputs=inputs_root, work=work_stop, crops_root=crops_stop, out=out_stop, working_root=tmp_path / "w_stop",
        allow_cpu=True, skip_pip=True, skip_prefetch=True,
        encode_fn=lambda w, c, g: _fake_encode(w, c, g, ava_val=0.85), smoke_executor=_never, wave1_executor=_never,
    )
    assert rc_stop == 2 and not train_called
    assert json.loads((out_stop / "CROP_CHECK.json").read_text(encoding="utf-8"))["gate"]["decision"] == "STOP"
    st_stop = json.loads((out_stop / "STATUS.json").read_text(encoding="utf-8"))
    assert st_stop["decision"] == "STOP" and st_stop["training_started"] is False
    assert [p for p in (tmp_path / "w_stop").rglob("*") if p.is_file() and p.suffix.lower() in FORBIDDEN_WORKING_EXTS] == []

    # 3. Injected error path: stray media files planted in working dir are deleted & logged by try/finally
    w_err = tmp_path / "w_err"
    out_err = w_err / "out"

    def _boom(_jobs: list[Stage2Job]) -> dict[str, str]:
        (out_err / "stray_crop.webp").write_bytes(b"RIFF")
        (w_err / "leak.png").write_bytes(b"PNG")
        (out_err / "clip.mp4").write_bytes(b"MP4")
        raise RuntimeError("injected wave0 boom")

    capsys.readouterr()
    with pytest.raises(RuntimeError, match="injected wave0 boom"):
        run_combined(
            inputs=inputs_root, work=tmp_path / "t_err" / "w", crops_root=tmp_path / "t_err" / "c",
            out=out_err, working_root=w_err, allow_cpu=True, skip_pip=True, skip_prefetch=True,
            encode_fn=_fake_encode, smoke_executor=_boom, wave1_executor=_never,
        )
    logged = capsys.readouterr().out
    assert [p for p in w_err.rglob("*") if p.is_file() and p.suffix.lower() in FORBIDDEN_WORKING_EXTS] == []
    assert "stray_crop.webp" in logged and "leak.png" in logged and "clip.mp4" in logged


def test_combined_runner_time_budget_skips_wave1_after_last_start_min(tmp_path: Path) -> None:
    inputs_root, work_dir, crops_root, working_root = _make_fake_inputs_tree(tmp_path)
    out_dir = working_root / "out"
    # Pretend 605 min have already elapsed since kernel start -> real run_wave_on_gpus skips all 6 Wave-1 jobs
    rc = run_combined(
        inputs=inputs_root, work=work_dir, crops_root=crops_root, out=out_dir, working_root=working_root,
        epochs=1, last_start_min=600.0, start_time=time.monotonic() - 605.0 * 60.0,
        allow_cpu=True, skip_pip=True, skip_prefetch=True,
        encode_fn=_fake_encode, smoke_executor=_fake_wave_exec(out_dir / "smoke"),
    )
    assert rc == 1
    st = json.loads((out_dir / "STATUS.json").read_text(encoding="utf-8"))
    expected_names = [j.name for j in wave1_job_order(epochs=1)]
    assert set(st["wave1_jobs"]) == set(expected_names)
    assert all(v == "skipped: too late to start" for v in st["wave1_jobs"].values())
    assert set(st["time_budget"]["skipped_wave1_jobs"]) == set(expected_names)
    assert [p for p in working_root.rglob("*") if p.is_file() and p.suffix.lower() in FORBIDDEN_WORKING_EXTS] == []
