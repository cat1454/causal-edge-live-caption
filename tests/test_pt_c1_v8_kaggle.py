"""Packaging and job queue of the Kaggle run of v8-direction, and the precision choice for T4."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
import torch

import scripts.kaggle_pt_c1_v8_runner as runner
from scripts.package_kaggle_pt_c1_v8 import without_locked_test
from scripts.train_pt_c1_person_v5 import amp_dtype


def test_t4_gets_fp16_and_bf16_gpus_keep_bf16(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: including_emulation)
    assert amp_dtype("cuda") == torch.float16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert amp_dtype("cuda") == torch.bfloat16


def test_package_holds_no_locked_test_row(tmp_path):
    np.savez(tmp_path / "n4_v5_packed_cache.npz", tr_t=np.ones((3, 2)), va_t=np.ones((2, 2)), te_t=np.ones((4, 2)))
    (tmp_path / "n4_v5_packed_meta.json").write_text(json.dumps({"tr_caps": ["a"], "te_caps": ["secret"]}), encoding="utf-8")
    without_locked_test(tmp_path, tmp_path / "out")
    with np.load(tmp_path / "out/n4_v5_packed_cache.npz") as z:
        assert {k: len(z[k]) for k in z.files} == {"tr_t": 3, "va_t": 2, "te_t": 0}
    assert "secret" not in (tmp_path / "out/n4_v5_packed_meta.json").read_text(encoding="utf-8")


def test_unpack_rejects_a_changed_file(tmp_path):
    src = tmp_path / "in/owner/ds"
    src.mkdir(parents=True)
    (src / "a.txt").write_bytes(b"x")
    (src / runner.MANIFEST).write_text(json.dumps({"sha256": {"a.txt": hashlib.sha256(b"x").hexdigest()}}), encoding="utf-8")
    assert (runner.unpack(tmp_path / "in", tmp_path / "w1") / "a.txt").is_file()
    (src / "a.txt").write_bytes(b"y")
    with pytest.raises(RuntimeError, match="a.txt"):
        runner.unpack(tmp_path / "in", tmp_path / "w2")


def test_a_failed_job_does_not_stop_the_others(tmp_path, monkeypatch):
    seen = []

    def fake_run(cmd, **kw):
        seen.append((cmd[4], cmd[5], kw["env"]["CUDA_VISIBLE_DEVICES"]))
        return type("R", (), {"returncode": 1 if cmd[4:6] == ["v8", "42"] else 0})()

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    status = runner.run_jobs(tmp_path, tmp_path, 2)
    assert len(status) == len(runner.JOBS) and status["v8_s42"].startswith("failed")
    assert sum(s.startswith("ok") for s in status.values()) == len(runner.JOBS) - 1
