"""E2 Kaggle runner: input discovery, resume from an earlier output, command line, summary."""

from __future__ import annotations

import json

import scripts.kaggle_pt_features_runner as runner


def test_anet_root_is_common_parent_of_video_dirs(tmp_path, monkeypatch):
    for sub in ("ds/videos/train", "ds/videos/val"):
        (tmp_path / sub).mkdir(parents=True)
    (tmp_path / "ds/videos/train/v_a.mp4").write_bytes(b"")
    (tmp_path / "ds/videos/val/v_b.mkv").write_bytes(b"")
    (tmp_path / "code/scripts").mkdir(parents=True)
    (tmp_path / "code/scripts/x.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(runner, "INPUT", tmp_path)
    assert runner.anet_root() == tmp_path / "ds/videos"


def test_reuse_previous_copies_only_missing_npz(tmp_path, monkeypatch):
    prev = tmp_path / "in/prev" / runner.FEATURES
    prev.mkdir(parents=True)
    (prev / "provenance.json").write_text("{}", encoding="utf-8")
    (prev / "v_a.npz").write_bytes(b"old")
    (prev / "v_b.npz").write_bytes(b"old")
    out = tmp_path / "out"
    out.mkdir()
    (prev / "v_c.tmp123.npz").write_bytes(b"partial")
    (out / "v_a.npz").write_bytes(b"new")
    monkeypatch.setattr(runner, "INPUT", tmp_path / "in")
    (prev / "provenance.json").write_text(json.dumps({"encoder": {"revision": "other"}}), encoding="utf-8")
    assert runner.reuse_previous(out) == 0  # different encoder revision: nothing reused
    (prev / "provenance.json").write_text(json.dumps({"encoder": {"revision": runner.EXPECTED_REVISION,
                                                                  "weights_sha256": runner.EXPECTED_SHA256}}),
                                          encoding="utf-8")
    assert runner.reuse_previous(out) == 1
    assert (out / "v_a.npz").read_bytes() == b"new" and (out / "v_b.npz").read_bytes() == b"old"
    assert not (out / "v_c.tmp123.npz").exists()


def test_runner_pins_the_same_encoder_as_infra():
    from online_lvc_pt.infra.clip_encoder import CLIP_L14

    assert runner.EXPECTED_REVISION == CLIP_L14.revision and runner.EXPECTED_SHA256 == CLIP_L14.weights_sha256


def test_stale_temps_removed_and_not_counted(tmp_path):
    (tmp_path / "v_a.tmp9.npz").write_bytes(b"")
    (tmp_path / "v_b.npz").write_bytes(b"")
    assert runner.remove_stale_temps(tmp_path) == 1
    (tmp_path / "v_c.tmp1.npz").write_bytes(b"")
    ready = runner.summarize(tmp_path, {"v_b", "v_c"})
    assert ready["npz_files"] == 1 and ready["not_extracted"] == 1 and not ready["complete"]


def test_extraction_cmd_shards_and_budget(tmp_path):
    cmd = runner.extraction_cmd(tmp_path, tmp_path / "v", tmp_path / "o", 1, 2, 600)
    assert cmd[cmd.index("--shard") + 1] == "1" and cmd[cmd.index("--num-shards") + 1] == "2"
    assert cmd[cmd.index("--max-minutes") + 1] == "600"
    assert cmd[cmd.index("--lists") + 1: cmd.index("--lists") + 4] == ["train", "dev", "test"]


def test_summarize_counts_files_and_failures(tmp_path):
    (tmp_path / "v_a.npz").write_bytes(b"")
    rows = [{"vid": "v_a", "status": "ok"}, {"vid": "v_b", "status": "missing", "error": "FileNotFoundError"}]
    (tmp_path / "index_shard0.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    ready = runner.summarize(tmp_path, {"v_a", "v_b"})
    assert ready["npz_files"] == 1 and not ready["complete"] and ready["missing_or_error"] == ["v_b"]
    assert json.loads((tmp_path / "FEATURES_READY.json").read_text(encoding="utf-8"))["expected_videos"] == 2


def test_kernel_metadata_alternates_and_attaches_previous_output():
    from scripts.package_kaggle_pt_features import kernel_metadata

    s1, s2, s3 = kernel_metadata(1, "u"), kernel_metadata(2, "u"), kernel_metadata(3, "u")
    assert s1["id"] == "u/pbl6-pt-anet-clip-a" and s1["kernel_sources"] == []
    assert s2["id"] == "u/pbl6-pt-anet-clip-b" and s2["kernel_sources"] == ["u/pbl6-pt-anet-clip-a"]
    assert s3["id"] == s1["id"] and s3["kernel_sources"] == ["u/pbl6-pt-anet-clip-b"]
    assert s1["enable_gpu"] and s1["enable_internet"] and s1["is_private"]
    assert "almirneto/activitynet-captions" in s1["dataset_sources"]
