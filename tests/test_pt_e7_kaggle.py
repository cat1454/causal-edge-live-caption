"""CPU unit tests for the E7 YouCook2 Kaggle runner and packager."""

from __future__ import annotations

import json
import tarfile

import scripts.kaggle_pt_youcook2_runner as runner


def test_discovery_finds_youcook2_videos_and_annotation(tmp_path, monkeypatch):
    (tmp_path / "difpam/youcook2/youcook2_videos").mkdir(parents=True)
    (tmp_path / "difpam/youcook2/youcook2_videos/0rkJ9RFLaIE.mp4").write_bytes(b"")
    (tmp_path / "other/clips").mkdir(parents=True)
    (tmp_path / "other/clips/x.mp4").write_bytes(b"")
    (tmp_path / "chafiqfdns/youcook2/YouCookII/annotations").mkdir(parents=True)
    ann = tmp_path / "chafiqfdns/youcook2/YouCookII/annotations/youcookii_annotations_trainval.json"
    ann.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(runner, "INPUT", tmp_path)

    assert runner.ann_path() == ann
    assert runner.videos_root() == tmp_path / "difpam/youcook2/youcook2_videos"


def test_runner_pins_same_clip_encoder_as_infra():
    from online_lvc_pt.infra.clip_encoder import CLIP_L14

    assert runner.EXPECTED_REVISION == CLIP_L14.revision
    assert runner.EXPECTED_SHA256 == CLIP_L14.weights_sha256


def test_reuse_previous_respects_encoder_provenance(tmp_path, monkeypatch):
    prev = tmp_path / "in/prev" / runner.FEATURES
    prev.mkdir(parents=True)
    (prev / "vid1.npz").write_bytes(b"old1")
    (prev / "vid2.npz").write_bytes(b"old2")
    (prev / "vid3.tmp9.npz").write_bytes(b"partial")
    out = tmp_path / "out"
    out.mkdir()
    (out / "vid1.npz").write_bytes(b"new1")
    monkeypatch.setattr(runner, "INPUT", tmp_path / "in")

    (prev / "provenance.json").write_text(json.dumps({"encoder": {"revision": "wrong"}}), encoding="utf-8")
    assert runner.reuse_previous(out) == 0

    (prev / "provenance.json").write_text(
        json.dumps({"encoder": {"revision": runner.EXPECTED_REVISION, "weights_sha256": runner.EXPECTED_SHA256}}),
        encoding="utf-8",
    )
    assert runner.reuse_previous(out) == 1
    assert (out / "vid1.npz").read_bytes() == b"new1"
    assert (out / "vid2.npz").read_bytes() == b"old2"
    assert not (out / "vid3.tmp9.npz").exists()


def test_pack_outputs_archives_and_prunes_loose_npz(tmp_path):
    prep = tmp_path / runner.PREP
    feats = tmp_path / runner.FEATURES
    prep.mkdir()
    feats.mkdir()
    (prep / "coverage.json").write_text("{}", encoding="utf-8")
    (prep / "all_ids.txt").write_text("a\nb\n", encoding="utf-8")
    (feats / "provenance.json").write_text("{}", encoding="utf-8")
    (feats / "FEATURES_READY.json").write_text("{}", encoding="utf-8")
    (feats / "a.npz").write_bytes(b"npza")
    (feats / "b.npz").write_bytes(b"npzb")
    (feats / "c.tmp1.npz").write_bytes(b"skip")

    pack = tmp_path / runner.PACK_NAME
    stats = runner.pack_outputs(prep, feats, pack, cleanup_loose_npz=True)
    assert stats == {"files_archived": 6, "npz_archived": 2, "loose_npz_removed": 2}
    assert not (feats / "a.npz").exists() and not (feats / "b.npz").exists()
    assert (feats / "provenance.json").exists() and (feats / "FEATURES_READY.json").exists()
    with tarfile.open(pack, "r") as tf:
        names = set(tf.getnames())
    assert f"{runner.PREP}/coverage.json" in names
    assert f"{runner.FEATURES}/a.npz" in names and f"{runner.FEATURES}/b.npz" in names
    assert f"{runner.FEATURES}/c.tmp1.npz" not in names


def test_kernel_metadata_attaches_youcook2_sources_and_alternates():
    from scripts.package_kaggle_pt_youcook2 import kernel_metadata

    s1, s2 = kernel_metadata(1, "u"), kernel_metadata(2, "u")
    assert s1["id"] == "u/pbl6-pt-youcook2-clip-a" and s1["kernel_sources"] == []
    assert s2["id"] == "u/pbl6-pt-youcook2-clip-b" and s2["kernel_sources"] == ["u/pbl6-pt-youcook2-clip-a"]
    assert "difpam/youcook2" in s1["dataset_sources"]
    assert "chafiqfdns/youcook2" in s1["dataset_sources"]
    assert s1["enable_gpu"] and s1["enable_internet"] and s1["is_private"]
