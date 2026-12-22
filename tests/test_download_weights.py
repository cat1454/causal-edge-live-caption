import hashlib

import pytest

from scripts.download_weights import checkpoints, install


def test_presets_preserve_originals_and_deduplicate_shared_heads():
    def mapping(preset):
        return {path: digest for path, digest, _, _ in checkpoints(preset)}

    live = mapping("live")
    legacy = mapping("legacy")
    assert len(live) == 6
    assert len(legacy) == 11
    assert len(mapping("legacy-live")) == 8
    assert len(list(checkpoints("all"))) == 14
    assert mapping("all") == {**live, **legacy}
    assert all(live[p] == legacy[p] for p in live.keys() & legacy.keys())


def test_install_verifies_before_replacing_and_skips_valid_files(tmp_path):
    src = tmp_path / "source.pt"
    dst = tmp_path / "output" / "model.pt"
    dst.parent.mkdir()
    dst.write_bytes(b"previous")
    src.write_bytes(b"broken")
    digest = hashlib.sha256(b"new").hexdigest()
    with pytest.raises(ValueError, match="SHA-256"):
        install(dst, digest, src.as_uri(), False, False)
    assert dst.read_bytes() == b"previous"
    src.write_bytes(b"new")
    with pytest.raises(ValueError, match="SHA-256"):
        install(dst, digest, src.as_uri(), False, True)
    install(dst, digest, src.as_uri(), False, False)
    assert dst.read_bytes() == b"new"
    src.unlink()
    install(dst, digest, src.as_uri(), False, False)
