"""Shared helpers for Stage-2 Colab CPU crop recutting and T4 GPU training.

Stdlib-first utilities: streamed sha256, <=1 GB tar-part packing & verified unpacking,
secret/Locked-Test tar guards, WebP header validation, and 60s heartbeat logging.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import posixpath
import tarfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Self

CROPS_ROOT = Path("D:/datasets/c1_stage2_crops")
COLAB_OUT_REL = Path("output/pt_c1_stage2_colab")
MAX_PART_BYTES = 1_000_000_000  # 1 GB SI (strictly <= 1 GB and < 1 GiB)
PARTS_MANIFEST_NAME = "PARTS_MANIFEST.json"
HEARTBEAT_INTERVAL_SEC = 55.0
MAX_PT_DOWNLOAD_BYTES = 200 * 1024 * 1024
_TAR_EOF_BYTES = 1024
_TAR_RECORDSIZE = tarfile.RECORDSIZE
_HASH_CHUNK = 1024 * 1024

FORBIDDEN_SECRET_SUBSTRINGS = (
    ".secrets",
    "credentials.json",
    "kaggle.json",
    "openai_teacher",
    "wandb_api_key",
    "client_secret",
    "oauth_token",
    "gdrive_token",
    "token.json",
    "id_rsa",
)
FORBIDDEN_SECRET_SUFFIXES = (".pem", ".key")


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of `path` using 1 MiB streaming chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def is_valid_webp(path: Path) -> bool:
    """Return True if `path` exists, is non-empty, and has a valid RIFF/WEBP container header."""
    if not path.is_file():
        return False
    try:
        if path.stat().st_size < 12:
            return False
        with path.open("rb") as fh:
            hdr = fh.read(12)
        return len(hdr) == 12 and hdr[:4] == b"RIFF" and hdr[8:12] == b"WEBP"
    except OSError:
        return False


def write_json_atomic(path: Path, payload: Any, *, indent: int = 2) -> None:
    """Write UTF-8 (no BOM, LF) JSON atomically via a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=indent) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def normalize_arcname(rel_path: str) -> str:
    """Normalize an archive path to POSIX form and reject absolute or parent-traversal paths."""
    raw = str(rel_path).replace("\\", "/")
    if raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":"):
        raise ValueError(f"Absolute path forbidden in archive: {rel_path!r}")
    norm = posixpath.normpath(raw)
    if norm in ("", ".") or norm == ".." or norm.startswith("../"):
        raise ValueError(f"Path traversal forbidden in archive: {rel_path!r}")
    return norm


def is_forbidden_secret_path(rel_path: str) -> bool:
    """Return True if `rel_path` matches a secret credential/env/key file pattern."""
    low = rel_path.replace("\\", "/").lower()
    parts = [p for p in low.split("/") if p]
    if any(p == ".env" or p.startswith(".env.") for p in parts):
        return True
    if any(low.endswith(suf) for suf in FORBIDDEN_SECRET_SUFFIXES):
        return True
    return any(pat in low for pat in FORBIDDEN_SECRET_SUBSTRINGS)


def assert_path_safe(rel_path: str) -> str:
    """Validate that an archive path has no traversal, no secrets, no third_party, and no Locked-Test webp."""
    norm = normalize_arcname(rel_path)
    if is_forbidden_secret_path(norm):
        raise RuntimeError(f"Forbidden secret path in archive: {norm}")
    parts = norm.split("/")
    if "third_party" in parts or "soda" in parts:
        raise RuntimeError(f"Forbidden directory in archive: {norm}")
    base = parts[-1].lower()
    if base.endswith(".webp") and base.startswith("te_"):
        raise RuntimeError(f"Locked-Test webp forbidden in archive: {norm}")
    return norm


def _check_tar_member_contents(tf: tarfile.TarFile, member: tarfile.TarInfo, norm: str) -> None:
    """Inspect metadata/cache/index members inside a tar to guarantee zero Locked-Test data."""
    low = norm.lower()
    base = posixpath.basename(norm)
    if low.endswith(".npz"):
        import numpy as np

        fh = tf.extractfile(member)
        if fh is None:
            return
        with np.load(io.BytesIO(fh.read()), allow_pickle=False) as z:
            for k in z.files:
                if k.startswith("te_") and len(z[k]) > 0:
                    raise RuntimeError(f"Non-empty Locked-Test array {k!r} ({len(z[k])}) in {norm}")
    elif low.endswith(".jsonl"):
        fh = tf.extractfile(member)
        if fh is None:
            return
        for ln in fh.read().decode("utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            if str(obj.get("part", "")).startswith("te") or obj.get("split") == "locked_test":
                raise RuntimeError(f"Locked-Test row found in {norm}: {obj}")
    elif base == "n4_v5_packed_meta.json":
        fh = tf.extractfile(member)
        if fh is None:
            return
        meta = json.loads(fh.read().decode("utf-8"))
        for k, v in meta.items():
            if k.startswith("te_") and v:
                raise RuntimeError(f"Non-empty Locked-Test key {k!r} in {norm}")
    elif low.endswith(".json") and "sources" in base.lower():
        fh = tf.extractfile(member)
        if fh is None:
            return
        payload = json.loads(fh.read().decode("utf-8"))
        if isinstance(payload, dict):
            for group_list in payload.values():
                if not isinstance(group_list, list):
                    continue
                for item in group_list:
                    if not isinstance(item, dict):
                        continue
                    for tb in item.get("tubes", []):
                        if str(tb.get("part", "")).startswith("te") or tb.get("split") == "locked_test":
                            raise RuntimeError(f"Locked-Test tube found in {norm}: {tb}")


def assert_tar_safe(tar_path: Path, *, inspect_contents: bool = True) -> None:
    """Inspect every member of `tar_path` and fail on traversal, secrets, or Locked-Test data."""
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            if member.isdir():
                continue
            norm = assert_path_safe(member.name)
            if inspect_contents and member.isfile():
                _check_tar_member_contents(tf, member, norm)


def _tar_entry_bytes(arcname: str, file_size: int) -> int:
    """Upper bound on bytes consumed by one regular file inside a PAX/USTAR tar archive."""
    data_blocks = ((file_size + 511) // 512) * 512
    pax_overhead = 1024 if len(arcname.encode("utf-8")) > 95 else 0
    return 512 + pax_overhead + data_blocks


def _tar_padded_size(raw_bytes: int) -> int:
    """Actual tar size on disk after Python's `tarfile.RECORDSIZE` (10 KiB) end padding."""
    return ((raw_bytes + _TAR_RECORDSIZE - 1) // _TAR_RECORDSIZE) * _TAR_RECORDSIZE


def pack_tar_parts(
    entries: Sequence[tuple[Path, str]],
    out_dir: Path,
    *,
    prefix: str = "crops_part",
    max_part_bytes: int = MAX_PART_BYTES,
    manifest_name: str = PARTS_MANIFEST_NAME,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Pack `(src_path, arcname)` entries into uncompressed `.tar` parts each <= `max_part_bytes` + sha256 manifest."""
    if max_part_bytes < _TAR_RECORDSIZE:
        raise ValueError(f"max_part_bytes must be >= {_TAR_RECORDSIZE}, got {max_part_bytes}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{prefix}_*.tar"):
        old.unlink()

    validated: list[tuple[Path, str, int]] = []
    seen: set[str] = set()
    for src, arc in entries:
        norm = assert_path_safe(arc)
        if norm in seen:
            raise ValueError(f"Duplicate arcname in tar parts: {norm}")
        if not src.is_file():
            raise FileNotFoundError(f"Missing file to pack: {src}")
        seen.add(norm)
        validated.append((src, norm, src.stat().st_size))

    batches: list[list[tuple[Path, str]]] = []
    cur_batch: list[tuple[Path, str]] = []
    cur_est = _TAR_EOF_BYTES
    for src, norm, fsize in validated:
        needed = _tar_entry_bytes(norm, fsize)
        if cur_batch and _tar_padded_size(cur_est + needed) > max_part_bytes:
            batches.append(cur_batch)
            cur_batch = []
            cur_est = _TAR_EOF_BYTES
        cur_batch.append((src, norm))
        cur_est += needed
    if cur_batch:
        batches.append(cur_batch)

    parts_meta: list[dict[str, Any]] = []
    for part_idx, batch in enumerate(batches):
        part_path = out_dir / f"{prefix}_{part_idx:03d}.tar"
        with tarfile.open(part_path, "w") as tf:
            for src, norm in batch:
                tf.add(src, arcname=norm, recursive=False)
        parts_meta.append({
            "name": part_path.name,
            "size_bytes": part_path.stat().st_size,
            "sha256": sha256_file(part_path),
            "file_count": len(batch),
        })

    manifest: dict[str, Any] = {
        "prefix": prefix,
        "max_part_bytes": int(max_part_bytes),
        "total_files": sum(p["file_count"] for p in parts_meta),
        "total_bytes": sum(p["size_bytes"] for p in parts_meta),
        "parts": parts_meta,
    }
    if extra_meta:
        manifest.update(extra_meta)
    write_json_atomic(out_dir / manifest_name, manifest, indent=2)
    return manifest


def verify_and_unpack_tar_parts(
    parts_dir: Path,
    dst_dir: Path,
    *,
    manifest_name: str = PARTS_MANIFEST_NAME,
    verify_safe: bool = True,
) -> dict[str, Any]:
    """Verify every tar part's sha256 and file count against `PARTS_MANIFEST.json`, then unpack into `dst_dir`."""
    mf_path = parts_dir / manifest_name
    if not mf_path.is_file():
        raise FileNotFoundError(f"Missing parts manifest: {mf_path}")
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    parts = manifest.get("parts", [])
    dst_root = dst_dir.resolve()
    dst_root.mkdir(parents=True, exist_ok=True)
    extracted_total = 0

    for part in parts:
        p_path = parts_dir / str(part["name"])
        if not p_path.is_file():
            raise FileNotFoundError(f"Missing tar part: {p_path}")
        actual_sha = sha256_file(p_path)
        if actual_sha != str(part["sha256"]):
            raise RuntimeError(
                f"SHA-256 mismatch on {p_path.name}: expected {part['sha256']}, got {actual_sha}"
            )
        if verify_safe:
            assert_tar_safe(p_path, inspect_contents=False)
        part_count = 0
        with tarfile.open(p_path, "r") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                norm = assert_path_safe(member.name)
                target = (dst_root / norm).resolve()
                if not target.is_relative_to(dst_root):
                    raise RuntimeError(f"Escaped target directory: {norm}")
                target.parent.mkdir(parents=True, exist_ok=True)
                src_fh = tf.extractfile(member)
                if src_fh is None:
                    continue
                tmp = target.with_suffix(f"{target.suffix}.{os.getpid()}.tmp")
                with src_fh, tmp.open("wb") as out_fh:
                    while buf := src_fh.read(_HASH_CHUNK):
                        out_fh.write(buf)
                os.replace(tmp, target)
                part_count += 1
        expected_cnt = int(part["file_count"])
        if part_count != expected_cnt:
            raise RuntimeError(
                f"File count mismatch in {p_path.name}: expected {expected_cnt}, extracted {part_count}"
            )
        extracted_total += part_count

    expected_total = int(manifest.get("total_files", extracted_total))
    if extracted_total != expected_total:
        raise RuntimeError(f"Total file count mismatch: expected {expected_total}, extracted {extracted_total}")
    return {
        "parts_verified": len(parts),
        "files_extracted": extracted_total,
        "dst_dir": str(dst_root),
    }


class Heartbeat:
    """Keep Colab `exec` alive by emitting a line whenever stdout has been quiet for `interval_sec`."""

    def __init__(self, label: str, *, interval_sec: float = HEARTBEAT_INTERVAL_SEC) -> None:
        self.label = label
        self.interval_sec = max(1.0, float(interval_sec))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._t0 = time.monotonic()
        self._last = self._t0
        self._status = "running"
        self._thread: threading.Thread | None = None

    def set_status(self, status: str) -> None:
        with self._lock:
            self._status = status

    def log(self, msg: str) -> None:
        with self._lock:
            self._last = time.monotonic()
            print(f"[{time.strftime('%H:%M:%S')}] [{self.label}] {msg}", flush=True)

    def _loop(self) -> None:
        while not self._stop.wait(min(5.0, self.interval_sec)):
            now = time.monotonic()
            with self._lock:
                if now - self._last >= self.interval_sec:
                    self._last = now
                    elapsed = (now - self._t0) / 60.0
                    print(
                        f"[{time.strftime('%H:%M:%S')}] [{self.label}] [HEARTBEAT] "
                        f"elapsed={elapsed:.1f}m status={self._status}",
                        flush=True,
                    )

    def __enter__(self) -> Self:
        self._t0 = time.monotonic()
        self._last = self._t0
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


# `colab upload` sends a whole file as one base64 JSON request; on 2026-12-18 a 200 MB file went
# through and a 400 MB file was rejected with HTTP 400. Larger files go up in chunks and are joined
# on the VM.
UPLOAD_CHUNK_BYTES = 180 * 1024 * 1024


def split_file_chunks(path: Path, chunk_dir: Path, chunk_bytes: int = UPLOAD_CHUNK_BYTES) -> list[Path]:
    """Split `path` into `chunk_dir/<name>.chunkNNN` pieces of at most `chunk_bytes` bytes."""
    if chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be positive")
    chunk_dir.mkdir(parents=True, exist_ok=True)
    for old in chunk_dir.glob(f"{path.name}.chunk*"):
        old.unlink()
    chunks: list[Path] = []
    with path.open("rb") as src:
        while block := src.read(chunk_bytes):
            dst = chunk_dir / f"{path.name}.chunk{len(chunks):03d}"
            dst.write_bytes(block)
            chunks.append(dst)
    if not chunks:
        raise ValueError(f"Refusing to split an empty file: {path}")
    return chunks


def build_join_script(remote_target: str, remote_chunks: Sequence[str], expected_sha256: str, marker_path: str) -> str:
    """Return Python source that joins chunks on the VM, checks sha256, and writes `marker_path` on success."""
    return (
        "import hashlib, os\n"
        f"target = {remote_target!r}\n"
        f"chunks = {list(remote_chunks)!r}\n"
        f"expected = {expected_sha256!r}\n"
        f"marker = {marker_path!r}\n"
        "if os.path.exists(marker):\n"
        "    os.remove(marker)\n"
        "os.makedirs(os.path.dirname(target) or '.', exist_ok=True)\n"
        "h = hashlib.sha256()\n"
        "with open(target, 'wb') as out:\n"
        "    for c in chunks:\n"
        "        with open(c, 'rb') as f:\n"
        "            while block := f.read(1 << 20):\n"
        "                h.update(block)\n"
        "                out.write(block)\n"
        "got = h.hexdigest()\n"
        "if got != expected:\n"
        "    raise RuntimeError(f'sha256 mismatch for {target}: {got} != {expected}')\n"
        "for c in chunks:\n"
        "    os.remove(c)\n"
        "with open(marker, 'w') as m:\n"
        "    m.write(got)\n"
        "print(f'[JOIN] {target} ok ({len(chunks)} chunks, sha256 {got[:12]})', flush=True)\n"
    )
