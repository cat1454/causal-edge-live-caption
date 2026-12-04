"""Kaggle 2x T4 kernel (Stage 2 N0): full-res MEVA person-crop + D-FINE + CLIP ViT-L/14 feature extraction.

Inputs (attached):
  - pipilegend/pbl6-v4-code (contains online_lvc_pt, scripts, and output/pt_n0/meva_n0_events.json.gz)
Optional: an earlier output of this kernel; finished `.npz` files with matching CLIP + D-FINE provenance
are reused so a second session only processes remaining videos.

Safety: runs a 2-video validation smoke first; aborts before full download unless >=1 `.npz` succeeds.
Then extracts `validation` + `train` across all GPUs (`test_new_camera` is NOT included in N0),
summarizes `FEATURES_READY.json` (with D-FINE person recall), and archives `meva_n0_pack.tar`.

Standard library only at import time.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

INPUT = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
WORK = Path("/kaggle/tmp") if Path("/kaggle/tmp").is_dir() else Path("/tmp/pbl6_pt_n0")
FEATURES = "meva_n0_clip_dfine"
PACK_NAME = "meva_n0_pack.tar"
EVENTS_REL = "output/pt_n0/meva_n0_events.json.gz"
SESSION_MINUTES = 640
# Pinned provenance (checked by tests/test_pt_n0_meva.py).
EXPECTED_CLIP_REV = "32bd64288804d66eefd0ccbe215aa642df71cc41"
EXPECTED_CLIP_SHA = "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb"
EXPECTED_DFINE_REV = "4ab9f5e466432f4fcf9a9a023da6aa5ecc9c9829"
EXPECTED_DFINE_SHA = "5a53154fb87af91ad1ca3081599f21423a5681c46b613e15f2ff556837b02634"


def find_file(root: Path, name: str) -> Path | None:
    for dp, _dns, fns in os.walk(root, followlinks=True):
        if name in fns:
            return Path(dp) / name
    return None


def code_root() -> Path:
    marker = find_file(INPUT, "extract_pt_meva_n0_features.py")
    if marker is None or marker.parent.name != "scripts":
        raise FileNotFoundError("code bundle with scripts/extract_pt_meva_n0_features.py not attached")
    dest = WORK / "code"
    if not dest.exists():
        shutil.copytree(marker.parents[1], dest, ignore=shutil.ignore_patterns("__pycache__"))
    return dest


def is_final_npz(name: str) -> bool:
    return name.endswith(".npz") and ".tmp" not in name


def remove_stale_temps(out_dir: Path) -> int:
    stale = [p for p in out_dir.glob("*.tmp*") if p.is_file()]
    for p in stale:
        p.unlink()
    return len(stale)


def _same_provenance(prov_file: Path) -> bool:
    p = json.loads(prov_file.read_text(encoding="utf-8"))
    clip = p.get("clip", {})
    det = p.get("detector", {})
    return (
        clip.get("revision") == EXPECTED_CLIP_REV
        and clip.get("weights_sha256") == EXPECTED_CLIP_SHA
        and det.get("revision") == EXPECTED_DFINE_REV
        and det.get("weights_sha256") == EXPECTED_DFINE_SHA
    )


def reuse_previous(out_dir: Path) -> int:
    n = 0
    for dp, _dns, fns in os.walk(INPUT, followlinks=True):
        if Path(dp).name != FEATURES or "provenance.json" not in fns:
            continue
        if not _same_provenance(Path(dp) / "provenance.json"):
            print(f"[N0-RUNNER] skip {dp}: provenance mismatch", flush=True)
            continue
        for fn in fns:
            if is_final_npz(fn) and not (out_dir / fn).exists():
                shutil.copy2(Path(dp) / fn, out_dir / fn)
                n += 1
    return n


def gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False).stdout
        return max(1, sum(1 for line in out.splitlines() if line.startswith("GPU ")))
    except FileNotFoundError:
        return 1


def ensure_deps() -> None:
    try:
        import av  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "av"], check=True)
    try:
        from transformers import DFineForObjectDetection  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.49.0"], check=True)


def extraction_cmd(
    events: Path, out_dir: Path, shard: int, shards: int, minutes: int, limit: int = 0
) -> list[str]:
    cmd = [
        sys.executable, "-u", "-m", "scripts.extract_pt_meva_n0_features",
        "--events", str(events), "--out-dir", str(out_dir),
        "--shard", str(shard), "--num-shards", str(shards),
        "--max-minutes", str(minutes), "--report-every", "25",
        "--tmp-dir", str(WORK / f"meva_tmp_s{shard}"),
    ]
    return cmd + (["--limit", str(limit)] if limit else [])


def summarize(out_dir: Path, expected_ids: set[str]) -> dict:
    rows = []
    for p in sorted(out_dir.glob("index_shard*.jsonl")):
        rows += [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    status: dict[str, int] = {}
    for r in rows:
        status[r["status"]] = status.get(r["status"], 0) + 1
    done = {p.stem for p in out_dir.glob("*.npz") if is_final_npz(p.name)} & expected_ids
    ir = {r["vid"] for r in rows if r["status"] == "skipped_ir"} & expected_ids
    accounted = done | ir
    ready = {
        "expected_videos": len(expected_ids),
        "npz_files": len(done),
        "skipped_ir": len(ir),
        "complete": accounted == expected_ids,
        "index_status_counts": status,
        "not_extracted": len(expected_ids - accounted),
        "errors": sorted({r["vid"] for r in rows if r["status"] not in ("ok", "skipped_ir")}),
    }
    (out_dir / "FEATURES_READY.json").write_text(json.dumps(ready, indent=1), encoding="utf-8")
    return ready


def pack_outputs(out_dir: Path, pack_path: Path, cleanup_loose_npz: bool = True) -> dict[str, int]:
    tmp_path = pack_path.with_suffix(".tmp.tar")
    npz_added = 0
    total_added = 0
    with tarfile.open(tmp_path, "w") as tf:
        for p in sorted(out_dir.iterdir()):
            if not p.is_file() or ".tmp" in p.name:
                continue
            tf.add(p, arcname=f"{FEATURES}/{p.name}")
            total_added += 1
            if is_final_npz(p.name):
                npz_added += 1
    with tarfile.open(tmp_path, "r") as tf:
        archived_npz = sum(1 for m in tf.getmembers() if m.isfile() and is_final_npz(Path(m.name).name))
    if archived_npz != npz_added:
        raise RuntimeError(f"tar verification mismatch: wrote {npz_added} npz, read back {archived_npz}")
    os.replace(tmp_path, pack_path)
    removed = 0
    if cleanup_loose_npz:
        for p in sorted(out_dir.glob("*.npz")):
            if is_final_npz(p.name):
                p.unlink()
                removed += 1
    return {"files_archived": total_added, "npz_archived": npz_added, "loose_npz_removed": removed}


def _expected_video_ids(events_path: Path) -> set[str]:
    plain = events_path.with_suffix("") if events_path.suffix == ".gz" else events_path
    if events_path.suffix == ".gz" and events_path.exists():
        with gzip.open(events_path, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        data = json.loads(plain.read_text(encoding="utf-8"))
    return {v["video_id"] for v in data["videos"]}


def main() -> int:
    t0 = time.monotonic()
    WORK.mkdir(parents=True, exist_ok=True)
    ensure_deps()
    code = code_root()
    events = code / EVENTS_REL
    if not events.exists() and not events.with_suffix("").exists():
        raise FileNotFoundError(f"missing {EVENTS_REL} in code bundle")
    out_dir = WORKING / FEATURES
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(code), "PYTHONUNBUFFERED": "1"}

    reused = reuse_previous(out_dir)
    print(f"[N0-RUNNER] removed {remove_stale_temps(out_dir)} stale temps; reused {reused} npz", flush=True)
    expected_ids = _expected_video_ids(events)

    # Smoke on 2 validation videos first before full S3 download.
    if reused == 0:
        print("[N0-RUNNER] running 2-video smoke on GPU 0...", flush=True)
        rc_smoke = subprocess.run(
            extraction_cmd(events, out_dir, 0, 1, 30, limit=2),
            cwd=str(code),
            env={**env, "CUDA_VISIBLE_DEVICES": "0"},
            check=False,
        ).returncode
        n_smoke = sum(1 for p in out_dir.glob("*.npz") if is_final_npz(p.name))
        if rc_smoke != 0 or n_smoke == 0:
            print(f"[N0-RUNNER] smoke failed (rc={rc_smoke}, npz={n_smoke}); aborting", flush=True)
            return 1
        print(f"[N0-RUNNER] smoke passed ({n_smoke} npz); launching full extraction", flush=True)

    shards = gpu_count()
    minutes = int(SESSION_MINUTES - (time.monotonic() - t0) / 60)
    print(f"[N0-RUNNER] {shards} GPU(s), {len(expected_ids)} videos, budget {minutes} min", flush=True)
    procs = [
        subprocess.Popen(
            extraction_cmd(events, out_dir, k, shards, minutes),
            cwd=str(code),
            env={**env, "CUDA_VISIBLE_DEVICES": str(k)},
        )
        for k in range(shards)
    ]
    rcs = [p.wait() for p in procs]
    ready = summarize(out_dir, expected_ids)
    print(
        f"[N0-RUNNER] exit codes {rcs}; "
        f"{json.dumps({k: v for k, v in ready.items() if k != 'errors'})}",
        flush=True,
    )
    ok_rcs = all(rc in (0, 2) for rc in rcs)
    if ok_rcs and ready["npz_files"] > 0:
        pack_stats = pack_outputs(out_dir, WORKING / PACK_NAME, cleanup_loose_npz=bool(ready["complete"]))
        print(f"[N0-RUNNER] packed {PACK_NAME}: {json.dumps(pack_stats)}", flush=True)
    return 0 if ok_rcs else 1


if __name__ == "__main__":
    raise SystemExit(main())
