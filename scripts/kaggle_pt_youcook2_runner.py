"""Kaggle kernel (E7): prepare YouCook2 splits/coverage and extract frozen CLIP ViT-L/14 1 fps features.

Inputs (attached):
  - pipilegend/pbl6-v4-code (code zip with online_lvc_pt + scripts)
  - difpam/youcook2 (raw .mp4 videos named <youtube_id>.mp4)
  - chafiqfdns/youcook2 (provides YouCookII/annotations/youcookii_annotations_trainval.json)
Optional: an earlier output of this kernel; finished .npz files from the same pinned CLIP encoder are reused.

Output under /kaggle/working:
  - pt_e7/{coverage.json, ann_trainval.json, ann_test.json, *_ids.txt}
  - youcook2_clip_l14_1fps/{provenance.json, FEATURES_READY.json, index_shard*.jsonl}
  - youcook2_e7_pack.tar (single archive containing pt_e7/ and youcook2_clip_l14_1fps/ when complete,
    after which loose .npz files are removed so `kaggle kernels output` downloads cleanly)

Standard library only at import time.
"""

from __future__ import annotations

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
WORK = Path("/kaggle/tmp") if Path("/kaggle/tmp").is_dir() else Path("/tmp/pbl6_pt_yc2")
FEATURES = "youcook2_clip_l14_1fps"
PREP = "pt_e7"
PACK_NAME = "youcook2_e7_pack.tar"
ANN_NAME = "youcookii_annotations_trainval.json"
SESSION_MINUTES = 660
VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".avi", ".mov")
# Must equal online_lvc_pt.infra.clip_encoder.CLIP_L14 (checked by tests/test_pt_e7_kaggle.py).
EXPECTED_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
EXPECTED_SHA256 = "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb"


def find_file(root: Path, name: str) -> Path | None:
    for dp, _dns, fns in os.walk(root, followlinks=True):
        if name in fns:
            return Path(dp) / name
    return None


def code_root() -> Path:
    marker = find_file(INPUT, "prepare_youcook2_pt.py")
    if marker is None or marker.parent.name != "scripts":
        raise FileNotFoundError("code bundle with scripts/prepare_youcook2_pt.py not attached")
    dest = WORK / "code"
    if not dest.exists():
        shutil.copytree(marker.parents[1], dest, ignore=shutil.ignore_patterns("__pycache__"))
    return dest


def ann_path() -> Path:
    found = find_file(INPUT, ANN_NAME)
    if found is None:
        raise FileNotFoundError(f"YouCook2 annotation file ({ANN_NAME}) not attached under {INPUT}")
    return found


def videos_root() -> Path:
    """Common parent of attached folders containing YouCook2 video files."""
    all_dirs: list[str] = []
    yc_dirs: list[str] = []
    for dp, _dns, fns in os.walk(INPUT, followlinks=True):
        if any(Path(fn).suffix.lower() in VIDEO_EXTS for fn in fns):
            all_dirs.append(dp)
            rel = str(Path(dp).relative_to(INPUT)).lower()
            if "youcook" in rel:
                yc_dirs.append(dp)
    chosen = yc_dirs or all_dirs
    if not chosen:
        raise FileNotFoundError(f"YouCook2 videos ({', '.join(VIDEO_EXTS)}) not attached under {INPUT}")
    return Path(os.path.commonpath(chosen))


def is_final_npz(name: str) -> bool:
    return name.endswith(".npz") and ".tmp" not in name


def remove_stale_temps(out_dir: Path) -> int:
    stale = [p for p in out_dir.glob("*.tmp*") if p.is_file()]
    for p in stale:
        p.unlink()
    return len(stale)


def _same_encoder(provenance_file: Path) -> bool:
    enc = json.loads(provenance_file.read_text(encoding="utf-8")).get("encoder", {})
    return enc.get("revision") == EXPECTED_REVISION and enc.get("weights_sha256") == EXPECTED_SHA256


def reuse_previous(out_dir: Path) -> int:
    """Copy finished .npz files from an attached earlier session output with matching encoder provenance."""
    n = 0
    for dp, _dns, fns in os.walk(INPUT, followlinks=True):
        if Path(dp).name != FEATURES or "provenance.json" not in fns:
            continue
        if not _same_encoder(Path(dp) / "provenance.json"):
            print(f"[E7-RUNNER] skip {dp}: features from a different encoder revision", flush=True)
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


def prepare_cmd(ann: Path, videos: Path, prep_dir: Path) -> list[str]:
    return [
        sys.executable, "-u", "-m", "scripts.prepare_youcook2_pt",
        "--ann", str(ann), "--videos-root", str(videos), "--out-dir", str(prep_dir),
    ]


def extraction_cmd(videos: Path, ids_file: Path, out_dir: Path, shard: int, shards: int, minutes: int) -> list[str]:
    return [
        sys.executable, "-u", "-m", "scripts.extract_pt_clip_features",
        "--videos-root", str(videos), "--ids-file", str(ids_file), "--out-dir", str(out_dir),
        "--shard", str(shard), "--num-shards", str(shards),
        "--max-minutes", str(minutes), "--report-every", "100",
    ]


def summarize(out_dir: Path, expected_ids: set[str]) -> dict:
    rows = []
    for p in sorted(out_dir.glob("index_shard*.jsonl")):
        rows += [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    status: dict[str, int] = {}
    for r in rows:
        status[r["status"]] = status.get(r["status"], 0) + 1
    done = {p.stem for p in out_dir.glob("*.npz") if is_final_npz(p.name)} & expected_ids
    ready = {
        "expected_videos": len(expected_ids),
        "npz_files": len(done),
        "complete": done == expected_ids,
        "index_status_counts": status,
        "not_extracted": len(expected_ids - done),
        "missing_or_error": sorted({r["vid"] for r in rows if r["status"] != "ok"}),
    }
    (out_dir / "FEATURES_READY.json").write_text(json.dumps(ready, indent=1), encoding="utf-8")
    return ready


def pack_outputs(prep_dir: Path, out_dir: Path, pack_path: Path, cleanup_loose_npz: bool = True) -> dict[str, int]:
    """Archive pt_e7/ and youcook2_clip_l14_1fps/ into one uncompressed tar and optionally prune loose .npz."""
    tmp_path = pack_path.with_suffix(".tmp.tar")
    npz_added = 0
    total_added = 0
    with tarfile.open(tmp_path, "w") as tf:
        for p in sorted(prep_dir.iterdir()):
            if p.is_file():
                tf.add(p, arcname=f"{PREP}/{p.name}")
                total_added += 1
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


def main() -> int:
    t0 = time.monotonic()
    WORK.mkdir(parents=True, exist_ok=True)
    ensure_deps()
    code, ann, videos = code_root(), ann_path(), videos_root()
    prep_dir = WORKING / PREP
    out_dir = WORKING / FEATURES
    prep_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(code), "PYTHONUNBUFFERED": "1"}

    print(f"[E7-RUNNER] preparing YouCook2 splits from {ann} and {videos}", flush=True)
    subprocess.run(prepare_cmd(ann, videos, prep_dir), cwd=str(code), env=env, check=True)
    ids_file = prep_dir / "all_ids.txt"
    expected_ids = {ln.strip() for ln in ids_file.read_text(encoding="utf-8").splitlines() if ln.strip()}

    print(
        f"[E7-RUNNER] removed {remove_stale_temps(out_dir)} stale temp files; "
        f"reused {reuse_previous(out_dir)} feature files from an earlier session",
        flush=True,
    )
    shards = gpu_count()
    minutes = int(SESSION_MINUTES - (time.monotonic() - t0) / 60)
    print(f"[E7-RUNNER] {shards} GPU(s), {len(expected_ids)} videos, budget {minutes} min", flush=True)
    procs = [
        subprocess.Popen(
            extraction_cmd(videos, ids_file, out_dir, k, shards, minutes),
            cwd=str(code),
            env={**env, "CUDA_VISIBLE_DEVICES": str(k)},
        )
        for k in range(shards)
    ]
    rcs = [p.wait() for p in procs]
    ready = summarize(out_dir, expected_ids)
    print(
        f"[E7-RUNNER] exit codes {rcs}; "
        f"{json.dumps({k: v for k, v in ready.items() if k != 'missing_or_error'})}",
        flush=True,
    )
    ok_rcs = all(rc in (0, 2) for rc in rcs)
    if ok_rcs and ready["npz_files"] > 0:
        # Prune loose .npz only when complete (or when no more unextracted videos remain); otherwise keep for resume.
        pack_stats = pack_outputs(
            prep_dir, out_dir, WORKING / PACK_NAME, cleanup_loose_npz=bool(ready["complete"])
        )
        print(f"[E7-RUNNER] packed {PACK_NAME}: {json.dumps(pack_stats)}", flush=True)
    return 0 if ok_rcs else 1


if __name__ == "__main__":
    raise SystemExit(main())
