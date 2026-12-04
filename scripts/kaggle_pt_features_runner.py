"""Kaggle kernel (E2): frozen CLIP ViT-L/14 features at 1 fps for every ActivityNet Captions video of split v4
(train 9,509 + dev 500 + test 4,917), one extraction process per GPU.

Inputs (attached): pbl6-v4-code (code zip, auto-extracted), almirneto/activitynet-captions (videos + val json).
Optional: the output of an earlier run of this kernel; its finished .npz files are reused, so a second session
only extracts what is missing. The CLIP weights are downloaded from Hugging Face at the pinned revision and
checked against the pinned sha256 (internet must be on).

Output: /kaggle/working/anet_clip_l14_1fps/{<vid>.npz, index_shard*.jsonl, provenance.json, FEATURES_READY.json}.
Standard library only at import time.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
WORK = Path("/kaggle/tmp") if Path("/kaggle/tmp").is_dir() else Path("/tmp/pbl6_pt")
FEATURES = "anet_clip_l14_1fps"
SESSION_MINUTES = 660  # Kaggle GPU session 12 h; leave time for packing the output
# must equal online_lvc_pt.infra.clip_encoder.CLIP_L14 (checked by tests/test_pt_features_runner.py)
EXPECTED_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
EXPECTED_SHA256 = "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb"


def find_file(root: Path, name: str) -> Path | None:
    for dp, _dns, fns in os.walk(root, followlinks=True):
        if name in fns:
            return Path(dp) / name
    return None


def code_root() -> Path:
    marker = find_file(INPUT, "extract_pt_clip_features.py")
    if marker is None or marker.parent.name != "scripts":
        raise FileNotFoundError("code bundle with scripts/extract_pt_clip_features.py not attached")
    dest = WORK / "code"
    if not dest.exists():
        shutil.copytree(marker.parents[1], dest, ignore=shutil.ignore_patterns("__pycache__"))
    return dest


VIDEO_EXTS = (".mp4", ".mkv", ".webm")


def anet_root() -> Path:
    """Common parent of every attached folder holding ActivityNet videos (v_<youtube id>.<ext>)."""
    dirs = [dp for dp, _dns, fns in os.walk(INPUT, followlinks=True)
            if any(f.startswith("v_") and f.endswith(VIDEO_EXTS) for f in fns)]
    if not dirs:
        raise FileNotFoundError("ActivityNet Captions videos (v_*.mp4) not attached")
    return Path(os.path.commonpath(dirs))


def is_final_npz(name: str) -> bool:
    """A finished feature file `<vid>.npz` (temp files from a killed writer are `<vid>.tmp<pid>.npz`)."""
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
    """Copy finished .npz files from an attached earlier output of this kernel made with the same encoder."""
    n = 0
    for dp, _dns, fns in os.walk(INPUT, followlinks=True):
        if Path(dp).name != FEATURES or "provenance.json" not in fns:
            continue
        if not _same_encoder(Path(dp) / "provenance.json"):
            print(f"[PT-RUNNER] skip {dp}: features from a different encoder revision", flush=True)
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


def extraction_cmd(code: Path, videos: Path, out_dir: Path, shard: int, shards: int, minutes: int) -> list[str]:
    return [sys.executable, "-u", "-m", "scripts.extract_pt_clip_features", "--videos-root", str(videos),
            "--split-json", str(code / "output/split_v4/split_v4.json"), "--lists", "train", "dev", "test",
            "--out-dir", str(out_dir), "--shard", str(shard), "--num-shards", str(shards),
            "--max-minutes", str(minutes), "--report-every", "250"]


def summarize(out_dir: Path, expected_ids: set[str]) -> dict:
    rows = []
    for p in sorted(out_dir.glob("index_shard*.jsonl")):
        rows += [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    status: dict[str, int] = {}
    for r in rows:
        status[r["status"]] = status.get(r["status"], 0) + 1
    done = {p.stem for p in out_dir.glob("*.npz") if is_final_npz(p.name)} & expected_ids
    ready = {"expected_videos": len(expected_ids), "npz_files": len(done), "complete": done == expected_ids,
             "index_status_counts": status, "not_extracted": len(expected_ids - done),
             "missing_or_error": sorted({r["vid"] for r in rows if r["status"] != "ok"})}
    (out_dir / "FEATURES_READY.json").write_text(json.dumps(ready, indent=1), encoding="utf-8")
    return ready


def main() -> int:
    t0 = time.monotonic()
    WORK.mkdir(parents=True, exist_ok=True)
    ensure_deps()
    code, videos = code_root(), anet_root()
    out_dir = WORKING / FEATURES
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[PT-RUNNER] removed {remove_stale_temps(out_dir)} stale temp files; "
          f"reused {reuse_previous(out_dir)} feature files from an earlier session", flush=True)
    split = json.loads((code / "output/split_v4/split_v4.json").read_text(encoding="utf-8"))["activitynet"]
    expected_ids = set(split["train"]) | set(split["dev"]) | set(split["test"])
    shards = gpu_count()
    minutes = int(SESSION_MINUTES - (time.monotonic() - t0) / 60)
    env = {**os.environ, "PYTHONPATH": str(code), "PYTHONUNBUFFERED": "1"}
    print(f"[PT-RUNNER] {shards} GPU(s), {len(expected_ids)} videos, budget {minutes} min, videos under {videos}", flush=True)
    procs = [subprocess.Popen(extraction_cmd(code, videos, out_dir, k, shards, minutes), cwd=str(code),
                              env={**env, "CUDA_VISIBLE_DEVICES": str(k)}) for k in range(shards)]
    rcs = [p.wait() for p in procs]
    ready = summarize(out_dir, expected_ids)
    print(f"[PT-RUNNER] exit codes {rcs}; {json.dumps({k: v for k, v in ready.items() if k != 'missing_or_error'})}",
          flush=True)
    return 0 if all(rc in (0, 2) for rc in rcs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
