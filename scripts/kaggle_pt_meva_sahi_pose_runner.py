"""Kaggle 2x T4 kernel runner for Full MEVA split-v3 extraction (`SAHI 2x2 tight + ViTPose+ Small`).

Attached dataset: `pipilegend/pbl6-meva-sahi-pose-code` (contains code + `meva_n0_events.json.gz` +
`meva_test_new_camera_events.json.gz`). Optional previous kernel output is reused automatically
for multi-session resume if needed.

Runs a 1-video smoke test first, then launches 2 parallel shards (1 per T4 GPU) for all 1,218 videos
(291 `test_new_camera` + 927 `train+val`, physically separated into `meva_full_sahi_pose_test` and
`meva_full_sahi_pose_trainval`), packs verified `.tar` archives, and writes `FEATURES_READY.json`.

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
WORK = Path("/kaggle/tmp") if Path("/kaggle/tmp").is_dir() else Path("/tmp/pbl6_meva_sp_full")
TV_NAME = "meva_full_sahi_pose_trainval"
TEST_NAME = "meva_full_sahi_pose_test"
TV_EVENTS_REL = "output/pt_n0/meva_n0_events.json.gz"
TEST_EVENTS_REL = "output/pt_n1/meva_test_new_camera_events.json.gz"
SESSION_MINUTES = 600


def find_file(root: Path, name: str) -> Path | None:
    for dp, _dns, fns in os.walk(root, followlinks=True):
        if name in fns:
            return Path(dp) / name
    return None


def code_root() -> Path:
    marker = find_file(INPUT, "extract_pt_meva_sahi_pose_full.py")
    if marker is None or marker.parent.name != "scripts":
        raise FileNotFoundError("code bundle with scripts/extract_pt_meva_sahi_pose_full.py not attached")
    dest = WORK / "code"
    if not dest.exists():
        shutil.copytree(marker.parents[1], dest, ignore=shutil.ignore_patterns("__pycache__"))
    return dest


def gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False).stdout
        return max(1, sum(1 for line in out.splitlines() if line.startswith("GPU ")))
    except FileNotFoundError:
        return 1


def ensure_deps() -> None:
    try:
        from transformers import (  # noqa: F401
            DFineForObjectDetection,
            VitPoseForPoseEstimation,
        )
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.49.0"], check=True)


def is_final_npz(name: str) -> bool:
    return name.endswith(".npz") and ".tmp" not in name


def _resolve_json(path: Path) -> Path:
    return path if path.exists() else path.with_suffix("")


def _load_ids(path: Path) -> set[str]:
    p = _resolve_json(path)
    with gzip.open(p, "rt", encoding="utf-8") if p.suffix == ".gz" else p.open(encoding="utf-8") as fh:
        return {v["video_id"] for v in json.load(fh)["videos"]}


def reuse_previous(tv_dir: Path, test_dir: Path) -> dict[str, int]:
    reused = {"trainval": 0, "test": 0}
    for dp, _dns, fns in os.walk(INPUT, followlinks=True):
        for fn in fns:
            if fn in (f"{TV_NAME}.tar", f"{TEST_NAME}.tar"):
                target_parent = WORKING
                with tarfile.open(Path(dp) / fn, "r") as tf:
                    tf.extractall(target_parent)
                key = "trainval" if fn.startswith(TV_NAME) else "test"
                d = tv_dir if key == "trainval" else test_dir
                reused[key] = sum(1 for p in d.glob("*.npz") if is_final_npz(p.name))
    return reused


def pack_dir(src_dir: Path, arc_root: str, pack_path: Path) -> dict[str, int]:
    tmp_path = pack_path.with_suffix(".tmp.tar")
    npz_added = 0
    total_added = 0
    with tarfile.open(tmp_path, "w") as tf:
        for p in sorted(src_dir.iterdir()):
            if not p.is_file() or ".tmp" in p.name:
                continue
            tf.add(p, arcname=f"{arc_root}/{p.name}")
            total_added += 1
            if is_final_npz(p.name):
                npz_added += 1
    with tarfile.open(tmp_path, "r") as tf:
        chk = sum(1 for m in tf.getmembers() if m.isfile() and is_final_npz(Path(m.name).name))
    if chk != npz_added:
        raise RuntimeError(f"tar mismatch for {pack_path}: {chk} != {npz_added}")
    os.replace(tmp_path, pack_path)
    for p in sorted(src_dir.glob("*.npz")):
        if is_final_npz(p.name):
            p.unlink()
    return {"files_archived": total_added, "npz_archived": npz_added}


def main() -> int:
    t0 = time.monotonic()
    WORK.mkdir(parents=True, exist_ok=True)
    ensure_deps()
    root = code_root()
    tv_events = _resolve_json(root / TV_EVENTS_REL)
    test_events = _resolve_json(root / TEST_EVENTS_REL)
    tv_ids = _load_ids(tv_events)
    test_ids = _load_ids(test_events)

    tv_dir = WORKING / TV_NAME
    test_dir = WORKING / TEST_NAME
    tv_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    reused = reuse_previous(tv_dir, test_dir)
    n_gpus = gpu_count()
    print(
        f"[MEVA-FULL-RUNNER] tv={len(tv_ids)} test={len(test_ids)} reused={reused} gpus={n_gpus}",
        flush=True,
    )

    # Pre-flight 1-video smoke test on GPU 0 (if nothing reused yet)
    if reused["trainval"] == 0 and reused["test"] == 0:
        env0 = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONPATH": str(root)}
        smoke_cmd = [
            sys.executable, "-u", "-m", "scripts.extract_pt_meva_sahi_pose_full",
            "--trainval-events", str(tv_events),
            "--test-events", str(test_events),
            "--trainval-dir", str(tv_dir),
            "--test-dir", str(test_dir),
            "--shard", "0", "--num-shards", str(n_gpus),
            "--max-minutes", "15", "--limit", "1",
            "--tmp-dir", str(WORK / "tmp_smoke"),
        ]
        subprocess.run(smoke_cmd, cwd=root, env=env0, check=True)
        n_smoke = sum(1 for p in test_dir.glob("*.npz") if is_final_npz(p.name)) + sum(
            1 for p in tv_dir.glob("*.npz") if is_final_npz(p.name)
        )
        if n_smoke < 1:
            raise RuntimeError("1-video smoke produced 0 npz files; aborting.")
        print(f"[MEVA-FULL-RUNNER] smoke PASS ({n_smoke} npz in {time.monotonic() - t0:.1f}s)", flush=True)

    # Full extraction across all GPUs
    procs = []
    for s in range(n_gpus):
        env_s = {**os.environ, "CUDA_VISIBLE_DEVICES": str(s), "PYTHONPATH": str(root)}
        cmd = [
            sys.executable, "-u", "-m", "scripts.extract_pt_meva_sahi_pose_full",
            "--trainval-events", str(tv_events),
            "--test-events", str(test_events),
            "--trainval-dir", str(tv_dir),
            "--test-dir", str(test_dir),
            "--shard", str(s), "--num-shards", str(n_gpus),
            "--max-minutes", str(SESSION_MINUTES),
            "--tmp-dir", str(WORK / f"tmp_s{s}"),
        ]
        procs.append(subprocess.Popen(cmd, cwd=root, env=env_s))
    rcs = [p.wait() for p in procs]

    # Tally skipped IR from shard logs
    ir_ids: set[str] = set()
    err_rows: list[dict] = []
    for p in sorted(tv_dir.glob("index_shard*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") == "skipped_ir":
                ir_ids.add(r["vid"])
            elif r.get("status") not in ("ok", "skipped_ir"):
                err_rows.append(r)

    tv_done = {p.stem for p in tv_dir.glob("*.npz") if is_final_npz(p.name)} & tv_ids
    test_done = {p.stem for p in test_dir.glob("*.npz") if is_final_npz(p.name)} & test_ids
    ready = {
        "trainval_expected": len(tv_ids),
        "trainval_npz": len(tv_done),
        "trainval_skipped_ir": len(ir_ids & tv_ids),
        "trainval_remaining": len(tv_ids - tv_done - ir_ids),
        "test_expected": len(test_ids),
        "test_npz": len(test_done),
        "test_skipped_ir": len(ir_ids & test_ids),
        "test_remaining": len(test_ids - test_done - ir_ids),
        "complete": (tv_ids <= (tv_done | ir_ids)) and (test_ids <= (test_done | ir_ids)),
        "error_count": len(err_rows),
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "shard_rcs": rcs,
    }
    (WORKING / "FEATURES_READY.json").write_text(json.dumps(ready, indent=2), encoding="utf-8")
    (tv_dir / "FEATURES_READY.json").write_text(json.dumps(ready, indent=2), encoding="utf-8")
    (test_dir / "FEATURES_READY.json").write_text(json.dumps(ready, indent=2), encoding="utf-8")

    pk_test = pack_dir(test_dir, TEST_NAME, WORKING / f"{TEST_NAME}.tar")
    pk_tv = pack_dir(tv_dir, TV_NAME, WORKING / f"{TV_NAME}.tar")
    print(f"[MEVA-FULL-RUNNER] PACKED test={pk_test} trainval={pk_tv}", flush=True)
    print(f"[MEVA-FULL-RUNNER] READY: {json.dumps(ready)}", flush=True)
    return 0 if all(rc == 0 for rc in rcs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
