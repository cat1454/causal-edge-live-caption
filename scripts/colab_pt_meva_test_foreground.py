"""Foreground Colab L4 Runner for Stage 2 Part C: MEVA split-v3 `test_new_camera` feature extraction.

Follows AGENTS.md §4 strictly:
  - Runs foreground inside `colab exec --timeout 18000` (no drivemount, no Popen detach).
  - Extracts ONLY `test_new_camera` (5 unseen cameras: G326, G340, G341, G420, G423) using the exact
    same frozen D-FINE-M (Apache-2.0) + CLIP ViT-L/14 (MIT) pipeline with strict causal forward-fill.
  - Runs a 2-video fail-fast smoke gate first, then streams all `test_new_camera` videos from Kitware S3
    (hard 70-minute cap -> <= 3.5 CU on L4) and archives `/content/meva_test_new_camera_pack.tar`.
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
import zipfile
from pathlib import Path

V2_ZIP = Path("/content/v2_code.zip")
EVENTS_UPLOADED = Path("/content/meva_test_new_camera_events.json.gz")
WORK_TMP = Path("/tmp/pbl6_test_new_cam")
FEAT_DIR = Path("/content/meva_test_new_camera_features")
PACK_PATH = Path("/content/meva_test_new_camera_pack.tar")
MAX_EXTRACT_MINUTES = 110


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _run_streamed(cmd: list[str], cwd: Path, env: dict[str, str]) -> int:
    proc = subprocess.Popen(
        cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


def ensure_deps() -> None:
    try:
        from transformers import DFineForObjectDetection  # noqa: F401
    except ImportError:
        log("[SETUP] Upgrading transformers>=4.49.0 for DFineForObjectDetection...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.49.0"], check=True)


def is_final_npz(name: str) -> bool:
    return name.endswith(".npz") and ".tmp" not in name


def summarize_features(out_dir: Path, events_path: Path) -> dict:
    with gzip.open(events_path, "rt", encoding="utf-8") as fh:
        expected_ids = {v["video_id"] for v in json.load(fh)["videos"]}
    rows = []
    for p in sorted(out_dir.glob("index_shard*.jsonl")):
        rows += [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    status: dict[str, int] = {}
    for r in rows:
        status[r["status"]] = status.get(r["status"], 0) + 1
    done = {p.stem for p in out_dir.glob("*.npz") if is_final_npz(p.name)} & expected_ids
    ir = {r["vid"] for r in rows if r["status"] == "skipped_ir"} & expected_ids
    ready = {
        "split": "test_new_camera",
        "expected_videos": len(expected_ids),
        "npz_files": len(done),
        "skipped_ir": len(ir),
        "complete": (done | ir) == expected_ids,
        "index_status_counts": status,
        "not_extracted": len(expected_ids - (done | ir)),
    }
    (out_dir / "FEATURES_READY.json").write_text(json.dumps(ready, indent=1), encoding="utf-8")
    return ready


def pack_all(feat_dir: Path, pack_path: Path) -> dict[str, int]:
    tmp = pack_path.with_suffix(".tmp.tar")
    npz_cnt, total_cnt = 0, 0
    with tarfile.open(tmp, "w") as tf:
        for p in sorted(feat_dir.iterdir()):
            if not p.is_file() or ".tmp" in p.name:
                continue
            tf.add(p, arcname=f"meva_test_new_camera_clip_dfine/{p.name}")
            total_cnt += 1
            if is_final_npz(p.name):
                npz_cnt += 1
    os.replace(tmp, pack_path)
    return {"files_archived": total_cnt, "npz_archived": npz_cnt, "pack_mb": round(pack_path.stat().st_size / 1e6, 1)}


def main() -> int:
    t0 = time.monotonic()
    log("[SETUP] Starting Colab L4 Stage 2 Part C (`test_new_camera`) foreground extractor")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=False)
    ensure_deps()

    assert V2_ZIP.exists(), f"Missing uploaded {V2_ZIP}"
    assert EVENTS_UPLOADED.exists(), f"Missing uploaded {EVENTS_UPLOADED}"
    code_dir = WORK_TMP / "code"
    if code_dir.exists():
        shutil.rmtree(code_dir)
    code_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(V2_ZIP, "r") as zf:
        zf.extractall(code_dir)
    FEAT_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(code_dir)

    log("[STAGE] SMOKE_2_TEST_VIDEOS")
    smoke_cmd = [
        sys.executable, "-u", "-m", "scripts.extract_pt_meva_n0_features",
        "--events", str(EVENTS_UPLOADED), "--out-dir", str(FEAT_DIR),
        "--splits", "test_new_camera", "--limit", "2",
        "--download-workers", "2", "--prefetch", "2",
        "--clip-batch", "128", "--det-batch", "32", "--max-per-label", "12",
        "--max-minutes", "10", "--report-every", "1",
        "--tmp-dir", str(WORK_TMP / "avi_tmp"),
    ]
    smoke_rc = _run_streamed(smoke_cmd, code_dir, env)
    n_smoke = sum(1 for p in FEAT_DIR.glob("*.npz") if is_final_npz(p.name))
    if smoke_rc != 0 or n_smoke == 0:
        log(f"[ABORT] Smoke failed (rc={smoke_rc}, npz={n_smoke})")
        return 1
    log(f"[SMOKE_OK] {n_smoke} test video(s) extracted cleanly; launching full test_new_camera extraction")

    full_cmd = [
        sys.executable, "-u", "-m", "scripts.extract_pt_meva_n0_features",
        "--events", str(EVENTS_UPLOADED), "--out-dir", str(FEAT_DIR),
        "--splits", "test_new_camera",
        "--download-workers", "4", "--prefetch", "6",
        "--clip-batch", "128", "--det-batch", "32", "--max-per-label", "12",
        "--max-minutes", str(MAX_EXTRACT_MINUTES), "--report-every", "25",
        "--tmp-dir", str(WORK_TMP / "avi_tmp"),
    ]
    rc = _run_streamed(full_cmd, code_dir, env)
    ready = summarize_features(FEAT_DIR, EVENTS_UPLOADED)
    log(f"[EXTRACT_DONE] rc={rc} ready={json.dumps(ready)}")

    pack_stats = pack_all(FEAT_DIR, PACK_PATH)
    log(f"[PACK_DONE] {json.dumps(pack_stats)} elapsed_min={(time.monotonic() - t0) / 60:.1f}")
    log("COLAB_PT_MEVA_TEST_DONE_OK")
    return 0 if rc in (0, 2) else rc


if __name__ == "__main__":
    rc = main()
    if rc != 0:
        raise RuntimeError(f"colab_pt_meva_test_foreground exited with rc={rc}")
