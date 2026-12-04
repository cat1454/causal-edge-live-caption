"""Foreground Colab L4 Runner for Stage 2 N0 (MEVA full-res person crop vs full-frame CLIP + D-FINE-M).

Follows AGENTS.md §4 strictly:
  - Runs foreground inside `colab exec --timeout 18000` with live stdout streaming (no drivemount, no Popen detach).
  - Extracts uploaded `/content/v2_code.zip` (which includes `online_lvc_pt/`, `scripts/`, and
    `output/pt_n0/meva_n0_events.json.gz`).
  - Runs a 2-video validation smoke gate first (aborts in <2 min if anything fails).
  - Streams all 927 MEVA train+validation videos from public Kitware S3 (one-by-one delete, <250 MB RAM,
    hard 150-minute budget cap so total CU stays strictly <= 6 CU).
  - Runs `scripts.eval_pt_n0_meva_probe` right on the L4 VM (writes `N0_REPORT.json` + `N0_REPORT.md`).
  - Archives all features + reports into `/content/meva_n0_pack.tar`.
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
WORK_TMP = Path("/tmp/pbl6_n0")
FEAT_DIR = Path("/content/meva_n0_features")
REPORT_DIR = Path("/content/meva_n0_out")
PACK_PATH = Path("/content/meva_n0_pack.tar")
EVENTS_REL = "output/pt_n0/meva_n0_events.json.gz"
MAX_EXTRACT_MINUTES = 85


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _run_streamed(cmd: list[str], cwd: Path, env: dict[str, str]) -> int:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


def ensure_deps() -> None:
    try:
        import av  # noqa: F401
    except ImportError:
        log("[SETUP] Installing av...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "av"], check=True)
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
        "expected_videos": len(expected_ids),
        "npz_files": len(done),
        "skipped_ir": len(ir),
        "complete": (done | ir) == expected_ids,
        "index_status_counts": status,
        "not_extracted": len(expected_ids - (done | ir)),
    }
    (out_dir / "FEATURES_READY.json").write_text(json.dumps(ready, indent=1), encoding="utf-8")
    return ready


def pack_all(feat_dir: Path, report_dir: Path, pack_path: Path) -> dict[str, int]:
    tmp = pack_path.with_suffix(".tmp.tar")
    npz_cnt, total_cnt = 0, 0
    with tarfile.open(tmp, "w") as tf:
        for p in sorted(feat_dir.iterdir()):
            if not p.is_file() or ".tmp" in p.name:
                continue
            tf.add(p, arcname=f"meva_n0_clip_dfine/{p.name}")
            total_cnt += 1
            if is_final_npz(p.name):
                npz_cnt += 1
        if report_dir.is_dir():
            for p in sorted(report_dir.iterdir()):
                if p.is_file():
                    tf.add(p, arcname=f"pt_n0/{p.name}")
                    total_cnt += 1
    os.replace(tmp, pack_path)
    return {"files_archived": total_cnt, "npz_archived": npz_cnt, "pack_mb": round(pack_path.stat().st_size / 1e6, 1)}


def main() -> int:
    t0 = time.monotonic()
    log("[SETUP] Starting Colab L4 Stage 2 N0 foreground runner")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=False)
    ensure_deps()

    assert V2_ZIP.exists(), f"Missing uploaded {V2_ZIP}"
    code_dir = WORK_TMP / "code"
    if code_dir.exists():
        shutil.rmtree(code_dir)
    code_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(V2_ZIP, "r") as zf:
        zf.extractall(code_dir)
    events = code_dir / EVENTS_REL
    assert events.exists(), f"Missing {events} inside {V2_ZIP}"
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(code_dir)

    # 1. Fail-fast 2-video validation smoke gate before full S3 streaming
    log("[STAGE] SMOKE_2_VIDEOS")
    smoke_cmd = [
        sys.executable, "-u", "-m", "scripts.extract_pt_meva_n0_features",
        "--events", str(events), "--out-dir", str(FEAT_DIR),
        "--splits", "validation", "--limit", "2",
        "--download-workers", "2", "--prefetch", "2",
        "--clip-batch", "128", "--det-batch", "32",
        "--max-minutes", "10", "--report-every", "1",
        "--tmp-dir", str(WORK_TMP / "avi_tmp"),
    ]
    smoke_rc = _run_streamed(smoke_cmd, code_dir, env)
    n_smoke = sum(1 for p in FEAT_DIR.glob("*.npz") if is_final_npz(p.name))
    if smoke_rc != 0 or n_smoke == 0:
        log(f"[ABORT] Smoke failed (rc={smoke_rc}, npz={n_smoke})")
        return 1
    log(f"[SMOKE_OK] {n_smoke} video(s) extracted cleanly; launching full 927-video N0 extraction")

    # 2. Full train + validation extraction (interleaved by camera, hard 85-min cap -> strictly <= 4.5 CU on L4)
    full_cmd = [
        sys.executable, "-u", "-m", "scripts.extract_pt_meva_n0_features",
        "--events", str(events), "--out-dir", str(FEAT_DIR),
        "--download-workers", "4", "--prefetch", "6",
        "--clip-batch", "128", "--det-batch", "32", "--max-per-label", "12",
        "--max-minutes", str(MAX_EXTRACT_MINUTES), "--report-every", "25",
        "--tmp-dir", str(WORK_TMP / "avi_tmp"),
    ]
    rc = _run_streamed(full_cmd, code_dir, env)
    ready = summarize_features(FEAT_DIR, events)
    log(f"[EXTRACT_DONE] rc={rc} ready={json.dumps(ready)}")

    # 3. Run N0 probe right on L4 (takes ~30s) so we get N0_REPORT even before downloading features
    if ready["npz_files"] >= 20:
        log("[STAGE] RUNNING_N0_PROBE_ON_L4")
        probe_cmd = [
            sys.executable, "-u", "-m", "scripts.eval_pt_n0_meva_probe",
            "--features-dir", str(FEAT_DIR), "--out-dir", str(REPORT_DIR),
        ]
        probe_rc = _run_streamed(probe_cmd, code_dir, env)
        log(f"[PROBE_DONE] rc={probe_rc}")

    # 4. Pack all .npz features + N0 reports into one tar for clean download
    pack_stats = pack_all(FEAT_DIR, REPORT_DIR, PACK_PATH)
    log(f"[PACK_DONE] {json.dumps(pack_stats)} elapsed_min={(time.monotonic() - t0) / 60:.1f}")
    log("COLAB_PT_MEVA_N0_DONE_OK")
    return 0 if rc in (0, 2) else rc


if __name__ == "__main__":
    rc = main()
    if rc != 0:
        raise RuntimeError(f"colab_pt_meva_n0_foreground exited with rc={rc}")
