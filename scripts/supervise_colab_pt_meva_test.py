"""Local Windows/WSL supervisor for Colab L4 Stage 2 Part C (`test_new_camera` extraction).

Follows AGENTS.md §4 strictly:
  - Allocates one L4 session (`pbl6_test_new_cam`).
  - Uploads `v2_code.zip`, `meva_test_new_camera_events.json.gz`, and `colab_pt_meva_test_foreground.py`.
  - Runs `colab exec --timeout 18000` in foreground with live output streaming.
  - In `finally`: downloads `FEATURES_READY.json`, `provenance.json`, and `meva_test_new_camera_pack.tar`,
    stops the Colab VM, logs CU balance, and extracts to `D:/datasets/meva_test_new_camera_clip_dfine/`.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

from scripts.supervise_colab_pt_meva_n0 import COLAB_BIN, run_wsl, safe_download, win_to_wsl

ROOT = Path(__file__).resolve().parents[1]
SESSION = "pbl6_test_new_cam"
CODE_ZIP = ROOT / "output/pt_n1/pt_test_code.zip"
EVENTS_GZ = ROOT / "output/pt_n1/meva_test_new_camera_events.json.gz"
RUNNER_PY = ROOT / "scripts/colab_pt_meva_test_foreground.py"
LOCAL_OUT = ROOT / "output/pt_n1/test_new_camera"
LOCAL_PACK = Path("D:/datasets/meva_test_new_camera_pack.tar")
LOCAL_FEATS = Path("D:/datasets/meva_test_new_camera_clip_dfine")


def extract_pack(pack_path: Path, feats_dest: Path) -> None:
    tmp = pack_path.parent / "_tmp_meva_test_extract"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with tarfile.open(pack_path, "r") as tf:
        tf.extractall(tmp)
    src = tmp / "meva_test_new_camera_clip_dfine"
    if src.is_dir():
        if feats_dest.exists():
            shutil.rmtree(feats_dest)
        shutil.move(str(src), str(feats_dest))
    shutil.rmtree(tmp)
    pack_path.unlink(missing_ok=True)
    n_npz = sum(1 for _ in feats_dest.glob("*.npz")) if feats_dest.is_dir() else 0
    print(f"[SUPERVISOR] extracted {n_npz} .npz -> {feats_dest}", flush=True)


def _capture_wsl(*args: str) -> str:
    res = subprocess.run(["wsl", "-u", "root", COLAB_BIN, *args], capture_output=True, text=True, check=False)
    return (res.stdout or "") + (res.stderr or "")


def watch_running_session(session: str, poll_sec: int = 45, max_minutes: int = 85) -> int:
    """Wait for an already-BUSY Colab execution to finish without interrupting it, printing .npz progress."""
    t0 = time.monotonic()
    while (time.monotonic() - t0) < max_minutes * 60:
        status_out = _capture_wsl("status", "-s", session).strip()
        ls_out = _capture_wsl("ls", "-s", session, "/content/meva_test_new_camera_features")
        n_npz = sum(1 for ln in ls_out.splitlines() if ln.strip().endswith(".npz") and ".tmp" not in ln)
        root_ls = _capture_wsl("ls", "-s", session, "/content")
        has_pack = any(ln.strip() == "meva_test_new_camera_pack.tar" for ln in root_ls.splitlines())
        elapsed = (time.monotonic() - t0) / 60.0
        print(f"[WATCH t={elapsed:.1f}m] npz={n_npz} pack={has_pack} | {status_out.splitlines()[0] if status_out else ''}", flush=True)
        if has_pack or ("BUSY" not in status_out):
            return 0 if has_pack else 1
        time.sleep(poll_sec)
    print(f"[WATCH] reached max_minutes={max_minutes}; entering finally to download & stop VM", flush=True)
    return 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", default="L4", choices=("L4", "T4"))
    ap.add_argument("--session", default=SESSION)
    ap.add_argument("--reuse-session", action="store_true", help="Attach to an already-created active session")
    ap.add_argument("--watch-running", action="store_true", help="Watch an already-BUSY execution, then download & stop")
    args = ap.parse_args(argv)

    if not args.watch_running:
        if not CODE_ZIP.exists():
            raise FileNotFoundError(f"Missing {CODE_ZIP}")
        if not EVENTS_GZ.exists():
            raise FileNotFoundError(f"Missing {EVENTS_GZ}")

    t0 = time.monotonic()
    rc = 1
    started = args.reuse_session or args.watch_running
    try:
        run_wsl("usage", check=False)
        if args.watch_running:
            rc = watch_running_session(args.session)
            print(f"[SUPERVISOR] watched session finished rc={rc} after {(time.monotonic() - t0) / 60:.1f} min", flush=True)
        else:
            if not args.reuse_session:
                alloc_rc = run_wsl("new", "-s", args.session, "--gpu", args.gpu, check=False)
                if alloc_rc != 0 and args.gpu == "L4":
                    print("[SUPERVISOR] L4 unavailable (503); falling back to T4...", flush=True)
                    run_wsl("new", "-s", args.session, "--gpu", "T4", check=True)
                elif alloc_rc != 0:
                    raise RuntimeError(f"colab new --gpu {args.gpu} failed with rc={alloc_rc}")
                started = True
            run_wsl("upload", "-s", args.session, win_to_wsl(CODE_ZIP), "/content/v2_code.zip")
            run_wsl("upload", "-s", args.session, win_to_wsl(EVENTS_GZ), "/content/meva_test_new_camera_events.json.gz")
            run_wsl("upload", "-s", args.session, win_to_wsl(RUNNER_PY), "/content/colab_pt_meva_test_foreground.py")
            rc = run_wsl(
                "exec", "-s", args.session, "--timeout", "18000",
                "-f", win_to_wsl(RUNNER_PY),
                check=False,
            )
            print(f"[SUPERVISOR] exec finished rc={rc} after {(time.monotonic() - t0) / 60:.1f} min", flush=True)
    finally:
        if started:
            print("[SUPERVISOR] entering finally: downloading artifacts before stopping VM...", flush=True)
            safe_download(args.session, "/content/meva_test_new_camera_features/FEATURES_READY.json", LOCAL_OUT / "FEATURES_READY.json")
            safe_download(args.session, "/content/meva_test_new_camera_features/provenance.json", LOCAL_OUT / "provenance.json")
            pack_ok = safe_download(args.session, "/content/meva_test_new_camera_pack.tar", LOCAL_PACK)
            run_wsl("stop", "-s", args.session, check=False)
            run_wsl("usage", check=False)
            if pack_ok:
                extract_pack(LOCAL_PACK, LOCAL_FEATS)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
