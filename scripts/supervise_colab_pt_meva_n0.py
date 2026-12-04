"""Local Windows/WSL supervisor for Colab L4 Stage 2 N0 run with guaranteed `finally { download; colab stop }`.

Follows AGENTS.md §4 strictly:
  - Allocates one L4 session (`pbl6_n0`).
  - Uploads `v2_code.zip` and `colab_pt_meva_n0_foreground.py`.
  - Runs `colab exec --timeout 18000` in foreground with live output streaming.
  - In `finally`: downloads reports + `meva_n0_pack.tar` (if present), stops the Colab VM, and logs CU balance.

  python -m scripts.supervise_colab_pt_meva_n0
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLAB_BIN = "/root/.local/bin/colab"
SESSION = "pbl6_n0"
CODE_ZIP = ROOT / "output/kaggle_v4_code_bundle/v2_code.zip"
RUNNER_PY = ROOT / "scripts/colab_pt_meva_n0_foreground.py"
LOCAL_OUT = ROOT / "output/pt_n0"
LOCAL_PACK = Path("D:/datasets/meva_n0_pack.tar")
LOCAL_FEATS = Path("D:/datasets/meva_n0_clip_dfine")


def win_to_wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    drive = s[0].lower()
    return f"/mnt/{drive}{s[2:]}"


def run_wsl(*args: str, check: bool = True) -> int:
    cmd = ["wsl", "-u", "root", COLAB_BIN, *args]
    print(f"[SUPERVISOR] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def safe_download(session: str, remote_path: str, local_path: Path) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    rc = run_wsl("download", "-s", session, remote_path, win_to_wsl(local_path), check=False)
    ok = rc == 0 and local_path.exists() and local_path.stat().st_size > 0
    print(f"[SUPERVISOR] download {remote_path} -> {local_path}: {'OK' if ok else 'SKIP/FAIL'}", flush=True)
    return ok


def extract_pack(pack_path: Path, feats_dest: Path, report_dest: Path) -> None:
    tmp = pack_path.parent / "_tmp_meva_n0_extract"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    with tarfile.open(pack_path, "r") as tf:
        tf.extractall(tmp)
    src_feats = tmp / "meva_n0_clip_dfine"
    if src_feats.is_dir():
        if feats_dest.exists():
            shutil.rmtree(feats_dest)
        shutil.move(str(src_feats), str(feats_dest))
    src_rep = tmp / "pt_n0"
    if src_rep.is_dir():
        report_dest.mkdir(parents=True, exist_ok=True)
        for p in src_rep.iterdir():
            if p.is_file():
                shutil.copy2(p, report_dest / p.name)
    shutil.rmtree(tmp)
    pack_path.unlink(missing_ok=True)
    n_npz = sum(1 for _ in feats_dest.glob("*.npz")) if feats_dest.is_dir() else 0
    print(f"[SUPERVISOR] extracted {n_npz} .npz -> {feats_dest}, reports -> {report_dest}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", default="L4", choices=("L4", "T4"))
    ap.add_argument("--session", default=SESSION)
    ap.add_argument("--skip-pack-download", action="store_true")
    args = ap.parse_args(argv)

    if not CODE_ZIP.exists():
        raise FileNotFoundError(f"Missing {CODE_ZIP}; run `python -m scripts.package_kaggle_v4_stage1 --code` first")
    t0 = time.monotonic()
    rc = 1
    started = False
    try:
        run_wsl("usage", check=False)
        run_wsl("new", "-s", args.session, "--gpu", args.gpu)
        started = True
        run_wsl("upload", "-s", args.session, win_to_wsl(CODE_ZIP), "/content/v2_code.zip")
        run_wsl("upload", "-s", args.session, win_to_wsl(RUNNER_PY), "/content/colab_pt_meva_n0_foreground.py")
        rc = run_wsl(
            "exec", "-s", args.session, "--timeout", "18000",
            "-f", win_to_wsl(RUNNER_PY),
            check=False,
        )
        print(f"[SUPERVISOR] exec finished rc={rc} after {(time.monotonic() - t0) / 60:.1f} min", flush=True)
    finally:
        if started:
            print("[SUPERVISOR] entering finally: downloading artifacts before stopping VM...", flush=True)
            safe_download(args.session, "/content/meva_n0_out/N0_REPORT.json", LOCAL_OUT / "N0_REPORT.json")
            safe_download(args.session, "/content/meva_n0_out/N0_REPORT.md", LOCAL_OUT / "N0_REPORT.md")
            safe_download(args.session, "/content/meva_n0_features/FEATURES_READY.json", LOCAL_OUT / "FEATURES_READY.json")
            safe_download(args.session, "/content/meva_n0_features/provenance.json", LOCAL_OUT / "provenance.json")
            pack_ok = False
            if not args.skip_pack_download:
                pack_ok = safe_download(args.session, "/content/meva_n0_pack.tar", LOCAL_PACK)
            run_wsl("stop", "-s", args.session, check=False)
            run_wsl("usage", check=False)
            if pack_ok:
                extract_pack(LOCAL_PACK, LOCAL_FEATS, LOCAL_OUT)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
