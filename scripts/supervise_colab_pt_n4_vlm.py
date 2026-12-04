"""Local Windows/WSL supervisor for Colab L4 Stage 2 N4 (`Qwen/Qwen3-VL-8B-Instruct` bf16 offline teacher).

Follows AGENTS.md §4 strictly:
  - Allocates one Colab L4 (24 GB VRAM) session (`pbl6_n4_vlm8b`).
  - Uploads `output/pt_n4/vlm_strips.zip` (~60-80 MB), `tubes_manifest.jsonl`, and `colab_pt_n4_vlm_teacher.py`.
  - Runs `colab exec --timeout 18000` in foreground with live output streaming.
  - In `finally`: downloads `vlm_silver_raw.jsonl` (~1-2 MB) + `TEACHER_SUMMARY.json`, stops the VM,
    and prints remaining Colab CU balance.
"""

from __future__ import annotations

import argparse
import time
import zipfile
from pathlib import Path

from scripts.supervise_colab_pt_meva_n0 import run_wsl, safe_download, win_to_wsl

ROOT = Path(__file__).resolve().parents[1]
SESSION = "pbl6_n4_vlm8b"
STRIPS_ZIP = ROOT / "output/pt_n4/vlm_strips.zip"
MANIFEST = ROOT / "output/pt_n4/tubes_manifest.jsonl"
RUNNER_PY = ROOT / "scripts/colab_pt_n4_vlm_teacher.py"
LOCAL_OUT = ROOT / "output/pt_n4"
CHUNK_MAX_BYTES = 16 * 1024 * 1024  # <= 16 MB per chunk (well below Colab /api/contents limit)


def split_strips_zip(src_zip: Path, chunk_dir: Path) -> list[Path]:
    """Split a large storyboard zip into <=16 MB chunk zips for reliable Colab upload."""
    chunk_dir.mkdir(parents=True, exist_ok=True)
    for old in chunk_dir.glob("vlm_strips_part*.zip"):
        old.unlink()
    parts: list[Path] = []
    part_idx = 0
    cur_bytes = 0
    cur_path = chunk_dir / f"vlm_strips_part{part_idx}.zip"
    cur_zf = zipfile.ZipFile(cur_path, "w", compression=zipfile.ZIP_STORED)
    parts.append(cur_path)
    try:
        with zipfile.ZipFile(src_zip, "r") as zsrc:
            seen: dict[str, bytes] = {}
            for info in zsrc.infolist():
                seen[info.filename] = zsrc.read(info.filename)
            for name, raw in seen.items():
                if cur_bytes > 0 and cur_bytes + len(raw) > CHUNK_MAX_BYTES:
                    cur_zf.close()
                    part_idx += 1
                    cur_bytes = 0
                    cur_path = chunk_dir / f"vlm_strips_part{part_idx}.zip"
                    cur_zf = zipfile.ZipFile(cur_path, "w", compression=zipfile.ZIP_STORED)
                    parts.append(cur_path)
                cur_zf.writestr(name, raw)
                cur_bytes += len(raw)
    finally:
        cur_zf.close()
    print(f"[SUPERVISOR] split {src_zip.name} -> {len(parts)} chunks (<=16 MB each)", flush=True)
    return parts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", default="T4", choices=("T4", "L4", "A100"))
    ap.add_argument("--session", default=SESSION)
    ap.add_argument("--reuse-session", action="store_true", help="Attach to an already-running session with chunks uploaded.")
    args = ap.parse_args(argv)

    for p in (STRIPS_ZIP, MANIFEST, RUNNER_PY):
        if not p.exists():
            raise FileNotFoundError(f"Missing required input: {p}")

    chunk_paths = [] if args.reuse_session else split_strips_zip(STRIPS_ZIP, LOCAL_OUT / "chunks")

    t0 = time.monotonic()
    rc = 1
    started = args.reuse_session
    try:
        run_wsl("usage", check=False)
        if not args.reuse_session:
            run_wsl("new", "-s", args.session, "--gpu", args.gpu)
            started = True
            for cp in chunk_paths:
                run_wsl("upload", "-s", args.session, win_to_wsl(cp), f"/content/{cp.name}")
            run_wsl("upload", "-s", args.session, win_to_wsl(MANIFEST), "/content/tubes_manifest.jsonl")
            existing_silver = LOCAL_OUT / "vlm_silver_raw.jsonl"
            if existing_silver.exists() and existing_silver.stat().st_size > 0:
                run_wsl("upload", "-s", args.session, win_to_wsl(existing_silver), "/content/vlm_silver_raw.jsonl")
        run_wsl("upload", "-s", args.session, win_to_wsl(RUNNER_PY), "/content/colab_pt_n4_vlm_teacher.py")
        rc = run_wsl(
            "exec", "-s", args.session, "--timeout", "18000",
            "-f", win_to_wsl(RUNNER_PY),
            check=False,
        )
        print(f"[SUPERVISOR] exec finished rc={rc} after {(time.monotonic() - t0) / 60:.1f} min", flush=True)
    finally:
        if started:
            print("[SUPERVISOR] entering finally: downloading silver labels before stopping VM...", flush=True)
            safe_download(args.session, "/content/vlm_silver_raw.jsonl", LOCAL_OUT / "vlm_silver_raw.jsonl")
            safe_download(args.session, "/content/TEACHER_SUMMARY.json", LOCAL_OUT / "TEACHER_SUMMARY.json")
            run_wsl("stop", "-s", args.session, check=False)
            run_wsl("usage", check=False)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
