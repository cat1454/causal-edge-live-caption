"""Local supervisor for Official CVPR 2024 UCA Benchmark (`C1-UCA-GPT2` vs `SwinBERT` & `PDVC`) on Colab.

Follows AGENTS.md §4 strictly:
  - Packs code + `uca_annotations.zip` + chunked `C1` ActivityNet checkpoint (<=16 MB/part for Colab API).
  - Uploads Kaggle credentials cleanly (never prints secret contents) and runs foreground `colab exec`.
  - In `finally`: downloads `UCA_OFFICIAL_BENCHMARK_REPORT.json`, `.md`, and `c1_uca_gpt2_best.pt`,
    stops the VM (`colab stop`), and prints remaining CU balance.
"""

from __future__ import annotations

import argparse
import time
import zipfile
from pathlib import Path

from scripts.supervise_colab_pt_meva_n0 import run_wsl, safe_download, win_to_wsl

ROOT = Path(__file__).resolve().parents[1]
SESSION = "pbl6_uca_official_pt"
LOCAL_OUT = ROOT / "output/pt_uca/official_test"
BUNDLE_DIR = LOCAL_OUT / "bundle"
RUNNER_PY = ROOT / "scripts/colab_pt_uca_official_benchmark.py"
KAGGLE_CREDS = Path.home() / ".kaggle/credentials.json"


def build_bundle() -> tuple[Path, list[Path]]:
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    for old in BUNDLE_DIR.glob("*"):
        old.unlink()
    code_zip = BUNDLE_DIR / "pt_uca_code.zip"
    with zipfile.ZipFile(code_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for pkg in ("online_lvc_pt", "online_lvc_v2", "online_lvc", "scratch_caption"):
            base = ROOT / pkg
            if not base.exists():
                continue
            for p in sorted(base.rglob("*")):
                if p.is_file() and p.suffix in (".py", ".json") and "__pycache__" not in p.parts and p.stat().st_size < 5_000_000:
                    zf.write(p, p.relative_to(ROOT).as_posix())
        for rel in (
            "scripts/__init__.py",
            "scripts/fetch_meva_kf1_subset.py",
            "scripts/eval_pt_n0_meva_probe.py",
            "scripts/train_pt_c2_captioner.py",
            "scripts/filter_pt_n4_silver.py",
            "scripts/train_pt_c1_person.py",
            "scripts/train_pt_c1_person_gpt2.py",
            "output/kaggle_pbl6_dataset/uca_annotations.zip",
            "output/pt_c1/main_s22/pure_bpe_vocab.json",
            "output/pt_e8/train_vocab.json",
        ):
            fp = ROOT / rel
            if fp.is_file():
                zf.write(fp, rel)

    c1_parts: list[Path] = []
    c1_ckpt = ROOT / "output/pt_c1/main_s22/best.pt"
    if c1_ckpt.is_file():
        raw = c1_ckpt.read_bytes()
        chunk = 14 * 1024 * 1024
        for idx in range(0, len(raw), chunk):
            pp = BUNDLE_DIR / f"c1_anet.part{idx // chunk:02d}"
            pp.write_bytes(raw[idx : idx + chunk])
            c1_parts.append(pp)
    print(f"[SUPERVISOR] packed {code_zip.name} ({code_zip.stat().st_size / 1e6:.2f} MB) + {len(c1_parts)} C1 chunks", flush=True)
    return code_zip, c1_parts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", default="L4", choices=("L4", "T4"))
    ap.add_argument("--session", default=SESSION)
    ap.add_argument("--reuse-session", action="store_true", help="Reuse active VM with Kaggle dataset already downloaded.")
    args = ap.parse_args(argv)
    if not KAGGLE_CREDS.is_file():
        raise FileNotFoundError(f"Missing Kaggle credentials file: {KAGGLE_CREDS}")

    code_zip, c1_parts = (None, []) if args.reuse_session else build_bundle()
    t0 = time.monotonic()
    rc = 1
    started = args.reuse_session
    try:
        run_wsl("usage", check=False)
        if not args.reuse_session:
            run_wsl("new", "-s", args.session, "--gpu", args.gpu)
            started = True
            run_wsl("upload", "-s", args.session, win_to_wsl(KAGGLE_CREDS), "/content/kaggle_creds.json")
            assert code_zip is not None
            run_wsl("upload", "-s", args.session, win_to_wsl(code_zip), f"/content/{code_zip.name}")
            for cp in c1_parts:
                run_wsl("upload", "-s", args.session, win_to_wsl(cp), f"/content/{cp.name}")
        run_wsl("upload", "-s", args.session, win_to_wsl(RUNNER_PY), "/content/colab_pt_uca_official_benchmark.py")
        rc = run_wsl("exec", "-s", args.session, "--timeout", "18000", "-f", win_to_wsl(RUNNER_PY), check=False)
        print(f"[SUPERVISOR] exec finished rc={rc} after {(time.monotonic() - t0) / 60:.1f} min", flush=True)
    finally:
        if started:
            print("[SUPERVISOR] entering finally: downloading Official UCA results before stopping VM...", flush=True)
            for fn in ("UCA_OFFICIAL_BENCHMARK_REPORT.json", "UCA_OFFICIAL_BENCHMARK_REPORT.md", "c1_uca_gpt2_best.pt"):
                safe_download(args.session, f"/content/uca_out/{fn}", LOCAL_OUT / fn)
            run_wsl("stop", "-s", args.session, check=False)
            run_wsl("usage", check=False)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
