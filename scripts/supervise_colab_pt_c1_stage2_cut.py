"""Local Windows/WSL supervisor for Stage-2 Step B: AVA + MEVA crop recutting on a Colab CPU runtime.

Follows AGENTS.md §4 and docs/tasks/STAGE2_COLAB_BRIEF.md strictly:
  - Allocates a Colab CPU runtime (`colab new -s <session>`, NO `--gpu`).
  - Uploads a small code tar (verified isolated import closure, zero secrets/te_*) + sources JSON.
  - Supports `--resume`, uploading the already-cut tube list from CROPS_ROOT so finished tubes skip.
  - Runs foreground `colab exec --timeout 18000`.
  - In `finally`: downloads all tar parts + `PARTS_MANIFEST.json` + logs + status, stops the VM,
    and logs `colab usage` before and after.
  - Verifies sha256 of every downloaded part and unpacks into CROPS_ROOT (`ava/`, `meva/`).

  CUDA_VISIBLE_DEVICES=-1 python -m scripts.supervise_colab_pt_c1_stage2_cut --out D:/datasets/c1_stage2_crops
"""

from __future__ import annotations

import argparse
import json
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from online_lvc_pt.c1_crop_recut import load_tr_va_rows
from online_lvc_pt.c1_stage2_colab import (
    COLAB_OUT_REL,
    CROPS_ROOT,
    PARTS_MANIFEST_NAME,
    assert_tar_safe,
    is_valid_webp,
    verify_and_unpack_tar_parts,
    write_json_atomic,
)
from scripts.build_pt_c1_stage2_crops_local import INDEX_PATH, V5_CACHE
from scripts.package_kaggle_pt_c1_stage2_crops import (
    AVA_PLANS_DIR,
    MEVA_CANDS,
    _build_ava_sources,
    _build_meva_sources,
    collect_first_party_imports,
    preflight_tar_imports,
)
from scripts.supervise_colab_pt_meva_n0 import run_wsl, safe_download, win_to_wsl

ROOT = Path(__file__).resolve().parents[1]
SESSION = "pbl6_s2_cut_cpu"
CUT_CODE_ENTRYPOINTS = ("scripts.colab_pt_c1_stage2_cut_runner",)
REMOTE_CODE_TAR = "/content/stage2_cut_code.tar.gz"
REMOTE_SOURCES_JSON = "/content/stage2_cut_sources.json"
REMOTE_SKIP_JSON = "/content/already_cut.json"
REMOTE_OUT_DIR = "/content/cut_out"


def build_cut_code_tar(out_tar: Path, *, root: Path = ROOT) -> tuple[Path, dict[str, str]]:
    """Pack the verified first-party import closure of the Colab cut runner into `out_tar`."""
    closure = collect_first_party_imports(CUT_CODE_ENTRYPOINTS, root)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in sorted(set(closure.values())):
            tf.add(root / rel, arcname=rel, recursive=False)
    assert_tar_safe(out_tar, inspect_contents=True)
    return out_tar, closure


def build_cut_sources_json(
    out_json: Path,
    *,
    index_path: Path = INDEX_PATH,
    cache_path: Path = V5_CACHE,
    ava_plans_dir: Path = AVA_PLANS_DIR,
    meva_cands_path: Path = MEVA_CANDS,
) -> dict[str, Any]:
    """Build AVA + MEVA sources JSON (tr/va only, zero Locked-Test) with MEVA 8x8 trajectories embedded."""
    rows = load_tr_va_rows(index_path)
    ava = _build_ava_sources(rows, ava_plans_dir)
    meva = _build_meva_sources(rows, meva_cands_path)
    with np.load(cache_path, allow_pickle=False) as z:
        trajs = {"tr": z["tr_tr"].astype(np.float32), "va": z["va_tr"].astype(np.float32)}
    for video in meva:
        for tb in video["tubes"]:
            part, idx = str(tb["part"]), int(tb["i"])
            if part not in ("tr", "va"):
                raise RuntimeError(f"Locked-Test tube forbidden in cut sources: {tb}")
            tb["traj"] = trajs[part][idx].tolist()
    for movie in ava:
        for tb in movie["tubes"]:
            if str(tb["part"]) not in ("tr", "va"):
                raise RuntimeError(f"Locked-Test tube forbidden in cut sources: {tb}")
    payload = {"ava": ava, "meva": meva}
    write_json_atomic(out_json, payload, indent=None)
    return payload


def build_already_cut_list(crops_root: Path, out_json: Path) -> dict[str, list[str]]:
    """Scan `crops_root/{ava,meva}` for already-valid WebP tiles and save a `--resume` skip list."""
    done: dict[str, list[str]] = {}
    for src in ("ava", "meva"):
        sdir = crops_root / src
        if sdir.is_dir():
            done[src] = sorted(
                p.name for p in sdir.glob("*.webp") if not p.name.startswith("te_") and is_valid_webp(p)
            )
        else:
            done[src] = []
    write_json_atomic(out_json, done, indent=2)
    return done


def write_cut_bootstrap(
    path: Path,
    *,
    budget_min: float,
    has_skip_list: bool,
    sources_filter: str,
) -> Path:
    """Write foreground Colab launcher script executed via `colab exec --timeout 18000 -f`."""
    skip_arg = f'    "--skip-list", "{REMOTE_SKIP_JSON}",\n' if has_skip_list else ""
    script = (
        "import os, subprocess, sys, tarfile\n"
        "from pathlib import Path\n"
        "\n"
        "code_dir = Path('/content/code')\n"
        "code_dir.mkdir(parents=True, exist_ok=True)\n"
        f"with tarfile.open('{REMOTE_CODE_TAR}', 'r:gz') as tf:\n"
        "    tf.extractall(code_dir)\n"
        f"out_dir = Path('{REMOTE_OUT_DIR}')\n"
        "out_dir.mkdir(parents=True, exist_ok=True)\n"
        "env = {\n"
        "    **os.environ,\n"
        "    'PYTHONUNBUFFERED': '1',\n"
        "    'PYTHONPATH': str(code_dir),\n"
        "    'CUDA_VISIBLE_DEVICES': '-1',\n"
        "}\n"
        "cmd = [\n"
        "    sys.executable, '-m', 'scripts.colab_pt_c1_stage2_cut_runner',\n"
        f"    '--sources', '{REMOTE_SOURCES_JSON}',\n"
        "    '--crops-root', '/content/crops',\n"
        f"    '--out-dir', '{REMOTE_OUT_DIR}',\n"
        f"    '--budget-min', '{budget_min:g}',\n"
        f"    '--sources-filter', '{sources_filter}',\n"
        f"{skip_arg}"
        "]\n"
        "log_path = out_dir / 'cut_runner.log'\n"
        "with log_path.open('w', encoding='utf-8') as lf:\n"
        "    proc = subprocess.Popen(cmd, cwd=str(code_dir), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "    assert proc.stdout is not None\n"
        "    for line in proc.stdout:\n"
        "        print(line, end='', flush=True)\n"
        "        lf.write(line)\n"
        "        lf.flush()\n"
        "    rc = proc.wait()\n"
        "if rc != 0:\n"
        "    raise SystemExit(rc)\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8", newline="\n")
    return path


def _update_local_cut_status(crops_root: Path, sources: dict[str, Any]) -> None:
    """Refresh per-source `CUT_STATUS.json` under `crops_root` with cumulative valid WebP counts."""
    for src in ("ava", "meva"):
        sdir = crops_root / src
        if not sdir.is_dir():
            continue
        expected = sum(len(it.get("tubes", [])) for it in sources.get(src, []))
        valid = sum(1 for p in sdir.glob("*.webp") if is_valid_webp(p))
        st_path = sdir / "CUT_STATUS.json"
        prev = json.loads(st_path.read_text(encoding="utf-8")) if st_path.is_file() else {}
        prev.update({
            "source": src,
            "expected_tubes": expected,
            "valid_on_disk": valid,
            "complete": valid >= expected > 0,
        })
        write_json_atomic(st_path, prev)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=CROPS_ROOT, help="CROPS_ROOT destination (ava/, meva/)")
    ap.add_argument("--session", default=SESSION)
    ap.add_argument("--budget-min", type=float, default=270.0)
    ap.add_argument("--resume", action="store_true", help="Upload already-cut tube list from CROPS_ROOT to skip them")
    ap.add_argument("--sources-filter", default="ava,meva", help="Comma-separated subset of ava,meva")
    ap.add_argument("--work-dir", type=Path, default=ROOT / COLAB_OUT_REL / "cut_stage")
    ap.add_argument("--high-mem", action="store_true", help="Request a high-RAM CPU shape (more vCPUs; Colab Pro)")
    args = ap.parse_args(argv)

    stage_dir = args.work_dir
    run_id = time.strftime("%Y%m%d_%H%M%S")
    dl_dir = stage_dir / f"download_{run_id}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    dl_dir.mkdir(parents=True, exist_ok=True)

    code_tar, code_closure = build_cut_code_tar(stage_dir / "stage2_cut_code.tar.gz")
    preflight_tar_imports(code_tar, list(code_closure), stage_dir / "preflight_cut")
    sources_json = stage_dir / "stage2_cut_sources.json"
    sources_payload = build_cut_sources_json(sources_json)
    skip_json: Path | None = None
    if args.resume:
        skip_json = stage_dir / "already_cut.json"
        done = build_already_cut_list(args.out, skip_json)
        print(f"[SUPERVISOR-CUT] --resume skipping ava={len(done['ava'])} meva={len(done['meva'])}", flush=True)

    init_py = stage_dir / "init_content.py"
    init_py.write_text("import os; os.makedirs('/content', exist_ok=True); print('[INIT] /content ready', flush=True)\n", encoding="utf-8", newline="\n")
    bootstrap_py = write_cut_bootstrap(
        stage_dir / "bootstrap_cut.py",
        budget_min=args.budget_min,
        has_skip_list=(skip_json is not None),
        sources_filter=args.sources_filter,
    )
    print(
        f"[SUPERVISOR-CUT] Staged code={code_tar.stat().st_size / 1e3:.1f} KB, "
        f"sources={sources_json.stat().st_size / 1e6:.2f} MB",
        flush=True,
    )

    t0 = time.monotonic()
    rc = 1
    started = False
    manifest_ok = False
    try:
        run_wsl("usage", check=False)
        new_args = ["new", "-s", args.session, *(["--high-mem"] if args.high_mem else [])]
        run_wsl(*new_args)  # CPU runtime: NO --gpu
        started = True
        run_wsl("exec", "-s", args.session, "--timeout", "60", "-f", win_to_wsl(init_py), check=False)
        run_wsl("upload", "-s", args.session, win_to_wsl(code_tar), REMOTE_CODE_TAR)
        run_wsl("upload", "-s", args.session, win_to_wsl(sources_json), REMOTE_SOURCES_JSON)
        if skip_json is not None:
            run_wsl("upload", "-s", args.session, win_to_wsl(skip_json), REMOTE_SKIP_JSON)
        rc = run_wsl(
            "exec", "-s", args.session, "--timeout", "18000",
            "-f", win_to_wsl(bootstrap_py),
            check=False,
        )
        print(f"[SUPERVISOR-CUT] exec finished rc={rc} after {(time.monotonic() - t0) / 60.0:.1f} min", flush=True)
    finally:
        if started:
            print("[SUPERVISOR-CUT] finally: downloading parts, status, and logs before stopping VM...", flush=True)
            manifest_ok = safe_download(args.session, f"{REMOTE_OUT_DIR}/{PARTS_MANIFEST_NAME}", dl_dir / PARTS_MANIFEST_NAME)
            safe_download(args.session, f"{REMOTE_OUT_DIR}/CUT_STATUS.json", dl_dir / "CUT_STATUS.json")
            safe_download(args.session, f"{REMOTE_OUT_DIR}/cut_runner.log", dl_dir / "cut_runner.log")
            if manifest_ok:
                mf = json.loads((dl_dir / PARTS_MANIFEST_NAME).read_text(encoding="utf-8"))
                for part in mf.get("parts", []):
                    pname = str(part["name"])
                    safe_download(args.session, f"{REMOTE_OUT_DIR}/{pname}", dl_dir / pname)
            run_wsl("stop", "-s", args.session, check=False)
            run_wsl("usage", check=False)

    if manifest_ok:
        res = verify_and_unpack_tar_parts(dl_dir, args.out, manifest_name=PARTS_MANIFEST_NAME)
        _update_local_cut_status(args.out, sources_payload)
        print(
            f"[SUPERVISOR-CUT] Verified & unpacked {res['parts_verified']} parts "
            f"({res['files_extracted']} files) -> {args.out}",
            flush=True,
        )
    else:
        print("[SUPERVISOR-CUT] WARNING: PARTS_MANIFEST.json was not downloaded; nothing unpacked.", flush=True)
        if rc == 0:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
