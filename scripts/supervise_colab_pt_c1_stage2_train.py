"""Local Windows/WSL supervisor for Stage-2 Step C: Colab T4 FP16 training (<= 6 CU per run).

Follows AGENTS.md §4 and docs/tasks/STAGE2_COLAB_BRIEF.md strictly:
  1. Validates `--jobs`, prior gate files (when `gate` is not in `--jobs`), and Stage-1 checkpoints BEFORE
     allocating any Colab VM.
  2. Builds <= 1 GB crops tar parts from CROPS_ROOT with sha256 `PARTS_MANIFEST.json` and the Stage-2
     package via `scripts/package_kaggle_pt_c1_stage2.py` (default mode, all tubes, zero Locked-Test).
  3. Allocates `colab new --gpu T4`, logs `colab usage` before, uploads parts + package + 3 Stage-1
     checkpoints + optional prior gate files.
  4. Runs `scripts/colab_pt_c1_stage2_train_runner.py` in foreground with `colab exec --timeout 18000`.
  5. In `finally`: downloads `out/` (JSON, captions, logs; skips `.pt` files > 200 MB unless `--keep-ckpt`),
     runs `colab stop`, logs `colab usage` after, and merges outputs into `output/pt_c1_stage2_colab/out/`.

  CUDA_VISIBLE_DEVICES=-1 python -m scripts.supervise_colab_pt_c1_stage2_train \
      --gpu T4 --jobs gate,D_control:42,D_control:102,D_control:202,D_cliptune:42 --budget-min 165
"""

from __future__ import annotations

import argparse
import ctypes
import json
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from online_lvc_pt.c1_crop_recut import SOURCES, load_tr_va_rows
from online_lvc_pt.c1_stage2_colab import (
    COLAB_OUT_REL,
    CROPS_ROOT,
    MAX_PART_BYTES,
    MAX_PT_DOWNLOAD_BYTES,
    PARTS_MANIFEST_NAME,
    UPLOAD_CHUNK_BYTES,
    assert_tar_safe,
    build_join_script,
    is_valid_webp,
    pack_tar_parts,
    sha256_file,
    split_file_chunks,
    write_json_atomic,
)
from scripts.build_pt_c1_stage2_crops_local import INDEX_PATH
from scripts.colab_pt_c1_stage2_train_runner import (
    DEFAULT_BUDGET_MIN,
    OUT_MANIFEST_NAME,
    parse_jobs_spec,
)
from scripts.kaggle_pt_c1_stage2_crops_runner import INDEX_REL
from scripts.kaggle_pt_c1_stage2_runner import (
    FULL_EPOCHS,
    SEEDS,
    check_crop_gate,
)
from scripts.package_kaggle_pt_c1_stage2 import build_dataset as build_stage2_dataset
from scripts.package_kaggle_pt_c1_stage2_crops import (
    assert_no_locked_test_in_package,
    collect_first_party_imports,
    preflight_tar_imports,
)
from scripts.supervise_colab_pt_meva_n0 import run_wsl, safe_download, win_to_wsl

ROOT = Path(__file__).resolve().parents[1]
SESSION = "pbl6_s2_train_t4"
STAGE1_SEARCH_ROOT = ROOT / "output/pt_c1_arch/kaggle_out"
MERGED_OUT_DEFAULT = ROOT / COLAB_OUT_REL / "out"
TRAIN_CODE_ENTRYPOINTS = (
    "scripts.colab_pt_c1_stage2_train_runner",
    "scripts.train_pt_c1_stage2_clip",
    "scripts.compare_pt_c1_stage2",
)
REMOTE_PKG_TAR = "/content/stage2_pkg.tar"
REMOTE_CROPS_PARTS = "/content/crops_parts"
REMOTE_STAGE1 = "/content/stage1"
REMOTE_GATE_IN = "/content/gate_in"
REMOTE_OUT_DIR = "/content/stage2_out"
RUNNER_DONE_NAME = "RUNNER_DONE"
UPLOAD_ATTEMPTS = 4
UPLOAD_VERIFY_ROUNDS = 3
FETCH_EVERY_SEC = 600.0
UPLOAD_BACKOFF_SEC = 30.0
REATTACH_POLL_SEC = 300.0
STALL_POLLS = 2
REATTACH_GRACE_MIN = 20.0  # past --budget-min, measured from exec start, before giving up


def find_stage1_checkpoints(search_root: Path = STAGE1_SEARCH_ROOT) -> dict[int, Path]:
    """Locate `A_gru_s{42,102,202}_lr0.5_f1.pt` under `search_root`."""
    found: dict[int, Path] = {}
    missing: list[int] = []
    for seed in SEEDS:
        hits = sorted(search_root.rglob(f"A_gru_s{seed}_lr0.5_f1.pt"))
        if not hits:
            missing.append(seed)
        else:
            found[seed] = hits[0]
    if missing:
        raise FileNotFoundError(f"Missing Stage-1 A_gru checkpoints for seeds {missing} under {search_root}")
    return found


def build_crops_upload_parts(
    crops_root: Path,
    out_dir: Path,
    *,
    max_part_bytes: int = MAX_PART_BYTES,
) -> dict[str, Any]:
    """Pack all valid tr/va `.webp` tiles from `crops_root/{ava,meva,charades,local}` into <=1 GB tar parts."""
    entries: list[tuple[Path, str]] = []
    seen_names: set[str] = set()
    counts_by_source: dict[str, int] = {}

    for src in SOURCES:
        sdir = crops_root / src
        if not sdir.is_dir():
            counts_by_source[src] = 0
            continue
        cnt = 0
        for p in sorted(sdir.glob("*.webp")):
            if p.name.startswith("te_"):
                raise RuntimeError(f"Locked-Test webp found under {sdir}: {p.name}")
            if not is_valid_webp(p):
                continue
            if p.name in seen_names:
                raise ValueError(f"Duplicate crop filename across sources: {p.name}")
            seen_names.add(p.name)
            entries.append((p, f"crops/{p.name}"))
            cnt += 1
        counts_by_source[src] = cnt

    if not entries and (crops_root / "crops").is_dir():
        for p in sorted((crops_root / "crops").glob("*.webp")):
            if p.name.startswith("te_"):
                raise RuntimeError(f"Locked-Test webp found under {crops_root / 'crops'}: {p.name}")
            if is_valid_webp(p):
                entries.append((p, f"crops/{p.name}"))
        counts_by_source["flat"] = len(entries)

    if not entries:
        raise FileNotFoundError(f"No valid WebP crop tiles found under {crops_root}")

    manifest = pack_tar_parts(
        entries,
        out_dir,
        prefix="crops_upload",
        max_part_bytes=max_part_bytes,
        manifest_name=PARTS_MANIFEST_NAME,
        extra_meta={"counts_by_source": counts_by_source},
    )
    for part in manifest["parts"]:
        assert_tar_safe(out_dir / str(part["name"]), inspect_contents=False)
    return manifest


def upload_with_retry(
    session: str,
    local_wsl: str,
    remote: str,
    *,
    attempts: int = UPLOAD_ATTEMPTS,
    backoff_sec: float = UPLOAD_BACKOFF_SEC,
    run_fn: Callable[..., int] = run_wsl,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    """`colab upload` one file, retrying network failures (a chunk timed out on 2026-12-18 and killed round 6)."""
    for attempt in range(1, attempts + 1):
        if run_fn("upload", "-s", session, local_wsl, remote, check=False) == 0:
            return
        if attempt < attempts:
            print(f"[SUPERVISOR-TRAIN] upload {remote} failed (attempt {attempt}/{attempts}); retrying", flush=True)
            sleep_fn(backoff_sec * attempt)
    raise RuntimeError(f"colab upload of {remote} failed {attempts} times")


def upload_file(session: str, local: Path, remote: str, chunk_dir: Path, chunk_bytes: int = UPLOAD_CHUNK_BYTES) -> None:
    """Upload `local` to `remote`; files over `chunk_bytes` go up in chunks joined and sha256-checked on the VM."""
    size = local.stat().st_size
    if size <= chunk_bytes:
        upload_with_retry(session, win_to_wsl(local), remote)
        return
    expected = sha256_file(local)
    chunks = split_file_chunks(local, chunk_dir, chunk_bytes)
    remote_chunks = [f"{remote}.{c.name.rsplit('.', 1)[1]}" for c in chunks]
    for c, rc_path in zip(chunks, remote_chunks, strict=True):
        upload_with_retry(session, win_to_wsl(c), rc_path)
    marker_remote = f"{remote}.join_ok"
    script = chunk_dir / f"join_{local.name}.py"
    script.write_text(build_join_script(remote, remote_chunks, expected, marker_remote), encoding="utf-8", newline="\n")
    run_wsl("exec", "-s", session, "--timeout", "900", "-f", win_to_wsl(script), check=False)
    marker_local = chunk_dir / f"{local.name}.join_ok"
    marker_local.unlink(missing_ok=True)
    if not safe_download(session, marker_remote, marker_local) or marker_local.read_text(encoding="utf-8").strip() != expected:
        raise RuntimeError(f"Chunked upload of {local.name} failed the remote sha256 check")
    for c in chunks:
        c.unlink()
    print(f"[SUPERVISOR-TRAIN] Uploaded {local.name} in {len(chunks)} chunks (sha256 verified on VM)", flush=True)


def build_verify_script(expected_sizes: dict[str, int], marker_remote: str) -> str:
    """Python source that writes `marker_remote` = JSON list of remote paths missing or of the wrong size."""
    return (
        "import json, os\n"
        f"expected = {dict(expected_sizes)!r}\n"
        "missing = [p for p, n in expected.items() if not os.path.isfile(p) or os.path.getsize(p) != n]\n"
        f"with open({marker_remote!r}, 'w') as f:\n"
        "    json.dump(missing, f)\n"
        "print(f'[VERIFY] {len(expected) - len(missing)}/{len(expected)} uploads present', flush=True)\n"
    )


def verify_remote_files(session: str, expected_sizes: dict[str, int], work_dir: Path) -> list[str]:
    """Return remote paths that are absent or truncated on the VM; all of them if the check itself fails."""
    script = work_dir / "verify_uploads.py"
    marker_remote = "/content/verify_uploads.json"
    script.write_text(build_verify_script(expected_sizes, marker_remote), encoding="utf-8", newline="\n")
    run_wsl("exec", "-s", session, "--timeout", "300", "-f", win_to_wsl(script), check=False)
    marker_local = work_dir / "verify_uploads.json"
    marker_local.unlink(missing_ok=True)
    if not safe_download(session, marker_remote, marker_local):
        return list(expected_sizes)
    return [str(x) for x in json.loads(marker_local.read_text(encoding="utf-8"))]


def upload_all_verified(
    items: list[tuple[Path, str]],
    *,
    upload_fn: Callable[[Path, str], None],
    verify_fn: Callable[[dict[str, int]], list[str]],
    ensure_dirs_fn: Callable[[], None],
    rounds: int = UPLOAD_VERIFY_ROUNDS,
) -> None:
    """Upload every (local, remote) item, then check sizes on the VM and re-send what is missing.

    On 2026-12-18 a network timeout reset the VM mid-upload and wiped `/content`; a failed item ends the
    round early so the next round recreates the dirs and re-sends only what the VM lacks.
    """
    expected = {remote: local.stat().st_size for local, remote in items}
    pending = list(items)
    for rnd in range(1, rounds + 1):
        ensure_dirs_fn()
        for local, remote in pending:
            try:
                upload_fn(local, remote)
            except (RuntimeError, subprocess.CalledProcessError) as exc:
                print(f"[SUPERVISOR-TRAIN] upload round {rnd}: {remote} failed ({exc}); verifying VM state", flush=True)
                break
        missing = set(verify_fn(expected))
        if not missing:
            print(f"[SUPERVISOR-TRAIN] all {len(items)} uploads verified on VM (round {rnd})", flush=True)
            return
        print(f"[SUPERVISOR-TRAIN] upload round {rnd}: {len(missing)} item(s) missing on VM: {sorted(missing)}", flush=True)
        pending = [(local, remote) for local, remote in items if remote in missing]
    raise RuntimeError(f"uploads still missing on VM after {rounds} rounds")


def build_train_package_tar(
    out_tar: Path,
    *,
    stage_dir: Path,
    root: Path = ROOT,
    cache_src: Path | None = None,
    criteria_path: Path | None = None,
    index_path: Path = INDEX_PATH,
) -> tuple[Path, dict[str, str]]:
    """Build Stage-2 package via `package_kaggle_pt_c1_stage2.py` (default mode, all tubes) + Colab runner closure."""
    pkg_dir = stage_dir / "stage2_pkg_tree"
    build_stage2_dataset(
        ds_dir=pkg_dir,
        cache_src=cache_src,
        criteria_path=criteria_path,
        root=root,
        index_path=index_path,
        exclude_local=False,
    )
    closure = collect_first_party_imports(TRAIN_CODE_ENTRYPOINTS, root)
    for rel in sorted(set(closure.values())):
        dst = pkg_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, dst)

    clean_rows = [
        {"part": r["part"], "i": int(r["i"]), "source": r["source"], "tube_id": r["tube_id"], "video": r["video"]}
        for r in load_tr_va_rows(index_path)
    ]
    idx_dst = pkg_dir / INDEX_REL
    idx_dst.parent.mkdir(parents=True, exist_ok=True)
    idx_dst.write_text("".join(json.dumps(r) + "\n" for r in clean_rows), encoding="utf-8", newline="\n")

    assert_no_locked_test_in_package(pkg_dir)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w") as tf:
        for p in sorted(pkg_dir.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(pkg_dir).as_posix(), recursive=False)
    assert_tar_safe(out_tar, inspect_contents=True)
    return out_tar, closure


def select_downloadable_files(
    out_manifest: dict[str, Any],
    *,
    keep_ckpt: bool = False,
    max_pt_bytes: int = MAX_PT_DOWNLOAD_BYTES,
) -> tuple[list[str], list[str]]:
    """Split remote `out/` manifest entries into `(to_download, skipped)` enforcing the 200 MB `.pt` limit."""
    to_dl: list[str] = []
    skipped: list[str] = []
    for entry in out_manifest.get("files", []):
        name = str(entry["name"])
        size = int(entry.get("size_bytes", 0))
        if name.endswith(".pt") and size > max_pt_bytes and not keep_ckpt:
            skipped.append(name)
        else:
            to_dl.append(name)
    return to_dl, skipped


def fetch_new_outputs(
    download_fn: Callable[[str, Path], bool],
    run_out_dir: Path,
    seen: dict[str, str],
    *,
    keep_ckpt: bool = False,
) -> list[str]:
    """Download output files the VM listed in OUT_MANIFEST.json that are new or changed since the last call.

    Round 9 (2026-12-18) lost a finished seed when Colab reset the VM before the final download, so
    results are now pulled while jobs run. `seen` maps file name -> sha256 already fetched.
    """
    mf_local = run_out_dir / OUT_MANIFEST_NAME
    if not download_fn(f"{REMOTE_OUT_DIR}/{OUT_MANIFEST_NAME}", mf_local):
        return []
    manifest = json.loads(mf_local.read_text(encoding="utf-8"))
    sha = {str(e["name"]): str(e.get("sha256", "")) for e in manifest.get("files", [])}
    to_dl, _ = select_downloadable_files(manifest, keep_ckpt=keep_ckpt)
    got: list[str] = []
    for name in to_dl:
        if name == OUT_MANIFEST_NAME or seen.get(name) == sha.get(name):
            continue
        if download_fn(f"{REMOTE_OUT_DIR}/{name}", run_out_dir / name):
            seen[name] = sha.get(name, "")
            got.append(name)
    return got


class PeriodicFetcher:
    """Run `fetch_fn` every `every_sec` seconds on a daemon thread until `stop()`; errors are logged, not raised."""

    def __init__(self, fetch_fn: Callable[[], list[str]], every_sec: float = FETCH_EVERY_SEC) -> None:
        self._fetch_fn, self._every = fetch_fn, every_sec
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="result-fetcher", daemon=True)

    def _loop(self) -> None:
        while not self._stop.wait(self._every):
            try:
                got = self._fetch_fn()
                if got:
                    print(f"[SUPERVISOR-TRAIN] fetched while running: {got}", flush=True)
            except Exception as exc:  # noqa: BLE001 - a failed poll must not kill the supervisor
                print(f"[SUPERVISOR-TRAIN] periodic fetch failed: {exc!r}", flush=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=self._every + 600.0)


def copy_to_merged(run_out_dir: Path, merged_out_dir: Path, names: list[str]) -> None:
    """Copy freshly fetched job files into the merged out dir right away (the end-of-run merge repeats it)."""
    merged_out_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        if name not in ("train_runner.log", "STATUS.json", OUT_MANIFEST_NAME):
            shutil.copy2(run_out_dir / name, merged_out_dir / name)


def merge_run_outputs(run_out_dir: Path, merged_out_dir: Path, *, run_id: str) -> list[str]:
    """Merge downloaded artifacts of one run into `output/pt_c1_stage2_colab/out/` without losing history."""
    merged_out_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for p in sorted(run_out_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name == "train_runner.log":
            shutil.copy2(p, merged_out_dir / f"train_runner_{run_id}.log")
            shutil.copy2(p, merged_out_dir / p.name)
            copied.append(f"train_runner_{run_id}.log")
        elif p.name == "STATUS.json":
            shutil.copy2(p, merged_out_dir / f"STATUS_{run_id}.json")
            shutil.copy2(p, merged_out_dir / p.name)
            copied.append(f"STATUS_{run_id}.json")
        else:
            shutil.copy2(p, merged_out_dir / p.name)
            copied.append(p.name)

    hist_path = merged_out_dir / "MERGED_RUNS.json"
    history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.is_file() else {"runs": []}
    st_path = run_out_dir / "STATUS.json"
    st = json.loads(st_path.read_text(encoding="utf-8")) if st_path.is_file() else {}
    history["runs"].append({"run_id": run_id, "files": copied, "status": st})
    write_json_atomic(hist_path, history)
    return copied


def write_train_bootstrap(
    path: Path,
    *,
    jobs_spec: str,
    budget_min: float,
    epochs: int,
    has_gate_dir: bool,
) -> Path:
    """Write foreground Colab launcher script executed via `colab exec --timeout 18000 -f`."""
    gate_arg = f'    "--gate-dir", "{REMOTE_GATE_IN}",\n' if has_gate_dir else ""
    script = (
        "import os, subprocess, sys, tarfile\n"
        "from pathlib import Path\n"
        "\n"
        "pkg_dir = Path('/content/stage2_pkg')\n"
        "pkg_dir.mkdir(parents=True, exist_ok=True)\n"
        f"with tarfile.open('{REMOTE_PKG_TAR}', 'r') as tf:\n"
        "    tf.extractall(pkg_dir)\n"
        f"out_dir = Path('{REMOTE_OUT_DIR}')\n"
        "out_dir.mkdir(parents=True, exist_ok=True)\n"
        "env = {\n"
        "    **os.environ,\n"
        "    'PYTHONUNBUFFERED': '1',\n"
        "    'HF_HUB_DISABLE_PROGRESS_BARS': '1',\n"
        "    'PYTHONPATH': str(pkg_dir),\n"
        "}\n"
        "cmd = [\n"
        "    sys.executable, '-m', 'scripts.colab_pt_c1_stage2_train_runner',\n"
        f"    '--jobs', '{jobs_spec}',\n"
        f"    '--budget-min', '{budget_min:g}',\n"
        f"    '--epochs', '{epochs}',\n"
        "    '--work', str(pkg_dir),\n"
        "    '--crops-root', '/content/crops_bundle',\n"
        f"    '--crops-parts-dir', '{REMOTE_CROPS_PARTS}',\n"
        f"    '--stage1', '{REMOTE_STAGE1}',\n"
        f"    '--out', '{REMOTE_OUT_DIR}',\n"
        "    '--install-transformers',\n"
        f"{gate_arg}"
        "]\n"
        "log_path = out_dir / 'train_runner.log'\n"
        "with log_path.open('w', encoding='utf-8') as lf:\n"
        "    proc = subprocess.Popen(cmd, cwd=str(pkg_dir), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "    assert proc.stdout is not None\n"
        "    for line in proc.stdout:\n"
        "        print(line, end='', flush=True)\n"
        "        lf.write(line)\n"
        "        lf.flush()\n"
        "    rc = proc.wait()\n"
        f"(out_dir / '{RUNNER_DONE_NAME}').write_text(str(rc), encoding='utf-8')\n"
        "if rc != 0:\n"
        "    raise SystemExit(rc)\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(script, encoding="utf-8", newline="\n")
    return path


def _resolve_gate_files_local(run_gate: bool, gate_dir: Path | None, merged_out: Path) -> Path | None:
    if run_gate:
        return None
    cand = gate_dir or merged_out
    chk, cos = cand / "CROP_CHECK.json", cand / "COSINE.npz"
    missing = [p.name for p in (chk, cos) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"--jobs has no 'gate'; expected prior gate files under {cand} (missing {missing}). Pass --gate-dir."
        )
    check_crop_gate(cand)
    return cand


def wait_for_runner_done(
    download_fn: Callable[[str, Path], bool],
    marker_local: Path,
    log_local: Path,
    *,
    deadline: float,
    poll_sec: float = REATTACH_POLL_SEC,
    now_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    """After `colab exec` loses its connection the VM kernel keeps running the runner.

    Poll for the bootstrap's done marker (refreshing the runner log) until it appears, the log stops
    growing for `STALL_POLLS` polls (runner heartbeats about once a minute, so a still log means a
    dead runner), or `deadline` (a `now_fn` value) passes. Returns True when the runner finished.
    """
    last_size, stalled = -1, 0
    while True:
        if download_fn(f"{REMOTE_OUT_DIR}/{RUNNER_DONE_NAME}", marker_local):
            print(f"[SUPERVISOR-TRAIN] reattach: runner finished rc={marker_local.read_text(encoding='utf-8').strip()}", flush=True)
            return True
        size = log_local.stat().st_size if download_fn(f"{REMOTE_OUT_DIR}/train_runner.log", log_local) else -1
        stalled = stalled + 1 if size <= last_size else 0
        last_size = max(size, last_size)
        if stalled >= STALL_POLLS:
            print(f"[SUPERVISOR-TRAIN] reattach: runner log still for {stalled} polls; stopping VM", flush=True)
            return False
        if now_fn() >= deadline:
            print("[SUPERVISOR-TRAIN] reattach: deadline passed, runner still going; stopping VM", flush=True)
            return False
        sleep_fn(poll_sec)


ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def set_keep_awake(enabled: bool) -> bool:
    """Block Windows idle sleep while the Colab VM runs (a sleep on 2026-12-18 killed round 4).

    Explicit sleep (power button, lid, Start > Sleep) is not blocked. Returns False off Windows.
    """
    if sys.platform != "win32":
        return False
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if enabled else 0)
    ok = bool(ctypes.windll.kernel32.SetThreadExecutionState(flags))
    print(f"[SUPERVISOR-TRAIN] keep-awake {'on' if enabled else 'off'}: {'ok' if ok else 'FAILED'}", flush=True)
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", default="T4", choices=("T4",), help="Frozen GPU type for Stage 2 (T4 FP16)")
    ap.add_argument("--jobs", required=True, help="Comma-separated jobs, e.g. gate,D_control:42,D_control:102,D_control:202,D_cliptune:42")
    ap.add_argument("--budget-min", type=float, default=DEFAULT_BUDGET_MIN)
    ap.add_argument("--epochs", type=int, default=FULL_EPOCHS)
    ap.add_argument("--session", default=SESSION)
    ap.add_argument("--crops-root", type=Path, default=CROPS_ROOT)
    ap.add_argument("--stage1-root", type=Path, default=STAGE1_SEARCH_ROOT)
    ap.add_argument("--gate-dir", type=Path, default=None, help="Prior run dir holding CROP_CHECK.json and COSINE.npz")
    ap.add_argument("--merged-out", type=Path, default=MERGED_OUT_DEFAULT)
    ap.add_argument("--work-dir", type=Path, default=ROOT / COLAB_OUT_REL / "train_stage")
    ap.add_argument("--keep-ckpt", action="store_true", help="Also download .pt files larger than 200 MB")
    ap.add_argument("--reuse-crops-parts", action="store_true", help="Reuse already-built crops tar parts in --work-dir/crops_parts")
    args = ap.parse_args(argv)

    run_gate, jobs = parse_jobs_spec(args.jobs, epochs=args.epochs)
    gate_src = _resolve_gate_files_local(run_gate, args.gate_dir, args.merged_out)
    s1_ckpts = find_stage1_checkpoints(args.stage1_root)

    run_id = time.strftime("%Y%m%d_%H%M%S")
    stage_dir = args.work_dir
    crops_parts_dir = stage_dir / "crops_parts"
    run_out_dir = ROOT / COLAB_OUT_REL / "runs" / run_id / "out"
    stage_dir.mkdir(parents=True, exist_ok=True)
    run_out_dir.mkdir(parents=True, exist_ok=True)

    if args.reuse_crops_parts and (crops_parts_dir / PARTS_MANIFEST_NAME).is_file():
        crops_mf = json.loads((crops_parts_dir / PARTS_MANIFEST_NAME).read_text(encoding="utf-8"))
        print(f"[SUPERVISOR-TRAIN] Reusing {len(crops_mf['parts'])} staged crops tar parts", flush=True)
    else:
        crops_mf = build_crops_upload_parts(args.crops_root, crops_parts_dir)
    pkg_tar, pkg_closure = build_train_package_tar(stage_dir / "stage2_pkg.tar", stage_dir=stage_dir)
    preflight_tar_imports(pkg_tar, list(pkg_closure), stage_dir / "preflight_train")

    init_py = stage_dir / "init_content.py"
    init_py.write_text(
        "import os\n"
        f"for d in ('/content', '{REMOTE_CROPS_PARTS}', '{REMOTE_STAGE1}', '{REMOTE_GATE_IN}', '{REMOTE_OUT_DIR}'):\n"
        "    os.makedirs(d, exist_ok=True)\n"
        "print('[INIT] /content dirs ready', flush=True)\n",
        encoding="utf-8",
        newline="\n",
    )
    bootstrap_py = write_train_bootstrap(
        stage_dir / "bootstrap_train.py",
        jobs_spec=args.jobs,
        budget_min=args.budget_min,
        epochs=args.epochs,
        has_gate_dir=(gate_src is not None),
    )

    upload_mb = (
        crops_mf["total_bytes"]
        + pkg_tar.stat().st_size
        + sum(p.stat().st_size for p in s1_ckpts.values())
    ) / 1e6
    print(
        f"[SUPERVISOR-TRAIN] Staged {len(crops_mf['parts'])} crops parts ({crops_mf['total_bytes'] / 1e6:.1f} MB) + "
        f"pkg ({pkg_tar.stat().st_size / 1e6:.1f} MB) + 3 Stage-1 ckpts -> total ~{upload_mb:.1f} MB",
        flush=True,
    )

    t0 = time.monotonic()
    rc = 1
    started = False
    fetcher: PeriodicFetcher | None = None
    set_keep_awake(True)
    try:
        run_wsl("usage", check=False)
        run_wsl("new", "-s", args.session, "--gpu", args.gpu)
        started = True
        items: list[tuple[Path, str]] = [(crops_parts_dir / PARTS_MANIFEST_NAME, f"{REMOTE_CROPS_PARTS}/{PARTS_MANIFEST_NAME}")]
        items += [(crops_parts_dir / str(part["name"]), f"{REMOTE_CROPS_PARTS}/{part['name']}") for part in crops_mf["parts"]]
        items.append((pkg_tar, REMOTE_PKG_TAR))
        items += [(ckpt, f"{REMOTE_STAGE1}/A_gru_s{seed}_lr0.5_f1.pt") for seed, ckpt in sorted(s1_ckpts.items())]
        if gate_src is not None:
            items += [(gate_src / fn, f"{REMOTE_GATE_IN}/{fn}") for fn in ("CROP_CHECK.json", "COSINE.npz")]
        upload_all_verified(
            items,
            upload_fn=lambda local, remote: upload_file(args.session, local, remote, stage_dir / "upload_chunks"),
            verify_fn=lambda expected: verify_remote_files(args.session, expected, stage_dir),
            ensure_dirs_fn=lambda: run_wsl("exec", "-s", args.session, "--timeout", "60", "-f", win_to_wsl(init_py), check=False),
        )
        seen: dict[str, str] = {}

        def _fetch() -> list[str]:
            got = fetch_new_outputs(
                lambda remote, local: safe_download(args.session, remote, local), run_out_dir, seen, keep_ckpt=args.keep_ckpt,
            )
            copy_to_merged(run_out_dir, args.merged_out, got)
            return got

        fetcher = PeriodicFetcher(_fetch)
        fetcher.start()
        t_exec = time.monotonic()
        rc = run_wsl(
            "exec", "-s", args.session, "--timeout", "18000",
            "-f", win_to_wsl(bootstrap_py),
            check=False,
        )
        print(f"[SUPERVISOR-TRAIN] exec finished rc={rc} after {(time.monotonic() - t0) / 60.0:.1f} min", flush=True)
        if rc != 0:
            print("[SUPERVISOR-TRAIN] exec ended abnormally; reattaching to wait for the runner on the VM", flush=True)
            finished = wait_for_runner_done(
                lambda remote, local: safe_download(args.session, remote, local),
                run_out_dir / RUNNER_DONE_NAME,
                run_out_dir / "train_runner.log",
                deadline=t_exec + (args.budget_min + REATTACH_GRACE_MIN) * 60.0,
            )
            if finished:
                rc = int((run_out_dir / RUNNER_DONE_NAME).read_text(encoding="utf-8").strip() or 1)
    finally:
        if fetcher is not None:
            fetcher.stop()
        if started:
            print("[SUPERVISOR-TRAIN] finally: downloading out/ artifacts before stopping VM...", flush=True)
            mf_ok = safe_download(args.session, f"{REMOTE_OUT_DIR}/{OUT_MANIFEST_NAME}", run_out_dir / OUT_MANIFEST_NAME)
            safe_download(args.session, f"{REMOTE_OUT_DIR}/train_runner.log", run_out_dir / "train_runner.log")
            if mf_ok:
                out_mf = json.loads((run_out_dir / OUT_MANIFEST_NAME).read_text(encoding="utf-8"))
                to_dl, skipped = select_downloadable_files(out_mf, keep_ckpt=args.keep_ckpt)
                if skipped:
                    print(f"[SUPERVISOR-TRAIN] Skipping >200 MB checkpoints (use --keep-ckpt to download): {skipped}", flush=True)
                for fn in to_dl:
                    if fn == "train_runner.log":
                        continue
                    safe_download(args.session, f"{REMOTE_OUT_DIR}/{fn}", run_out_dir / fn)
            else:
                fallback = ["STATUS.json", "CROP_CHECK.json", "COSINE.npz"]
                for spec in jobs:
                    fallback.extend([f"{spec.name}.json", f"captions_{spec.name}.json", f"log_{spec.name}.txt"])
                for fn in fallback:
                    safe_download(args.session, f"{REMOTE_OUT_DIR}/{fn}", run_out_dir / fn)
            run_wsl("stop", "-s", args.session, check=False)
            run_wsl("usage", check=False)
        set_keep_awake(False)

    merged = merge_run_outputs(run_out_dir, args.merged_out, run_id=run_id)
    print(f"[SUPERVISOR-TRAIN] Merged {len(merged)} files -> {args.merged_out}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
