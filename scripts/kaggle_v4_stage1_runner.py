"""Kaggle kernel: stage-1 (pure-scratch) training under split v4, resumable across GPU sessions.

Session 1 builds the v4 manifest (`scripts.prepare_manifest_v4`), trains until the session budget, and saves
`/kaggle/working/v4_state/` (manifest + pixel caches + resume.pt). Kaggle cannot feed a kernel its own output,
so sessions alternate between two kernels (A, B); each attaches the other's output as `kernel_sources`
(`next_session_metadata`). A later session finds the newest state under /kaggle/input and continues with
`--resume`. Exit code 75 from the trainer (paused) is a normal end of session here.

This file must run before the project code is importable, so it only uses the standard library.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

INPUT = Path("/kaggle/input")
WORKING = Path("/kaggle/working")
WORK = Path("/kaggle/tmp") if Path("/kaggle/tmp").is_dir() else Path("/tmp/pbl6_v4")
RUNNER_MODE = "train"  # "manifest" in the CPU kernel built by scripts.package_kaggle_v4_stage1 --manifest-kernel
STATE_DIR = "v4_state"
MANIFEST_DIR = "v4_manifest"
ARM = "online_lvc_v2_purescratch"
EXIT_PAUSED = 75
MIN_TRAIN_BUDGET_MIN = 30
SESSION_BUDGET_MIN = 600  # Kaggle GPU session is 12 h; leave room for setup, saving and upload
KERNEL_SLUGS = ("pbl6-v4-stage1-a", "pbl6-v4-stage1-b")
WANDB_KEY = "WANDB_API_KEY"
WANDB_RUN_NAME = "v4-stage1"  # every session continues the same wandb run (id saved in the training state)
STAGE1_ARGS = [
    "--hard-negative-weight", "3.5", "--epochs", "24", "--batch-size", "32", "--vocab-size", "3072", "--dim", "384",
    "--dec-layers", "4", "--reversed-margin", "0.22", "--reversed-weight", "0.65", "--reversed-batch-cap", "8",
    "--max-fixed-ratio", "0.14", "--max-epic-ratio", "0.08", "--max-breakfast-ratio", "0.08",
    "--crop-sim-prob", "0.28", "--repeat-frame-prob", "0.14", "--selection", "dev_v4",
]


def find_dir_with(root: Path, *names: str) -> Path | None:
    """First directory under `root` (followlinks) that contains every file in `names`."""
    if not root.exists():
        return None
    for dp, _dns, fns in os.walk(root, followlinks=True):
        if all(n in fns for n in names):
            return Path(dp)
    return None


def latest_state(root: Path) -> tuple[Path, dict[str, Any]] | None:
    """The saved v4 state with the highest global step among attached previous-session outputs."""
    if not root.exists():
        return None
    best = None
    for dp, _dns, fns in os.walk(root, followlinks=True):
        if Path(dp).name == STATE_DIR and "STATE.json" in fns:
            st = json.loads((Path(dp) / "STATE.json").read_text(encoding="utf-8"))
            if best is None or st.get("global_step", -1) > best[1].get("global_step", -1):
                best = (Path(dp), st)
    return best


def build_train_cmd(paths: dict[str, Any], resume: bool, budget_min: int, n_gpus: int = 1) -> list[str]:
    """Trainer command; with >1 GPU it runs under torchrun (one process per GPU, gradients all-reduced)."""
    launch = ([sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n_gpus}"]
              if n_gpus > 1 else [sys.executable, "-u"])
    cmd = [*launch, "-m", "scripts.train_v2_purescratch", "--data-dir", str(paths["work"]),
           "--output-dir", str(paths["out"]), "--cafe-overlay", str(paths["cafe"]), "--hard-pairs",
           str(paths["pairs"]), "--max-train-minutes", str(budget_min), *STAGE1_ARGS]
    for manifest in paths["fixed"]:
        cmd += ["--fixed-camera-manifest", str(manifest)]
    return cmd + (["--resume"] if resume else [])


def gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False).stdout
    except FileNotFoundError:
        return 0
    return sum(1 for line in out.splitlines() if line.startswith("GPU "))


def manifest_kernel_metadata(owner: str, base_sources: list[str]) -> dict[str, Any]:
    """CPU-only kernel that builds the v4 manifest + caches once (no GPU quota spent on video decoding)."""
    return {"id": f"{owner}/pbl6-v4-manifest", "title": "PBL6 v4 manifest", "code_file": "kaggle_v4_stage1_runner.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
            "enable_internet": True, "dataset_sources": list(base_sources), "kernel_sources": [],
            "competition_sources": []}


def next_session_metadata(session: int, owner: str, base_sources: list[str]) -> dict[str, Any]:
    """kernel-metadata.json for session N: alternate A/B, attach the previous session's kernel output."""
    slug = KERNEL_SLUGS[(session - 1) % 2]
    manifest = f"{owner}/pbl6-v4-manifest"  # always attached: saved states hold only files made in-session
    prev = [f"{owner}/{KERNEL_SLUGS[session % 2]}", manifest] if session > 1 else [manifest]
    return {"id": f"{owner}/{slug}", "title": f"PBL6 v4 stage1 {slug[-1].upper()}",
            "code_file": "kaggle_v4_stage1_runner.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": list(base_sources), "kernel_sources": prev, "competition_sources": []}


def _code_root() -> Path:
    marker = find_dir_with(INPUT, "train_v2_purescratch.py", "prepare_manifest_v4.py")
    if marker is None:
        raise FileNotFoundError("v4 code (scripts/train_v2_purescratch.py) not found under /kaggle/input")
    dest = WORK / "code"
    if not dest.exists():
        shutil.copytree(marker.parent, dest, ignore=shutil.ignore_patterns("*.pt", "__pycache__"))
    return dest


def _ensure_pyav() -> None:
    try:
        import av  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "av"], check=True)


def _kaggle_secret(label: str) -> str:
    from kaggle_secrets import UserSecretsClient  # only exists inside Kaggle kernels

    return UserSecretsClient().get_secret(label)


def _pip_install_wandb() -> bool:
    """Use the image's wandb when present; install only if missing (avoids upgrading shared dependencies)."""
    if importlib.util.find_spec("wandb") is not None:
        return True
    return subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wandb"], check=False).returncode == 0


def wandb_env(get_secret: Callable[[str], str] = _kaggle_secret,
              install: Callable[[], bool] = _pip_install_wandb) -> dict[str, str]:
    """Environment for optional wandb logging in the trainer: the API key comes from the Kaggle secret
    `WANDB_API_KEY` attached to this notebook (Add-ons > Secrets). It is passed to the child process only,
    never printed or written. Without the secret, training runs exactly as before."""
    key = os.environ.get(WANDB_KEY, "")
    if not key:
        try:
            key = get_secret(WANDB_KEY) or ""
        except Exception as exc:  # noqa: BLE001 - no secret attached / not on Kaggle
            print(f"[V4-RUNNER] wandb off: secret {WANDB_KEY} not attached ({type(exc).__name__})", flush=True)
            return {}
    if not key:
        print(f"[V4-RUNNER] wandb off: secret {WANDB_KEY} is empty", flush=True)
        return {}
    if not install():
        print("[V4-RUNNER] wandb off: pip install wandb failed", flush=True)
        return {}
    run_dir = WORK / "wandb_runs"  # outside the saved state dir: not copied into the kernel output
    run_dir.mkdir(parents=True, exist_ok=True)
    print("[V4-RUNNER] wandb on (key from Kaggle secret)", flush=True)
    return {WANDB_KEY: key, "WANDB_DIR": str(run_dir), "WANDB_CONSOLE": "off", "PBL6_RUN_NAME": WANDB_RUN_NAME}


def _link_tree(src: Path, dst: Path) -> None:
    """Mirror `src` into `dst` with symlinked files (inputs are read-only; no copy of GBs of pixels)."""
    for dp, _dns, fns in os.walk(src):
        rel = Path(dp).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for f in fns:
            target = dst / rel / f
            if not target.exists():
                os.symlink(Path(dp) / f, target)


def _base_data(data_root: Path) -> None:
    """Link read-only sources the manifest builder symlinks (not copies): Run-020 base data and Charades multi."""
    base = find_dir_with(INPUT, "manifest.json", "vocabulary.json")
    if base is None:
        raise FileNotFoundError("Run-020 base data (manifest.json + vocabulary.json + pixels/) not found")
    _link_tree(base, data_root)
    charades = find_dir_with(INPUT, "charades_multi_manifest.json")
    if charades is not None:
        for sub in ("pixels", "timelines"):
            if (charades / sub).is_dir():
                _link_tree(charades / sub, data_root / sub)


def missing_caches(data_root: Path) -> list[str]:
    """Cache files referenced by chapter_manifest.json that are absent (fail fast before the trainer starts)."""
    manifest = json.loads((data_root / "chapter_manifest.json").read_text(encoding="utf-8"))
    rows = manifest["records"] + manifest.get("timelines", [])
    return [r["cache"] for r in rows if not (data_root / r["cache"]).exists()]


def _prepare_manifest(code: Path, data_root: Path) -> None:
    def walk_dir(pred: Any) -> Path | None:
        return next((Path(dp) for dp, dns, fns in os.walk(INPUT, followlinks=True) if pred(dns, fns)), None)

    roots = {
        "--anet-root": walk_dir(lambda d, f: "train.json" in f and "val_1.json" in f),
        "--uca-dir": find_dir_with(INPUT, "UCFCrime_Train.json"),
        "--ucf-video-root": walk_dir(lambda d, f: "Abuse" in d and "Normal_Videos_for_Event_Recognition" in d),
        "--hmdb-root": walk_dir(lambda d, f: "hmdb51_org" in d or {"drink", "eat", "sit", "walk"}.issubset(d)),
        "--charades-multi-dir": find_dir_with(INPUT, "charades_multi_manifest.json"),
        "--msrvtt-info-json": next(iter(INPUT.rglob("train_val_videodatainfo.json")), None),
        "--msrvtt-video-root": walk_dir(lambda d, f: "TrainValVideo" in d or {"video0.mp4", "video1.mp4"} <= set(f)),
    }
    if roots["--msrvtt-video-root"] is not None and (roots["--msrvtt-video-root"] / "TrainValVideo").is_dir():
        roots["--msrvtt-video-root"] = roots["--msrvtt-video-root"] / "TrainValVideo"
    if roots["--anet-root"] is None:
        raise FileNotFoundError("ActivityNet Captions (train.json) not attached")
    cmd = [sys.executable, "-u", "-m", "scripts.prepare_manifest_v4", "--data-root", str(data_root),
           "--split", str(code / "output/split_v4/split_v4.json")]
    for flag, path in roots.items():
        if path is not None:
            cmd += [flag, str(path)]
    print(f"[V4-RUNNER] preparing manifest: {cmd}", flush=True)
    subprocess.run(cmd, cwd=str(code), env={**os.environ, "PYTHONPATH": str(code)}, check=True)


def _copy_real_files(src: Path, dst: Path) -> None:
    """Copy files produced in this session (manifest, v4 caches); skip symlinks into read-only inputs."""
    for dp, _dns, fns in os.walk(src):
        for f in fns:
            p = Path(dp) / f
            if not p.is_symlink():
                target = dst / p.relative_to(src)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)


def _save_state(data_root: Path, out_dir: Path, status: str) -> None:
    """Persist manifest + caches + training state as kernel output for the next session."""
    dst = WORKING / STATE_DIR
    if dst.exists():
        shutil.rmtree(dst)
    _copy_real_files(data_root, dst / "data")  # base-data symlinks are re-linked from /kaggle/input next session
    shutil.copytree(out_dir, dst / "out")
    hist_p = out_dir / ARM / "epoch_history.json"
    hist = json.loads(hist_p.read_text(encoding="utf-8")) if hist_p.exists() else []
    state = {"status": status, "epochs_done": len(hist), "global_step": hist[-1]["global_step"] if hist else 0,
             "best_score": max((h["score"] for h in hist), default=None)}
    (dst / "STATE.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
    print(f"[V4-RUNNER] saved state: {state}", flush=True)


def manifest_main(code: Path, data_root: Path) -> int:
    """CPU kernel: decode every source into the v4 manifest once; GPU sessions attach this output."""
    _base_data(data_root)
    _prepare_manifest(code, data_root)
    dst = WORKING / MANIFEST_DIR
    _copy_real_files(data_root, dst / "data")
    manifest = json.loads((data_root / "chapter_manifest.json").read_text(encoding="utf-8"))
    ready = {"format": manifest.get("format"), "records": len(manifest["records"]),
             "timelines": len(manifest["timelines"]), "split_v4": manifest.get("split_v4")}
    (dst / "MANIFEST_READY.json").write_text(json.dumps(ready, indent=1), encoding="utf-8")
    print(f"[V4-RUNNER] manifest ready: {ready}", flush=True)
    return 0


def _stage_inputs(code: Path, data_root: Path, out_dir: Path) -> None:
    """Base data + prebuilt CPU manifest (or build it here) + the newest saved training state, if any."""
    _base_data(data_root)
    ready = find_dir_with(INPUT, "MANIFEST_READY.json")
    if ready is not None:
        print(f"[V4-RUNNER] using prebuilt manifest {ready}", flush=True)
        _link_tree(ready / "data", data_root)
    prev = latest_state(INPUT)
    if prev is not None:
        print(f"[V4-RUNNER] continuing from {prev[0]} ({prev[1]})", flush=True)
        _link_tree(prev[0] / "data", data_root)
        shutil.copytree(prev[0] / "out", out_dir, dirs_exist_ok=True)
    elif ready is None:
        print("[V4-RUNNER] no prebuilt manifest attached: building it on this GPU session", flush=True)
        _prepare_manifest(code, data_root)


def main() -> int:
    t0 = time.monotonic()
    WORK.mkdir(parents=True, exist_ok=True)
    code = _code_root()
    _ensure_pyav()
    data_root, out_dir = WORK / "data", WORK / "out"
    if RUNNER_MODE == "manifest":
        return manifest_main(code, data_root)
    _stage_inputs(code, data_root, out_dir)
    missing = missing_caches(data_root)
    if missing:
        raise FileNotFoundError(f"{len(missing)} manifest caches missing, e.g. {missing[:5]}")
    fixed = find_dir_with(INPUT, "pairs_reviewed.json")
    cafe = find_dir_with(INPUT, "cafe_train_manifest.json")
    if fixed is None or cafe is None:
        raise FileNotFoundError("fixed-camera v4 bundle (pairs_reviewed.json) or Cafe overlay not attached")
    paths = {"work": WORK, "out": out_dir, "cafe": cafe, "pairs": fixed / "pairs_reviewed.json",
             "fixed": [fixed / sub / "manifest.json" for sub in ("mpii", "epfl", "meva", "ikea")
                       if (fixed / sub / "manifest.json").exists()]}
    resume = (out_dir / ARM / "resume.pt").exists()
    budget = max(MIN_TRAIN_BUDGET_MIN, int(SESSION_BUDGET_MIN - (time.monotonic() - t0) / 60))  # minus setup time
    n_gpus = gpu_count()
    print(f"[V4-RUNNER] {n_gpus} GPU(s); train budget {budget} min; resume={resume}", flush=True)
    child_env = {**os.environ, "PYTHONPATH": str(code), "PYTHONUNBUFFERED": "1", **wandb_env()}
    rc = subprocess.run(build_train_cmd(paths, resume, budget, n_gpus=n_gpus), cwd=str(code),
                        env=child_env, check=False).returncode
    if rc not in (0, EXIT_PAUSED):
        raise SystemExit(rc)
    # under torchrun a pause exits 0 (non-zero ranks count as failures), so PAUSED.json is the signal
    paused = rc == EXIT_PAUSED or (out_dir / ARM / "PAUSED.json").exists()
    _save_state(data_root, out_dir, "paused" if paused else "finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
