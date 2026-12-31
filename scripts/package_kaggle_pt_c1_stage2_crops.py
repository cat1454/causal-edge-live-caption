"""Build the private Kaggle dataset and 2x T4 kernel for Stage 2 person-crop recutting (0 CU). Nothing is pushed.

  CUDA_VISIBLE_DEVICES=-1 python -m scripts.package_kaggle_pt_c1_stage2_crops

Push afterwards (only with explicit user approval):
  kaggle datasets create -p output/kaggle_pt_c1_stage2_crops_ds --dir-mode zip
  kaggle kernels push -p output/kaggle_pt_c1_stage2_crops_kernel --accelerator NvidiaTeslaT4
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict, deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from online_lvc_pt.c1_crop_recut import (
    EXCLUDED_LOCAL_REL,
    assert_no_media_in_package,
    crop_filename,
    filter_out_local_rows,
    load_tr_va_rows,
    select_ava_tube_steps,
    write_filtered_cache_no_locked_test,
)
from online_lvc_pt.scene_sources import ROOT, read_jsonl
from scripts.build_pt_c1_stage2_crops_local import (
    CHARADES_MANIFEST,
    INDEX_PATH,
    LOCAL_OUT,
)
from scripts.kaggle_pt_c1_stage2_crops_runner import (
    CACHE_REL,
    INDEX_REL,
    LOCAL_CROPS_REL,
    MANIFEST,
    SOURCES_REL,
)
from scripts.package_kaggle_pt_c1_v8 import (
    MODELS,
    OWNER,
    fresh_dir,
    without_locked_test,
)

DS_SLUG, DS_SLUG_NOLOCAL = "pbl6-c1-stage2-crops-v2", "pbl6-c1-stage2-crops-nolocal"
DS_TITLE, DS_TITLE_NOLOCAL = "PBL6 C1 stage2 crops v2", "PBL6 C1 stage2 crops nolocal"
KERNEL_SLUG, CHARADES_DS_SLUG = "pbl6-pt-c1-stage2-crops", "chrysostomoskoumides/charades-sta"
DS_DIR, KERNEL_DIR = ROOT / "output/kaggle_pt_c1_stage2_crops_ds", ROOT / "output/kaggle_pt_c1_stage2_crops_kernel"
DS_DIR_NOLOCAL = ROOT / "output/kaggle_pt_c1_stage2_crops_nolocal_ds"
KERNEL_DIR_NOLOCAL = ROOT / "output/kaggle_pt_c1_stage2_crops_nolocal_kernel"
RUNNER, CRITERIA_REL = "scripts/kaggle_pt_c1_stage2_crops_runner.py", "output/pt_c1_arch/CRITERIA_STAGE2.json"
AVA_PLANS_DIR, MEVA_CANDS = ROOT / "output/pt_ava_v22", ROOT / "output/pt_n4_v4/meva_v4_candidates.json.gz"
FIRST_PARTY_PACKAGES = ("online_lvc_pt", "online_lvc_v2", "scratch_caption", "scripts")
CROPS_ENTRYPOINTS = ("scripts.kaggle_pt_c1_stage2_crops_runner",)


def _resolve_first_party_module(mod: str, root: Path) -> Path | None:
    parts = mod.split(".")
    if not parts or parts[0] not in FIRST_PARTY_PACKAGES:
        return None
    base = root.joinpath(*parts)
    if base.with_suffix(".py").is_file():
        return base.with_suffix(".py")
    if (base / "__init__.py").is_file():
        return base / "__init__.py"
    return None


def _extract_first_party_imports(path: Path, mod: str, root: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    parts = mod.split(".")
    pkg_parts = parts if path.name == "__init__.py" else parts[:-1]
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FIRST_PARTY_PACKAGES:
                    found.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                base = pkg_parts[: len(pkg_parts) - up] if up else pkg_parts
                target = ".".join([*base, node.module]) if node.module else ".".join(base)
            else:
                target = node.module or ""
            if not target or target.split(".")[0] not in FIRST_PARTY_PACKAGES:
                continue
            matched = False
            if _resolve_first_party_module(target, root) is not None:
                found.append(target)
                matched = True
            for alias in node.names:
                if alias.name != "*":
                    sub = f"{target}.{alias.name}"
                    if _resolve_first_party_module(sub, root) is not None:
                        found.append(sub)
                        matched = True
            if not matched and not root.joinpath(*target.split(".")).is_dir():
                raise FileNotFoundError(f"Unresolved first-party import {target!r} in {path}")
    return found


def collect_first_party_imports(entrypoints: Sequence[str], root: Path = ROOT) -> dict[str, str]:
    """Transitively collect all first-party modules imported by `entrypoints` (module level and inside functions)."""
    visited: dict[str, str] = {}
    queue: deque[str] = deque(entrypoints)
    while queue:
        mod = queue.popleft()
        if mod in visited:
            continue
        path = _resolve_first_party_module(mod, root)
        if path is None:
            raise FileNotFoundError(f"Missing first-party module {mod!r} under {root}")
        rel = path.relative_to(root).as_posix()
        if rel.startswith("third_party/") or "/soda/" in f"/{rel}":
            raise RuntimeError(f"Forbidden path in import closure: {rel}")
        visited[mod] = rel
        parts = mod.split(".")
        for i in range(1, len(parts)):
            parent = ".".join(parts[:i])
            if parent not in visited and _resolve_first_party_module(parent, root) is not None:
                queue.append(parent)
        queue.extend(_extract_first_party_imports(path, mod, root))
    return {m: visited[m] for m in sorted(visited)}


_ISOLATED_IMPORT_PROBE = """
import importlib, json, os, sys
from pathlib import Path

pkg = Path(os.environ["PYTHONPATH"]).resolve()
repo = Path(os.environ["FORBIDDEN_REPO_ROOT"]).resolve()
for entry in sys.path:
    if entry and Path(entry).resolve() == repo:
        raise AssertionError(f"Repo root leaked onto sys.path: {sys.path}")
sys.path.insert(0, str(pkg))
for name in json.loads(os.environ["IMPORT_MODULES_JSON"]):
    mod = importlib.import_module(name)
    mf = getattr(mod, "__file__", None)
    if mf is None or not Path(mf).resolve().is_relative_to(pkg):
        raise AssertionError(f"{name} imported from outside package: {mf}")
"""


def verify_isolated_package_imports(
    pkg_root: Path, modules: Sequence[str], *, repo_root: Path = ROOT, timeout: float = 240.0
) -> subprocess.CompletedProcess[str]:
    """Import every module in `modules` inside a `python -I` subprocess rooted only at `pkg_root`."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}
    env.update({
        "PYTHONPATH": str(pkg_root.resolve()),
        "CUDA_VISIBLE_DEVICES": "-1",
        "MKL_ENABLE_INSTRUCTIONS": "SSE4_2",
        "FORBIDDEN_REPO_ROOT": str(repo_root.resolve()),
        "IMPORT_MODULES_JSON": json.dumps(list(modules)),
    })
    return subprocess.run(
        [sys.executable, "-I", "-c", _ISOLATED_IMPORT_PROBE],
        cwd=pkg_root.resolve(),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )



def preflight_tar_imports(tar_path: Path, modules: Sequence[str], scratch_dir: Path) -> None:
    """Unpack `tar_path` into `scratch_dir` and import every module in isolation; raise if any fails.

    Supervisors call this before creating a Colab session, so a package with a missing module never
    costs compute units.
    """
    import tarfile

    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)
    scratch_dir.mkdir(parents=True)
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(scratch_dir, filter="data")
    res = verify_isolated_package_imports(scratch_dir, list(modules))
    if res.returncode != 0:
        raise RuntimeError(f"Pre-flight import check failed for {tar_path.name}:\n{res.stdout}\n{res.stderr}")
    print(f"[PREFLIGHT] {tar_path.name}: {len(modules)} modules import in isolation", flush=True)


def _build_ava_sources(rows: list[dict[str, Any]], ava_plans_dir: Path) -> list[dict[str, Any]]:
    plan_tubes: dict[str, tuple[str, str, str, list[int], list[list[float]]]] = {}
    for gp in sorted(ava_plans_dir.glob("ava_v22_shard*.json.gz")):
        with gzip.open(gp, "rt", encoding="utf-8") as fh:
            plan = json.load(fh)
        for movie in plan["movies"]:
            for tb in movie.get("tubes", []):
                plan_tubes[str(tb["tube_id"])] = (
                    str(movie["video_id"]),
                    str(movie["s3_file"]),
                    str(tb["person_id"]),
                    [int(t) for t in tb["ts_list"]],
                    [[float(v) for v in b] for b in tb["boxes_norm"]],
                )
    by_movie: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r["source"] != "ava":
            continue
        vid, s3_file, pid, ts_list, boxes_norm = plan_tubes[str(r["tube_id"])]
        ts_8, boxes_8 = select_ava_tube_steps(ts_list, boxes_norm)
        entry = by_movie.setdefault(vid, {"video_id": vid, "s3_file": s3_file, "tubes": []})
        entry["tubes"].append({
            "part": r["part"], "i": int(r["i"]), "tube_id": r["tube_id"],
            "person_id": pid, "ts_8": ts_8, "boxes_norm_8": boxes_8,
        })
    return [by_movie[k] for k in sorted(by_movie)]


def _build_meva_sources(rows: list[dict[str, Any]], meva_cands_path: Path) -> list[dict[str, Any]]:
    with gzip.open(meva_cands_path, "rt", encoding="utf-8") as fh:
        videos = json.load(fh)["videos"]
    cand_map = {
        str(e["tube_id"]): (str(v["video_id"]), str(v["s3_key"]), [int(f) for f in e["frame_indices"]], e["gt_frame_boxes"])
        for v in videos
        for e in v["events"]
    }
    by_vid: dict[str, dict[str, Any]] = {}
    for r in rows:
        if r["source"] != "meva":
            continue
        vid, s3_key, frames, gt_boxes = cand_map[str(r["tube_id"])]
        entry = by_vid.setdefault(vid, {"video_id": vid, "s3_key": s3_key, "tubes": []})
        entry["tubes"].append({
            "part": r["part"], "i": int(r["i"]), "tube_id": r["tube_id"],
            "frames": frames, "gt_frame_boxes": gt_boxes,
        })
    return [by_vid[k] for k in sorted(by_vid)]


def _build_charades_sources(rows: list[dict[str, Any]], charades_manifest: Path) -> list[dict[str, Any]]:
    ch_map = {str(r["tube_id"]): r for r in read_jsonl(charades_manifest) if r.get("split") != "locked_test"}
    by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["source"] != "charades":
            continue
        mr = ch_map[str(r["tube_id"])]
        by_vid[str(mr["video_id"])].append({
            "part": r["part"], "i": int(r["i"]), "tube_id": r["tube_id"],
            "start_sec": float(mr["start_sec"]), "end_sec": float(mr["end_sec"]),
        })
    return [{"video_id": vid, "tubes": by_vid[vid]} for vid in sorted(by_vid)]


def assert_no_locked_test_in_package(ds_dir: Path) -> None:
    """Inspect every file in `ds_dir` and fail if any Locked-Test data or forbidden `third_party/` code is present."""
    if (ds_dir / "third_party").exists():
        raise RuntimeError(f"Forbidden third_party directory found in package: {ds_dir / 'third_party'}")
    for p in sorted(ds_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix == ".webp" and p.name.startswith("te_"):
            raise RuntimeError(f"Locked-Test webp found in package: {p}")
        if p.suffix == ".npz":
            with np.load(p, allow_pickle=False) as z:
                for k in z.files:
                    if k.startswith("te_") and len(z[k]) > 0:
                        raise RuntimeError(f"Non-empty Locked-Test array {k} ({len(z[k])}) in {p}")
        elif p.suffix == ".jsonl":
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                if str(obj.get("part", "")).startswith("te") or obj.get("split") == "locked_test":
                    raise RuntimeError(f"Locked-Test row found in {p}: {obj}")
        elif p.suffix == ".json" and p.name == "n4_v5_packed_meta.json":
            meta = json.loads(p.read_text(encoding="utf-8"))
            for k, v in meta.items():
                if k.startswith("te_") and v:
                    raise RuntimeError(f"Non-empty Locked-Test meta key {k} in {p}")
        elif p.suffix == ".json" and p.name == Path(SOURCES_REL).name:
            payload = json.loads(p.read_text(encoding="utf-8"))
            for group_list in payload.values():
                for item in group_list:
                    for tb in item.get("tubes", []):
                        if str(tb.get("part", "")).startswith("te") or tb.get("split") == "locked_test":
                            raise RuntimeError(f"Locked-Test tube found in {p}: {tb}")


def _copy_code(ds: Path, root: Path) -> dict[str, str]:
    closure = collect_first_party_imports(CROPS_ENTRYPOINTS, root)
    for rel in [*sorted(set(closure.values())), CRITERIA_REL]:
        (ds / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / rel, ds / rel)
    return closure


def _copy_local_crops(ds: Path, rows: list[dict[str, Any]], local_crops_dir: Path) -> int:
    dst_dir = ds / LOCAL_CROPS_REL
    dst_dir.mkdir(parents=True, exist_ok=True)
    local_rows = [r for r in rows if r["source"] == "local"]
    missing = []
    for r in local_rows:
        fn = crop_filename(r["part"], int(r["i"]))
        src = local_crops_dir / fn
        if not (src.is_file() and src.stat().st_size > 0):
            missing.append(fn)
            continue
        shutil.copy2(src, dst_dir / fn)
    if missing:
        raise FileNotFoundError(f"{len(missing)} local crops missing under {local_crops_dir}: {missing[:5]}")
    return len(local_rows)


def _prepare_rows_and_cache(
    ds: Path, index_path: Path, src_models: Path, *, exclude_local: bool
) -> tuple[list[dict[str, Any]], dict[str, int] | None]:
    rows = load_tr_va_rows(index_path)
    (ds / INDEX_REL).parent.mkdir(parents=True, exist_ok=True)
    excl_counts: dict[str, int] | None = None
    if exclude_local:
        clean_rows, keep_indices, excl_info = filter_out_local_rows(rows)
        (ds / EXCLUDED_LOCAL_REL).write_text(json.dumps(excl_info, indent=1) + "\n", encoding="utf-8", newline="\n")
        write_filtered_cache_no_locked_test(src_models, ds / MODELS, keep_indices)
        excl_counts = excl_info["counts"]
    else:
        clean_rows = [
            {"part": r["part"], "i": int(r["i"]), "source": r["source"], "tube_id": r["tube_id"], "video": r["video"]}
            for r in rows
        ]
        without_locked_test(src_models, ds / MODELS)
    (ds / INDEX_REL).write_text("".join(json.dumps(r) + "\n" for r in clean_rows), encoding="utf-8", newline="\n")
    if not (ds / CACHE_REL).is_file():
        raise FileNotFoundError(f"Expected packed cache at {ds / CACHE_REL}")
    return clean_rows, excl_counts


def build_dataset(
    ds_dir: Path = DS_DIR, root: Path = ROOT, index_path: Path = INDEX_PATH, models_src: Path | None = None,
    ava_plans_dir: Path = AVA_PLANS_DIR, meva_cands_path: Path = MEVA_CANDS, charades_manifest: Path = CHARADES_MANIFEST,
    local_crops_dir: Path = LOCAL_OUT, *, exclude_local: bool = False,
) -> dict[str, Any]:
    """Assemble the Stage-2 crops Kaggle dataset with sha256 manifest and zero Locked-Test data."""
    ds = fresh_dir(ds_dir)
    _copy_code(ds, root)
    clean_rows, excl_counts = _prepare_rows_and_cache(ds, index_path, models_src or (root / MODELS), exclude_local=exclude_local)
    sources = {
        "ava": _build_ava_sources(clean_rows, ava_plans_dir),
        "meva": _build_meva_sources(clean_rows, meva_cands_path),
        "charades": _build_charades_sources(clean_rows, charades_manifest),
    }
    (ds / SOURCES_REL).write_text(json.dumps(sources) + "\n", encoding="utf-8", newline="\n")
    n_local = 0 if exclude_local else _copy_local_crops(ds, clean_rows, local_crops_dir)
    assert_no_locked_test_in_package(ds)
    if exclude_local:
        assert_no_media_in_package(ds)
    if gz_files := [p.relative_to(ds).as_posix() for p in sorted(ds.rglob("*.gz")) if p.is_file()]:
        raise RuntimeError(f"Package must not contain .gz files: {gz_files}")
    files = {p.relative_to(ds).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ds.rglob("*")) if p.is_file()}
    manifest: dict[str, Any] = {"exclude_local": True, "sha256": files} if exclude_local else {"sha256": files}
    (ds / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    ds_slug, ds_title = (DS_SLUG_NOLOCAL, DS_TITLE_NOLOCAL) if exclude_local else (DS_SLUG, DS_TITLE)
    meta = {"title": ds_title, "id": f"{OWNER}/{ds_slug}", "licenses": [{"name": "other"}]}
    (ds / "dataset-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    total_bytes = sum(p.stat().st_size for p in ds.rglob("*") if p.is_file())
    out: dict[str, Any] = {
        "ds_dir": str(ds), "files": len(files), "rows_tr_va": len(clean_rows), "local_crops": n_local,
        "ava_movies": len(sources["ava"]), "meva_videos": len(sources["meva"]),
        "charades_videos": len(sources["charades"]), "size_mb": round(total_bytes / 1e6, 2),
    }
    if excl_counts is not None:
        out["exclude_local"], out["excluded_local"] = True, excl_counts
    return out


def build_kernel(kernel_dir: Path = KERNEL_DIR, root: Path = ROOT, *, exclude_local: bool = False) -> Path:
    """Assemble the Stage-2 crops Kaggle kernel (private, GPU T4, internet on, nothing pushed)."""
    k = fresh_dir(kernel_dir)
    shutil.copy2(root / RUNNER, k / Path(RUNNER).name)
    ds_slug = DS_SLUG_NOLOCAL if exclude_local else DS_SLUG
    meta = {
        "id": f"{OWNER}/{KERNEL_SLUG}", "title": "PBL6 PT C1 stage2 crops", "code_file": Path(RUNNER).name,
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{OWNER}/{ds_slug}", CHARADES_DS_SLUG], "kernel_sources": [], "competition_sources": [],
    }
    (k / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    return k


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exclude-local", action="store_true", help="Exclude local tubes and local_crops/ from the package")
    ap.add_argument("--ds-dir", type=Path, default=None)
    ap.add_argument("--kernel-dir", type=Path, default=None)
    args = ap.parse_args()
    ds_dir = args.ds_dir or (DS_DIR_NOLOCAL if args.exclude_local else DS_DIR)
    kernel_dir = args.kernel_dir or (KERNEL_DIR_NOLOCAL if args.exclude_local else KERNEL_DIR)
    ds_info = build_dataset(ds_dir=ds_dir, exclude_local=args.exclude_local)
    k_dir = build_kernel(kernel_dir=kernel_dir, exclude_local=args.exclude_local)
    print(json.dumps({"dataset": ds_info, "kernel": str(k_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
