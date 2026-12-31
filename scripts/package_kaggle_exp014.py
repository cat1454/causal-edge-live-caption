"""Build the Kaggle dataset bundle + kernel folder for v2-exp-014 (run locally).

  output/kaggle_v2_exp014_bundle/   -> `kaggle datasets create -p ...` (private)
  output/kaggle_v2_exp014_kernel/   -> `kaggle kernels push -p ...`

The init checkpoint, person-crop and extra bundles are reassembled byte-for-byte from the
exp-013 upload chunks, so exp-014 differs from exp-013 only in the changes listed in
`scripts/kaggle_v2_exp014_runner.py`. Only `split == "validation"` rows of the fixed-camera
manifests are shipped; CSG-389 test clips never leave this machine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP013 = ROOT / "output" / "v2_purescratch_exp013"
FIXED = ROOT / "output" / "cafe_fixed_camera"
BUNDLE = ROOT / "output" / "kaggle_v2_exp014_bundle"
KERNEL = ROOT / "output" / "kaggle_v2_exp014_kernel"
OWNER = "pipilegend"
DATASET_SLUG = "pbl6-v2-exp014-bundle"
KERNEL_SLUG = "pbl6-v2-exp014-anticollapse"
INPUT_DATASETS = (
    f"{OWNER}/{DATASET_SLUG}",
    f"{OWNER}/pbl6-lvc-cctv-bundle-202611",
    f"{OWNER}/pbl6-run020-fixed-camera-input",
    f"{OWNER}/pbl6-charades-sta-multi-202611",
    "alirakhmaev/ucf-crime-full",
)
CODE_PACKAGES = ("online_lvc_v2", "online_lvc", "scratch_caption", "scratch_charades", "qwen_retrain", "qwen_v2",
                 "qwen_parallel", "stream_caption",
                 "ai_bench", "pbl6_ai_package/ai_core")
CODE_SCRIPTS = ("scripts/train_pbl6_chapter_scratch.py", "scripts/train_v2_purescratch.py",
                "scripts/train_v2_stage2_replay.py", "scripts/stage2_strict_selection.py",
                "scripts/strict_csg_metrics.py", "scripts/evaluate_uca_official.py", "scripts/harness_doctor.py",
                "scripts/harness_gate.py")
MAX_CODE_FILE = 5_000_000
VAL_ROW_KEYS = ("id", "split", "caption", "action", "video_id", "source", "camera", "cache")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _join_parts(prefix: str, dest: Path) -> Path:
    parts = sorted(EXP013.glob(f"{prefix}.part*"))
    if not parts:
        raise FileNotFoundError(f"no {prefix}.part* in {EXP013}")
    with dest.open("wb") as out:
        for part in parts:
            out.write(part.read_bytes())
    with zipfile.ZipFile(dest) as zf:
        bad = zf.testzip()
    if bad is not None:
        raise ValueError(f"{dest.name}: corrupt member {bad}")
    return dest


def _code_zip(dest: Path) -> Path:
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for pkg in CODE_PACKAGES:
            for p in sorted((ROOT / pkg).rglob("*")):
                if (p.is_file() and p.suffix in (".py", ".json") and "__pycache__" not in p.parts
                        and p.stat().st_size < MAX_CODE_FILE):
                    zf.write(p, p.relative_to(ROOT).as_posix())
        for rel in CODE_SCRIPTS:
            if not (ROOT / rel).is_file():
                raise FileNotFoundError(rel)
            zf.write(ROOT / rel, rel)
    return dest


def _fixed_val_zip(dest: Path) -> tuple[Path, dict[str, int]]:
    """Validation pixels + a whitelisted manifest. Train rows contribute caption/action only (label space);
    test rows contribute nothing, and dataset-level metadata (audit, video lists, counts) is dropped."""
    counts: dict[str, int] = {}
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_STORED) as zf:
        for ds in ("meva", "mpii", "ikea"):
            all_rows = json.loads((FIXED / ds / "manifest.json").read_text(encoding="utf-8"))["rows"]
            val_rows = [{k: r[k] for k in VAL_ROW_KEYS if k in r} for r in all_rows if r.get("split") == "validation"]
            label_rows = [{"split": "train", "caption": r["caption"], "action": r["action"]}
                          for r in all_rows if r.get("split") == "train"]
            shipped = val_rows + label_rows
            test_ids = {str(r["id"]) for r in all_rows if r.get("split") == "test"}
            if test_ids & {str(r.get("id")) for r in shipped} or any(r["split"] == "test" for r in shipped):
                raise AssertionError(f"{ds}: test rows must never be shipped")
            for r in val_rows:
                zf.write(FIXED / ds / r["cache"], f"{ds}/{r['cache']}")
            zf.writestr(f"{ds}/manifest.json", json.dumps({"rows": shipped}, ensure_ascii=False))
            counts[ds] = len(val_rows)
    return dest, counts


def build_bundle() -> dict[str, object]:
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE)
    BUNDLE.mkdir(parents=True)
    files = {
        "v2_code.zip": _code_zip(BUNDLE / "v2_code.zip"),
        "v2_init.zip": _join_parts("v2_init", BUNDLE / "v2_init.zip"),
        "v2_pcrops.zip": _join_parts("v2_pcrops", BUNDLE / "v2_pcrops.zip"),
        "v2_extra.zip": _join_parts("v2_extra", BUNDLE / "v2_extra.zip"),
    }
    files["fixed_val.zip"], val_counts = _fixed_val_zip(BUNDLE / "fixed_val.zip")
    with zipfile.ZipFile(files["v2_init.zip"]) as zf:
        names = set(zf.namelist())
    if not {"init_model.pt", "pure_bpe_vocab.json", "bow_lookup.json"} <= names:
        raise ValueError(f"v2_init.zip incomplete: {sorted(names)}")
    (BUNDLE / "dataset-metadata.json").write_text(json.dumps({
        "title": "PBL6 V2 exp-014 bundle",
        "id": f"{OWNER}/{DATASET_SLUG}",
        "licenses": [{"name": "other"}],
    }, indent=2), encoding="utf-8")
    info = {name: {"bytes": p.stat().st_size, "sha256": _sha256(p)} for name, p in files.items()}
    info["fixed_val_rows"] = val_counts
    (BUNDLE.parent / "kaggle_v2_exp014_bundle.manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def build_kernel() -> Path:
    if KERNEL.exists():
        shutil.rmtree(KERNEL)
    KERNEL.mkdir(parents=True)
    shutil.copy2(ROOT / "scripts" / "kaggle_v2_exp014_runner.py", KERNEL / "kaggle_v2_exp014_runner.py")
    (KERNEL / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{OWNER}/{KERNEL_SLUG}",
        "title": "PBL6 V2 exp014 anticollapse",
        "code_file": "kaggle_v2_exp014_runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": list(INPUT_DATASETS),
        "kernel_sources": [],
        "competition_sources": [],
    }, indent=2), encoding="utf-8")
    return KERNEL


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--kernel-only", action="store_true", help="rebuild only the kernel folder")
    args = ap.parse_args()
    if not args.kernel_only:
        print(json.dumps(build_bundle(), indent=2))
    print(f"kernel -> {build_kernel()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
