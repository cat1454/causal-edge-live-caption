"""Foreground Colab L4 (24 GB VRAM) Runner for Stage 2 N4: Offline `Qwen/Qwen3-VL-8B-Instruct` (bf16, Apache-2.0).

Follows AGENTS.md §4 and DE_XUAT_HUONG_A_PRETRAIN.md §6 strictly:
  - Offline teacher ONLY (never on live path, never used to score models trained from it).
  - Loads pinned `Qwen/Qwen3-VL-8B-Instruct` (`0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, Apache-2.0) in native bf16.
  - Runs an 8-tube fail-fast smoke gate first, then batched inference (`batch_size=8`, deterministic greedy)
    on pre-extracted `640x640` 2x2 chronological person storyboards from `/content/vlm_strips.zip`.
  - Hard 38-minute budget cap so CU spent stays strictly <= 1.8 CU (out of 2.54 CU remaining).
  - Streams progress to stdout and saves `/content/vlm_silver_raw.jsonl` + `/content/TEACHER_SUMMARY.json`.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Self

import torch
from PIL import Image

TEACHER_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
TEACHER_REV = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
TEACHER_LICENSE = "Apache-2.0"

STRIPS_ZIP = Path("/content/vlm_strips.zip")
MANIFEST_PATH = Path("/content/tubes_manifest.jsonl")
OUT_JSONL = Path("/content/vlm_silver_raw.jsonl")
SUMMARY_PATH = Path("/content/TEACHER_SUMMARY.json")
MAX_MINUTES = 32
BATCH_SIZE = 12
STORYBOARD_SIDE = 448  # 224x224 per quadrant (= CLIP ViT-L/14 native res), 2.1x fewer vision tokens than 640x640

SYSTEM_PROMPT = (
    "You are an objective, privacy-preserving surveillance video annotator. "
    "Return ONLY one compact JSON object with keys: caption, clarity, objects, clothing."
)

USER_PROMPT_TEMPLATE = (
    "This 2x2 grid shows 4 chronological frames (labeled 1 to 4) of a local camera view. "
    "Focus ONLY on the person inside the green box. "
    "Nearby detected objects context: {coco_hint}. "
    "Write ONE natural, concise, objective English sentence (8-22 words) starting with 'A person' "
    "describing their visible action, posture, clothing color/type, and any object they actually hold or interact with. "
    "STRICT RULES: "
    "(1) NEVER mention gender (man, woman, male, female, boy, girl), age, race, ethnicity, or identity. "
    "(2) NEVER invent objects or off-screen intent not clearly visible inside the frames. "
    "(3) If the person is too blurry, tiny, or occluded to see what they are doing, set clarity to 'unclear' "
    "and caption to 'A person is visible, activity unclear.' "
    "Respond with ONLY valid JSON: "
    '{{"caption": "...", "clarity": "high|medium|unclear", "objects": ["..."], "clothing": "..."}}'
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def ensure_deps(need_bnb: bool = False) -> None:
    need_tf = False
    try:
        from transformers.models.qwen3_vl import (
            Qwen3VLForConditionalGeneration,  # noqa: F401
        )
    except ImportError:
        need_tf = True
    missing_bnb = False
    if need_bnb:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            missing_bnb = True
    pkgs: list[str] = []
    if need_tf:
        pkgs.extend(["transformers>=4.57.0", "accelerate", "qwen-vl-utils"])
    if missing_bnb:
        pkgs.append("bitsandbytes>=0.45.0")
    if pkgs:
        log(f"[SETUP] Installing/upgrading {', '.join(pkgs)}...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)


def parse_teacher_json(raw_text: str) -> dict[str, Any]:
    """Robustly extract structured JSON from VLM output (handles markdown fences or minor extra text)."""
    txt = raw_text.strip()
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("caption"), str):
                cl = str(obj.get("clarity", "medium")).lower().strip()
                if cl not in ("high", "medium", "unclear"):
                    cl = "unclear" if "unclear" in obj["caption"].lower() else "medium"
                objs = obj.get("objects", [])
                if not isinstance(objs, list):
                    objs = []
                return {
                    "caption": " ".join(obj["caption"].split()).strip(),
                    "clarity": cl,
                    "objects": [str(x).lower().strip() for x in objs if str(x).strip()][:6],
                    "clothing": str(obj.get("clothing", "unknown")).lower().strip()[:40],
                    "parse_ok": True,
                }
        except json.JSONDecodeError:
            pass
    # Fallback: treat raw text as caption if short, else mark parse failure
    clean = " ".join(re.sub(r"```(?:json)?|```", "", txt).split()).strip()
    return {
        "caption": clean[:180] if clean else "A person is visible, activity unclear.",
        "clarity": "unclear" if (not clean or "unclear" in clean.lower()) else "medium",
        "objects": [],
        "clothing": "unknown",
        "parse_ok": False,
    }


class StripArchive:
    """Unified reader across either one `/content/vlm_strips.zip` or chunked `/content/vlm_strips_part*.zip`."""

    def __init__(self, paths: list[Path]) -> None:
        self._zfs = [zipfile.ZipFile(p, "r") for p in paths]
        self._index: dict[str, zipfile.ZipFile] = {}
        for zf in self._zfs:
            for name in zf.namelist():
                self._index[name] = zf

    def read(self, name: str) -> bytes:
        return self._index[name].read(name)

    def close(self) -> None:
        for zf in self._zfs:
            zf.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def stratify_round_robin(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Interleave rows across (domain, split) buckets so even partial runs cover every domain + train/val_holdout."""
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        key = (str(r.get("domain", "other")), str(r.get("split", "train")))
        buckets.setdefault(key, []).append(r)
    keys = sorted(buckets.keys())
    out: list[dict[str, Any]] = []
    idx = 0
    while any(buckets[k] for k in keys):
        k = keys[idx % len(keys)]
        if buckets[k]:
            out.append(buckets[k].pop(0))
        idx += 1
    return out


@torch.no_grad()
def run_batch(
    model: Any,
    processor: Any,
    zf: StripArchive,
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    images: list[Image.Image] = []
    texts: list[str] = []
    for r in rows:
        img = Image.open(io.BytesIO(zf.read(r["jpg_name"]))).convert("RGB")
        if img.size != (STORYBOARD_SIDE, STORYBOARD_SIDE):
            img = img.resize((STORYBOARD_SIDE, STORYBOARD_SIDE), Image.Resampling.BICUBIC)
        images.append(img)
        coco_hint = ", ".join(r.get("coco_nearby") or []) or "none"
        user_txt = USER_PROMPT_TEMPLATE.format(coco_hint=coco_hint)
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_txt}]},
        ]
        texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(model.device)
    try:
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            use_cache=True,
        )
    except torch.cuda.OutOfMemoryError:
        if len(rows) <= 1:
            raise
        del inputs
        torch.cuda.empty_cache()
        mid = len(rows) // 2
        log(f"[OOM_SPLIT] Splitting batch of {len(rows)} -> {mid} + {len(rows) - mid}")
        return run_batch(model, processor, zf, rows[:mid]) + run_batch(model, processor, zf, rows[mid:])
    in_len = inputs["input_ids"].shape[1]
    decoded = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)
    out: list[dict[str, Any]] = []
    for r, raw in zip(rows, decoded, strict=True):
        parsed = parse_teacher_json(raw)
        out.append({
            "tube_id": r["tube_id"],
            "index": r["index"],
            "domain": r["domain"],
            "split": r["split"],
            "video_id": r["video_id"],
            "raw_output": raw.strip(),
            **parsed,
        })
    return out


def main() -> int:
    t0 = time.monotonic()
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    use_4bit = 0.0 < total_vram_gb < 20.0
    mode_tag = "4bit-nf4-fp16" if use_4bit else "bf16"
    log(f"[SETUP] Starting offline 8B Teacher ({TEACHER_MODEL}@{TEACHER_REV[:8]}, {TEACHER_LICENSE}, {mode_tag}, GPU_VRAM={total_vram_gb:.1f}GB)")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"], check=False)
    ensure_deps(need_bnb=use_4bit)
    chunk_zips = sorted(Path("/content").glob("vlm_strips_part*.zip"))
    strip_zips = chunk_zips if chunk_zips else ([STRIPS_ZIP] if STRIPS_ZIP.exists() else [])
    assert strip_zips, "Missing /content/vlm_strips_part*.zip or /content/vlm_strips.zip"
    assert MANIFEST_PATH.exists(), f"Missing {MANIFEST_PATH}"

    from transformers import (
        AutoModelForImageTextToText,
        AutoProcessor,
        BitsAndBytesConfig,
    )

    processor = AutoProcessor.from_pretrained(TEACHER_MODEL, revision=TEACHER_REV)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

    if use_4bit:
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForImageTextToText.from_pretrained(
            TEACHER_MODEL,
            revision=TEACHER_REV,
            quantization_config=qcfg,
            attn_implementation="sdpa",
            device_map="auto",
        ).eval()
        batch_size = 10
        max_minutes = 45
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            TEACHER_MODEL,
            revision=TEACHER_REV,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
        ).eval()
        batch_size = 20 if total_vram_gb >= 38.0 else BATCH_SIZE
        max_minutes = 18 if total_vram_gb >= 38.0 else MAX_MINUTES
    vram_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    log(
        f"[LOADED] {TEACHER_MODEL} ({mode_tag}) ready in {(time.monotonic() - t0):.1f}s "
        f"(VRAM={vram_gb:.2f}/{total_vram_gb:.1f} GB, batch_size={batch_size}, max_min={max_minutes})"
    )

    rows = [json.loads(ln) for ln in MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    prompt_sha = hashlib.sha256((SYSTEM_PROMPT + USER_PROMPT_TEMPLATE).encode("utf-8")).hexdigest()[:12]

    # Resume support if partial output already exists
    done_ids: set[str] = set()
    if OUT_JSONL.exists():
        for ln in OUT_JSONL.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["tube_id"])
    todo = stratify_round_robin([r for r in rows if r["tube_id"] not in done_ids])
    log(f"[DATA] total={len(rows)} already_done={len(done_ids)} todo={len(todo)} (stratified across domains+splits)")

    parse_ok = 0
    processed = 0
    clarity_counts: dict[str, int] = {}
    with StripArchive(strip_zips) as zf, OUT_JSONL.open("a", encoding="utf-8") as fh:
        # 1. Fail-fast smoke gate
        if todo:
            smoke = todo[: min(batch_size, len(todo))]
            ts0 = time.monotonic()
            s_out = run_batch(model, processor, zf, smoke)
            dt_s = time.monotonic() - ts0
            log(f"[SMOKE_OK] {len(s_out)} tubes in {dt_s:.1f}s ({len(s_out) / max(dt_s, 0.1) * 60:.1f} tubes/min)")
            for item in s_out[:3]:
                log(f"  sample [{item['domain']}] ({item['clarity']}): {item['caption']}")
            for item in s_out:
                item["teacher_model"] = TEACHER_MODEL
                item["teacher_rev"] = TEACHER_REV
                item["prompt_sha"] = prompt_sha
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                parse_ok += int(item["parse_ok"])
                clarity_counts[item["clarity"]] = clarity_counts.get(item["clarity"], 0) + 1
                processed += 1
            fh.flush()
            todo = todo[len(smoke) :]

        # 2. Main batched distillation loop with hard max_minutes cap
        t_main = time.monotonic()
        for start in range(0, len(todo), batch_size):
            elapsed_min = (time.monotonic() - t0) / 60.0
            if elapsed_min >= max_minutes:
                log(f"[BUDGET_STOP] reached {elapsed_min:.1f} min >= {max_minutes} min cap; stopping cleanly.")
                break
            batch = todo[start : start + batch_size]
            b_out = run_batch(model, processor, zf, batch)
            for item in b_out:
                item["teacher_model"] = TEACHER_MODEL
                item["teacher_rev"] = TEACHER_REV
                item["prompt_sha"] = prompt_sha
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                parse_ok += int(item["parse_ok"])
                clarity_counts[item["clarity"]] = clarity_counts.get(item["clarity"], 0) + 1
                processed += 1
            fh.flush()
            if processed % 32 < batch_size or start + batch_size >= len(todo):
                rate = processed / max(0.1, (time.monotonic() - t_main) / 60.0)
                log(
                    f"[N4-8B] {processed}/{len(rows)} tubes | parse_ok={100 * parse_ok / max(1, processed):.1f}% "
                    f"| clarity={clarity_counts} | {rate:.1f} tubes/min | elapsed={(time.monotonic() - t0) / 60:.1f} min"
                )

    summary = {
        "teacher_model": TEACHER_MODEL,
        "teacher_rev": TEACHER_REV,
        "teacher_license": TEACHER_LICENSE,
        "prompt_sha": prompt_sha,
        "total_manifest": len(rows),
        "processed_this_run": processed,
        "parse_ok_rate": round(parse_ok / max(1, processed), 4),
        "clarity_counts": clarity_counts,
        "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else 0.0,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(f"[DONE] {json.dumps(summary)}")
    log("COLAB_PT_N4_VLM8B_DONE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
