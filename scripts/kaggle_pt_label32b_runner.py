"""Kaggle 2x T4: label tube strips with the same Qwen3-VL-32B teacher, prompt and decoding as the Colab runs (offline, 0 CU).

The 4-bit model does not fit one T4, so its layers are split over both. Prompt and parser are imported from
scripts/colab_pt_action_hint_label32b.py (packaged next to the strips), never copied.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", "/tmp/hf")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

OUT = Path("/kaggle/working/out")
RAW_NAME = "vlm_v5_32b_silver_raw.jsonl"
DEPS = ("transformers>=5.2.0", "accelerate", "bitsandbytes>=0.45.0")
MIN_FREE_GB = 72.0  # the 32B weights are about 66 GB
MAX_MEMORY = {0: "11GiB", 1: "13GiB", "cpu": "0GiB"}  # GPU 0 also holds the image tower and the inputs
BATCH = 2
MAX_MINUTES = 480.0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_teacher(model_id: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig
    from transformers.models.qwen3_vl import Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "left"
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, quantization_config=quant, device_map="auto", max_memory=MAX_MEMORY)
    return processor, model.eval()


def label_batch(teacher: Any, processor: Any, model: Any, rows: list[dict[str, Any]], strips: Path) -> list[dict[str, Any]]:
    import torch
    from PIL import Image

    images, texts = [], []
    for r in rows:
        with Image.open(strips / r["strip_name"]) as im:
            images.append(im.convert("RGB"))
        hint = ", ".join(r.get("coco_nearby", [])[:6]) or "none"
        content = [{"type": "image", "image": images[-1]}, {"type": "text", "text": teacher.build_user_prompt(r, hint)}]
        messages = [{"role": "system", "content": teacher.SYSTEM_PROMPT_V5}, {"role": "user", "content": content}]
        texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to("cuda:0")
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    decoded = processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return [{"tube_id": r["tube_id"], "teacher_model": teacher.MODEL_ID, "prompt": "v5+hint_v2" if r.get("action_hint") else "v5",
             **teacher.parse_teacher_json(raw)} for r, raw in zip(rows, decoded, strict=True)]


def main() -> int:
    t0 = time.monotonic()
    manifest = sorted(Path("/kaggle/input").rglob("label_manifest.jsonl"))
    if len(manifest) != 1:
        raise FileNotFoundError(f"expected one label_manifest.jsonl, found {len(manifest)}")
    package = manifest[0].parent
    free_gb = shutil.disk_usage("/tmp").free / 1e9
    log(f"free disk in /tmp: {free_gb:.0f} GB")
    if free_gb < MIN_FREE_GB:
        raise RuntimeError(f"{free_gb:.0f} GB free, the weights need {MIN_FREE_GB:.0f}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *DEPS], check=True)
    sys.path.insert(0, str(package))
    import torch

    import scripts.colab_pt_action_hint_label32b as teacher

    if torch.cuda.device_count() < 2:
        raise RuntimeError("needs two GPUs")
    rows = [json.loads(ln) for ln in manifest[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
    processor, model = load_teacher(teacher.MODEL_ID)
    log(f"loaded in {(time.monotonic() - t0) / 60:.1f} min, VRAM {[round(torch.cuda.memory_allocated(i) / 1e9, 1) for i in range(2)]} GB")
    OUT.mkdir(parents=True, exist_ok=True)
    n_ok = n_done = 0
    with (OUT / RAW_NAME).open("w", encoding="utf-8") as f:
        for s in range(0, len(rows), BATCH):
            if (time.monotonic() - t0) / 60 > MAX_MINUTES:
                log("stopped: time budget used")
                break
            for rec in label_batch(teacher, processor, model, rows[s : s + BATCH], package / "strips"):
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_ok, n_done = n_ok + rec["parse_ok"], n_done + 1
            f.flush()
            if n_done <= 8 or n_done % 20 < BATCH or n_done == len(rows):
                log(f"{n_done}/{len(rows)} parse_ok={n_ok} | {rec['caption'][:90]}")
    import transformers

    summary = {"teacher_model": teacher.MODEL_ID, "gpu": f"{torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}", "precision": "nf4_4bit_bf16_split",
               "transformers": transformers.__version__, "requested": len(rows), "labelled": n_done, "parse_ok": n_ok,
               "minutes": round((time.monotonic() - t0) / 60, 1)}
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(json.dumps(summary))
    return 0 if n_done == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
