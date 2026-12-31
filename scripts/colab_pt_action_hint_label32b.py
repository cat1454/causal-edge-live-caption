"""Colab A100-80GB BF16 `Qwen/Qwen3-VL-32B-Instruct` teacher with action-label hints (pilot, then full run).

Same model, decoding and privacy / anti-hallucination rules as the v5 labeller (`colab_pt_n4_v5_label32b.py`),
plus one optional hint: the dataset's human action label, which the teacher may use ONLY if visible.
Rows with `action_hint = null` get the exact v5 prompt (no-hint control). Remote file names are kept from v5 so
`supervise_colab_pt_n4_v5_label32b.py --runner` can drive it.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

CONTENT = Path("/content")
OUT_DIR = CONTENT / "n4v5_32b_out"
MODEL_ID = "Qwen/Qwen3-VL-32B-Instruct"
LOG_EVERY_SEC = 60.0  # `colab exec --timeout 900` aborts after 900 s without output

SYSTEM_PROMPT_V5 = (
    "You are an objective, evidence-grounded, privacy-preserving video annotator. "
    "Return ONLY one compact JSON object with keys: caption, clarity, hands_empty, objects, clothing."
)

USER_PROMPT_V5 = (
    "This 2x2 grid shows 4 chronological frames (1 to 4) of a scene. "
    "Focus ONLY on the person inside the green box. "
    "Optional detector hints (may be incomplete or noisy): {coco_hint}. "
    "Write ONE natural, varied, concise English sentence (8-22 words) starting with 'A person' "
    "describing ONLY their clearly visible posture, action, movement, clothing, and immediate surroundings. "
    "STRICT ANTI-HALLUCINATION & PRIVACY RULES: "
    "(1) NEVER mention gender (man, woman, male, female, boy, girl), age, race, ethnicity, or identity. "
    "(2) Set hands_empty to true unless you unmistakably see an object being held, worn in hand, eaten, drunk, or used "
    "by THIS person. NEVER guess unseen small objects (phone, cup, bottle, book, handbag, pen, laptop). "
    "(3) Describe clothing color ONLY when clearly visible inside the green box; use neutral descriptions "
    "('dark clothing', 'light top') under dim lighting and NEVER guess bright colors like red unless unmistakably red. "
    "(4) Ignore objects or clothing belonging to neighboring people outside the green box. "
    "(5) If the person is too blurry, tiny, or occluded to identify their posture/action, set clarity to 'unclear' "
    "and caption to 'A person is visible, activity unclear.' "
    "Return ONLY valid JSON: "
    '{{"caption": "...", "clarity": "high|medium|unclear", "hands_empty": true, "objects": [], "clothing": "..."}}'
)


HINT_SENTENCE = (
    "Human dataset label for this clip (may be wrong, or may happen outside the green box): '{action_hint}'. "
    "Use this label ONLY if the frames clearly show THIS person doing it; otherwise describe what is actually visible. "
    "If the posture or position changes during the sequence, describe that change in plain words. "
    "NEVER mention frames, frame numbers, panels, images or the grid in the caption. "
    "Keep the caption to at most 22 words. "
)


def build_user_prompt(row: dict[str, Any], coco_hint: str) -> str:
    base = USER_PROMPT_V5.format(coco_hint=coco_hint)
    hint = row.get("action_hint")
    if not hint:
        return base
    marker = "Write ONE natural"
    return base.replace(marker, HINT_SENTENCE.format(action_hint=hint) + marker, 1)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def should_log(n_labeled: int, total: int, sec_since_log: float) -> bool:
    """Progress line for the first rows, the last row, and at least once per LOG_EVERY_SEC."""
    return n_labeled <= 16 or n_labeled >= total or sec_since_log >= LOG_EVERY_SEC


def ensure_deps(need_bnb: bool = False) -> None:
    need = []
    try:
        from transformers.models.qwen3_vl import (
            Qwen3VLForConditionalGeneration,  # noqa: F401
        )
    except ImportError:
        need.extend(["transformers>=4.57.0", "accelerate", "qwen-vl-utils"])
    if need_bnb:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            need.append("bitsandbytes>=0.45.0")
    if need:
        log(f"[SETUP] Installing {', '.join(need)}...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *need], check=True)


def reassemble_zip(stem: str) -> Path:
    z_direct = CONTENT / f"{stem}.zip"
    if z_direct.is_file():
        return z_direct
    parts = sorted(CONTENT.glob(f"{stem}.part*"))
    if not parts:
        raise FileNotFoundError(f"Missing {stem}.zip or {stem}.part* in {CONTENT}")
    with z_direct.open("wb") as out_f:
        for p in parts:
            out_f.write(p.read_bytes())
    log(f"[SETUP] Reassembled {z_direct.name} ({z_direct.stat().st_size / 1e6:.2f} MB) from {len(parts)} parts")
    return z_direct


def parse_teacher_json(raw_text: str) -> dict[str, Any]:
    txt = raw_text.strip()
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("caption"), str):
                cl = str(obj.get("clarity", "medium")).lower().strip()
                if cl not in ("high", "medium", "unclear"):
                    cl = "medium"
                he = obj.get("hands_empty", True)
                if isinstance(he, str):
                    he = he.strip().lower() in ("true", "yes", "1")
                objs = obj.get("objects", [])
                if not isinstance(objs, list):
                    objs = []
                cap = " ".join(obj["caption"].split()).strip()
                if not cap:
                    cap = "A person is visible, activity unclear."
                    cl = "unclear"
                return {
                    "caption": cap,
                    "clarity": cl,
                    "hands_empty": bool(he),
                    "objects": [str(x).strip().lower() for x in objs if str(x).strip()][:5],
                    "clothing": str(obj.get("clothing", "")).strip()[:80],
                    "parse_ok": True,
                }
        except json.JSONDecodeError:
            pass
    return {
        "caption": "A person is visible, activity unclear.",
        "clarity": "unclear",
        "hands_empty": True,
        "objects": [],
        "clothing": "",
        "parse_ok": False,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip-stem", default="n4_v5_strips_bundle")
    ap.add_argument("--manifest", type=Path, default=CONTENT / "n4_v5_label_manifest.jsonl")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=150.0)
    args, _ = ap.parse_known_args()

    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    if vram_gb >= 70.0:
        model_id = MODEL_ID
        use_4bit = False
        precision_tag = "bfloat16_native"
        bs = args.batch_size
    elif vram_gb >= 35.0:
        model_id = MODEL_ID
        use_4bit = True
        precision_tag = "nf4_4bit_bf16_compute"
        bs = args.batch_size
    elif vram_gb >= 20.0:
        # Try Qwen3-VL-32B-Instruct NF4 4-bit on L4 (22.5 GB VRAM) first to keep 100% 32B teacher homogeneity;
        # falls back cleanly to Qwen3-VL-8B-Instruct BF16 if L4 OOMs.
        model_id = MODEL_ID
        use_4bit = True
        precision_tag = "nf4_4bit_bf16_l4"
        bs = 2
    else:
        raise RuntimeError(f"Insufficient GPU VRAM for teacher VLM: {gpu_name} ({vram_gb:.1f} GB)")

    ensure_deps(need_bnb=use_4bit)
    from PIL import Image
    from transformers import AutoProcessor, BitsAndBytesConfig
    from transformers.models.qwen3_vl import Qwen3VLForConditionalGeneration

    zip_path = reassemble_zip(args.zip_stem)
    rows = [json.loads(ln) for ln in args.manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_jsonl = OUT_DIR / "vlm_v5_32b_silver_raw.jsonl"

    done_ids: set[str] = set()
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["tube_id"])
    todo = [r for r in rows if r["tube_id"] not in done_ids]
    log(f"[N4V5-VLM] GPU={gpu_name} ({vram_gb:.1f} GB) | model={model_id} | prec={precision_tag} | total={len(rows)} done={len(done_ids)} todo={len(todo)} bs={bs}")

    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "left"
    try:
        if use_4bit:
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_id,
                quantization_config=qcfg,
                device_map={"": 0},
            )
        else:
            model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    except Exception as exc:
        # No silent 8B fallback: the pilot measures the 32B teacher, so fail fast instead of spending CU on 8B.
        log(f"[HINT-32B] loading {model_id} ({precision_tag}) on {gpu_name} failed: {type(exc).__name__}: {exc}")
        raise
    model.eval()
    t_load = time.monotonic() - t0
    log(f"[N4V5-VLM] Loaded {model_id} ({precision_tag}) in {t_load:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.1f} GB")

    n_ok = 0
    n_labeled = 0
    t_inf0 = t_log = time.monotonic()
    with zipfile.ZipFile(zip_path, "r") as zf, out_jsonl.open("a", encoding="utf-8") as fout:
        names = set(zf.namelist())
        for s in range(0, len(todo), bs):
            if (time.monotonic() - t0) / 60.0 >= args.max_minutes:
                log(f"[N4V5-32B] Watchdog stop at {n_labeled}/{len(todo)}")
                break
            batch = todo[s : s + bs]
            imgs, texts, valid_rows = [], [], []
            for r in batch:
                jpg_name = r.get("strip_name", f"{r['tube_id']}.jpg")
                if jpg_name not in names:
                    continue
                im = Image.open(io.BytesIO(zf.read(jpg_name))).convert("RGB")
                hint = ", ".join(r.get("coco_nearby", [])[:6]) or "none"
                msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT_V5},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": im},
                            {"type": "text", "text": build_user_prompt(r, hint)},
                        ],
                    },
                ]
                imgs.append(im)
                texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                valid_rows.append(r)
            if not valid_rows:
                continue

            inputs = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                gen_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)
            in_len = inputs["input_ids"].shape[1]
            decoded = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)

            for r, raw in zip(valid_rows, decoded, strict=True):
                parsed = parse_teacher_json(raw)
                n_labeled += 1
                if parsed["parse_ok"]:
                    n_ok += 1
                rec = {"tube_id": r["tube_id"], "teacher_model": model_id, "prompt": "v5+hint_v2" if r.get("action_hint") else "v5", **parsed}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            if should_log(n_labeled, len(todo), time.monotonic() - t_log):
                t_log = time.monotonic()
                el_inf = max(1e-3, time.monotonic() - t_inf0)
                rate = n_labeled / (el_inf / 3600.0)
                eta_m = (len(todo) - n_labeled) / max(1.0, rate) * 60.0
                log(f"[N4V5-32B] {n_labeled}/{len(todo)} | {rate:.0f} tubes/h | parse_ok={100*n_ok/max(1,n_labeled):.1f}% | eta={eta_m:.1f}m")

    el_tot = (time.monotonic() - t0) / 60.0
    summary = {
        "teacher_model": model_id,
        "gpu": gpu_name,
        "precision": precision_tag,
        "total_requested": len(rows),
        "labeled_this_run": n_labeled,
        "parse_ok_pct": round(100.0 * n_ok / max(1, n_labeled), 2),
        "load_sec": round(t_load, 1),
        "total_elapsed_min": round(el_tot, 2),
        "effective_tubes_per_hour": round(n_labeled / max(1e-3, (time.monotonic() - t_inf0) / 3600.0), 1),
    }
    (OUT_DIR / "N4V5_32B_SUMMARY.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"[N4V5-32B DONE] {json.dumps(summary)}")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
