"""Step 3 (0 CU local): Evaluate Direction A `C1` + `C1-Person-GPT2` on 120 Local Human-Written UCA CCTV Clips.

Uses real human-written surveillance captions from `output/pbl6_full_sentence_018/sent_val_bundle/`
(`cctv_sent_val_manifest.json`, N=120 clips, 8 frames each at 224x224) to measure zero-shot transfer
(neither `C1` ActivityNet nor `C1-Person-GPT2` N4 was trained on UCA!) with BLEU-1..4, METEOR,
ROUGE-L, CIDEr (x100 scale, exact `online_lvc.metrics.compute_caption_corpus_metrics`), and
Own-vs-Shuffled Visual Grounding Gap (paired bootstrap CI95).

  python -m scripts.eval_pt_uca_local_val
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "pbl6_ai_package") not in sys.path:
    sys.path.insert(0, str(ROOT / "pbl6_ai_package"))

from online_lvc.metrics import compute_caption_corpus_metrics
from online_lvc_pt.c1_decoding import VocabConstraint, decode_beam, load_train_vocab
from online_lvc_pt.c1_model import C1Captioner, C1Config
from online_lvc_pt.c1_person_gpt2 import C1PersonGPT2Captioner, C1PersonGPT2Config
from online_lvc_pt.c1_person_model import encode_coco_nearby_multihot
from online_lvc_pt.infra.clip_encoder import FrozenClipImageEncoder, preprocess_frames
from online_lvc_pt.infra.detector_dfine import FrozenDFinePersonDetector
from online_lvc_pt.infra.lm_distilgpt2 import load_distilgpt2_backbone
from online_lvc_pt.live_pipeline import _preprocess_crop_gpu
from online_lvc_pt.meva_crops import (
    DEFAULT_PAD_RATIO,
    square_padded_box,
    trajectory_features,
)
from online_lvc_v2.bpe import PureBPETokenizer
from scripts.extract_pt_n4_person_tubes import CTX_PAD_RATIO, nearby_coco_objects
from scripts.train_pt_c1_person import score_captions_with_gap
from scripts.train_pt_c1_person_gpt2 import grammar_defect_diagnostics


@torch.no_grad()
def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    bundle = ROOT / "output/pbl6_full_sentence_018/sent_val_bundle"
    manifest = json.loads((bundle / "cctv_sent_val_manifest.json").read_text(encoding="utf-8"))
    recs = manifest["records"]

    clip_enc = FrozenClipImageEncoder.from_pretrained(device=device, dtype=dtype)
    detector = FrozenDFinePersonDetector.from_pretrained(device=device, dtype=dtype)

    # Load Stage 1 C1 (ActivityNet)
    c1_ckpt = ROOT / "output/pt_c1/main_s22/best.pt"
    c1_p = torch.load(c1_ckpt, map_location="cpu", weights_only=False)
    c1_model = C1Captioner(C1Config(**c1_p["config"])).to(device).eval()
    c1_model.load_state_dict(c1_p["model"])
    c1_bpe = PureBPETokenizer.load(c1_ckpt.parent / "pure_bpe_vocab.json")
    c1_vocab, _ = load_train_vocab(ROOT / "output/pt_e8/train_vocab.json")
    c1_constraint = VocabConstraint(c1_bpe, c1_vocab)

    # Load Stage 2 N4-v2 C1-Person-GPT2
    gp_ckpt = torch.load(ROOT / "output/pt_n4/c1_person_gpt2/best.pt", map_location="cpu", weights_only=False)
    lm, tok, _ = load_distilgpt2_backbone(device=device, verify=True, unfreeze_top_blocks=0)
    c1p_model = C1PersonGPT2Captioner(C1PersonGPT2Config(**gp_ckpt["config"]), lm).to(device).eval()
    sd = c1p_model.state_dict()
    for k, v in gp_ckpt["state_dict_trainable"].items():
        sd[k] = v.to(device)
    c1p_model.load_state_dict(sd)
    t_mu, t_sd = np.asarray(gp_ckpt["tight_mean"], dtype=np.float32), np.asarray(gp_ckpt["tight_std"], dtype=np.float32)
    c_mu, c_sd = np.asarray(gp_ckpt["ctx_mean"], dtype=np.float32), np.asarray(gp_ckpt["ctx_std"], dtype=np.float32)

    mean_t = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    refs: list[str] = []
    c1_preds: list[str] = []
    c1p_preds: list[str] = []

    for r in recs:
        sents = r.get("sentences") or []
        if not sents:
            continue
        npz_path = bundle / r["cache"]
        if not npz_path.is_file():
            continue
        with np.load(npz_path, allow_pickle=False) as d:
            frames = d["pixels"]  # [8, 224, 224, 3] RGB uint8
        refs.append(str(sents[0]).strip())

        # Stage 1 C1 full-frame CLIP
        pix = preprocess_frames(frames, device=device).to(dtype=dtype)
        f_cls = clip_enc.encode(pix)["cls"].float()  # [8, 1024]
        ages = torch.arange(len(frames) - 1, -1, -1, device=device, dtype=torch.float32).unsqueeze(0)
        mask = torch.ones((1, len(frames)), dtype=torch.bool, device=device)
        elapsed = torch.tensor([float(len(frames))], dtype=torch.float32, device=device)
        mem = c1_model.encode(f_cls.unsqueeze(0), ages, mask, elapsed)
        ids = decode_beam(c1_model, mem, mask, bos=int(c1_bpe.bos_id), eos=int(c1_bpe.eos_id), beam=3, no_repeat=3, constraint=c1_constraint)[0].tolist()
        c1_preds.append(c1_bpe.decode(ids).strip())

        # Stage 2 N4-v2 C1-Person-GPT2 on primary detected person (fallback full-frame box if no det)
        det_outs = detector.detect_persons_and_objects(frames, person_threshold=0.20, object_threshold=0.25, batch_size=8)
        h, w = frames.shape[1], frames.shape[2]
        boxes = []
        coco_all: list[str] = []
        tight_list, ctx_list = [], []
        last_box = [0.15 * w, 0.15 * h, 0.85 * w, 0.85 * h]
        for fi, fr in enumerate(frames):
            pb = det_outs[fi]["person_boxes"]
            bx = [float(x) for x in pb[0]] if len(pb) > 0 else list(last_box)
            last_box = bx
            boxes.append(bx)
            coco_all.extend(nearby_coco_objects(bx, det_outs[fi]))
            fg = torch.from_numpy(fr).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            tight_list.append(_preprocess_crop_gpu(fg, square_padded_box(bx, w, h, pad_ratio=DEFAULT_PAD_RATIO), mean_t, std_t))
            ctx_list.append(_preprocess_crop_gpu(fg, square_padded_box(bx, w, h, pad_ratio=CTX_PAD_RATIO), mean_t, std_t))
        t_cls = clip_enc.encode(torch.cat(tight_list, dim=0).to(dtype=dtype))["cls"].float().cpu().numpy()[None]
        c_cls = clip_enc.encode(torch.cat(ctx_list, dim=0).to(dtype=dtype))["cls"].float().cpu().numpy()[None]
        tr_np = trajectory_features(np.asarray(boxes, dtype=np.float32), w, h)[None]
        co_np = encode_coco_nearby_multihot(list(dict.fromkeys(coco_all)))[None]
        pref, _ = c1p_model.encode_prefix(
            torch.from_numpy((t_cls - t_mu) / t_sd).to(device),
            torch.from_numpy((c_cls - c_mu) / c_sd).to(device),
            torch.from_numpy(tr_np).to(device),
            torch.from_numpy(co_np).to(device),
        )
        c1p_preds.append(c1p_model.generate_captions(pref, tok, num_beams=4, no_repeat_ngram_size=3)[0])

    def _eval_block(name: str, preds: list[str]) -> dict[str, Any]:
        corp = compute_caption_corpus_metrics(preds, [[ref] for ref in refs])
        gap = score_captions_with_gap(preds, refs)
        gram = grammar_defect_diagnostics(preds)
        return {
            "name": name,
            "b1": round(100.0 * corp.get("bleu1", 0.0), 2),
            "b4": round(100.0 * corp.get("bleu4", 0.0), 2),
            "meteor": round(100.0 * corp.get("meteor", 0.0), 2),
            "rouge_l": round(100.0 * corp.get("rouge_l", 0.0), 2),
            "cider": round(100.0 * corp.get("cider", 0.0), 2),
            "grounding_gap_rl": gap["grounding_gap_rouge_l"],
            "grounding_gap_ci95": gap["grounding_gap_ci95"],
            "unique_ratio": gap["unique_ratio"],
            "grammar_defect_pct": gram["any_defect_rate_pct"],
        }

    out = {
        "dataset": "UCA local cctv_sent_val (real human-written CCTV captions, ZERO UCA training)",
        "n_clips": len(refs),
        "c1_anet_zeroshot": _eval_block("c1_anet_zeroshot", c1_preds),
        "c1_person_gpt2_zeroshot": _eval_block("c1_person_gpt2_zeroshot", c1p_preds),
        "samples": [
            {"human_uca": refs[i], "c1_scene": c1_preds[i], "c1_person_gpt2": c1p_preds[i]}
            for i in range(min(10, len(refs)))
        ],
    }
    out_dir = ROOT / "output/pt_uca"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "UCA_LOCAL_VAL_ZEROSHOT.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "samples"}, indent=1), flush=True)
    for sp in out["samples"][:6]:
        print("  HUMAN:", sp["human_uca"])
        print("    C1-Scene:", sp["c1_scene"])
        print("    C1-Person-GPT2:", sp["c1_person_gpt2"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
