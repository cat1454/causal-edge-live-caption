"""Score a selected C1 checkpoint ONCE on the test split (ActivityNet val_1 + val_2, 4,917 videos).

Reports, as required by docs/harness/eval_contract.md §3: Live Score (BLEU-1*/METEOR/ROUGE-L), Live Score after
shuffling captions across videos, the grounding gap with bootstrap CI95, All / Clean / Overlap subsets (Kinetics-700
YouTube-id overlap from E0), caption uniqueness, and the dense metrics of the E0 port (reported, not selected on).

  python -m scripts.eval_pt_c1_test --ckpt output/pt_c1/<run>/best.pt --features-dir <npz dir> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from online_lvc_pt.c1_data import FeatureBank
from online_lvc_pt.c1_decoding import (
    DecodingConfig,
    VocabConstraint,
    live_predictions_decoded,
    load_train_vocab,
)
from online_lvc_pt.c1_infer import live_predictions
from online_lvc_pt.c1_model import C1Captioner, C1Config
from online_lvc_v2.bpe import PureBPETokenizer
from scripts.densevid_eval_py3 import evaluate as dense_evaluate
from scripts.live_to_events import merge_consecutive
from scripts.lvc_grounding_gap import paired_gap, shuffle_predictions
from scripts.lvc_live_score import evaluate as live_score
from scripts.train_pt_c1 import _amp_dtype

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "third_party/lvc_official/data/validation"
SPLIT = ROOT / "output/split_v4/split_v4.json"
OVERLAP = ROOT / "output/lvc_benchmark/E0/kinetics_overlap.json"


def load_c1(ckpt: Path, device: str) -> tuple[C1Captioner, PureBPETokenizer, dict]:
    if not ckpt.exists():
        raise FileNotFoundError(f"{ckpt} missing (no epoch passed the dev grounding gates?), see result.json")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = C1Captioner(C1Config(**payload["config"]))
    model.load_state_dict(payload["model"])
    bpe = PureBPETokenizer.load(ckpt.parent / "pure_bpe_vocab.json")
    return model.to(device).eval(), bpe, payload


def subset_gaps(own: dict, shuf: dict, overlap: set[str]) -> dict:
    vids = sorted(set(own) & set(shuf))
    subsets = {"all": vids, "clean": [v for v in vids if v not in overlap], "overlap": [v for v in vids if v in overlap]}
    return {k: {"n": len(v), "gap_LS": paired_gap({x: own[x] for x in v}, {x: shuf[x] for x in v})["LS"]}
            for k, v in subsets.items() if v}


def build_decoding_config(
    bpe: PureBPETokenizer,
    beam: int,
    no_repeat: int,
    train_vocab_path: Path | None,
    length_penalty: float,
) -> tuple[DecodingConfig | None, set[bytes] | None, dict[str, object] | None]:
    """Build an optional E8 DecodingConfig when any non-greedy option is requested."""
    if beam <= 1 and no_repeat <= 0 and train_vocab_path is None:
        return None, None, None
    vocab_pieces: set[bytes] | None = None
    vocab_meta: dict[str, object] | None = None
    constraint: VocabConstraint | None = None
    if train_vocab_path is not None:
        vocab_pieces, vocab_meta = load_train_vocab(train_vocab_path)
        constraint = VocabConstraint(bpe, vocab_pieces)
    cfg = DecodingConfig(beam=beam, length_penalty=length_penalty, no_repeat=no_repeat, constraint=constraint)
    meta: dict[str, object] = {"beam": beam, "length_penalty": length_penalty, "no_repeat": no_repeat}
    if vocab_meta is not None:
        meta["train_vocab"] = vocab_meta
    return cfg, vocab_pieces, meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--features-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--window-sec", type=float, default=None, help="default: the value used in training")
    ap.add_argument("--skip-dense", action="store_true")
    ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--no-repeat", type=int, default=0)
    ap.add_argument("--train-vocab", type=Path, default=None, help="saved train_vocab.json for E8 byte constraint")
    ap.add_argument("--length-penalty", type=float, default=1.0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, bpe, payload = load_c1(args.ckpt, device)
    window = args.window_sec or float(payload.get("train_args", {}).get("window_sec", 32.0))
    amp = _amp_dtype()
    dec_cfg, vocab_pieces, dec_meta = build_decoding_config(
        bpe, args.beam, args.no_repeat, args.train_vocab, args.length_penalty
    )
    split = json.loads(SPLIT.read_text(encoding="utf-8"))["activitynet"]
    gts = [json.loads((VAL / f).read_text(encoding="utf-8")) for f in ("val_1.json", "val_2.json")]
    durations = {v: float((gts[0].get(v) or gts[1][v])["duration"]) for v in split["test"]}
    bank = FeatureBank.from_dir(args.features_dir, split["test"])
    dec_stats: dict[str, float] = {}
    if dec_cfg is not None:
        preds = live_predictions_decoded(
            model, bank, durations, bpe, window, device, dec_cfg, amp_dtype=amp, stats=dec_stats
        )
    else:
        preds = live_predictions(model, bank, durations, bpe, window, device, amp_dtype=amp)
    sub = {"version": "VERSION 1.0", "external_data": {"used": False}, "results": preds}
    p, ps = args.out_dir / "test_pred.json", args.out_dir / "test_pred_shuffled.json"
    p.write_text(json.dumps(sub), encoding="utf-8")
    ps.write_text(json.dumps(shuffle_predictions(sub)), encoding="utf-8")
    gt_files = [VAL / "val_1.json", VAL / "val_2.json"]
    own, shuf = live_score(p, gt_files), live_score(ps, gt_files)
    sents = [s["sentence"] for segs in preds.values() for s in segs]
    report = {"ckpt": str(args.ckpt), "ckpt_epoch": payload.get("epoch"), "dev_row": payload.get("row"), "window_sec": window,
              "coverage": {"test_videos": len(split["test"]), "with_features": len(preds)},
              "LS": own["summary_x100"], "LS_shuffled": shuf["summary_x100"]["LS"],
              "subsets": subset_gaps(own["per_video"], shuf["per_video"],
                                     set(json.loads(OVERLAP.read_text(encoding="utf-8"))["any_split"])),
              "uniq_ratio": round(len(set(sents)) / max(1, len(sents)), 4)}
    if dec_meta is not None:
        from scripts.e8_decoding_dev_pt import caption_diagnostics

        report["decoding"] = {
            **dec_meta,
            "constraint_fallbacks": int(dec_stats.get("fallbacks", 0)),
            "ms_per_emission": round(float(dec_stats.get("ms_per_emission", 0.0)), 3),
            "elapsed_sec": round(float(dec_stats.get("elapsed_sec", 0.0)), 2),
        }
        if vocab_pieces is not None:
            report["diagnostics"] = caption_diagnostics(preds, vocab_pieces)
    if model.cfg.prefix_len > 0:  # E5: grounding must hold with and without the previous-caption prefix
        nop = live_predictions(model, bank, durations, bpe, window, device, amp_dtype=amp, use_prefix=False)
        q, qs = args.out_dir / "test_pred_noprefix.json", args.out_dir / "test_pred_noprefix_shuffled.json"
        q.write_text(json.dumps({**sub, "results": nop}), encoding="utf-8")
        qs.write_text(json.dumps(shuffle_predictions({**sub, "results": nop})), encoding="utf-8")
        nop_own, nop_shuf = live_score(q, gt_files), live_score(qs, gt_files)
        report["no_prefix"] = {"LS": nop_own["summary_x100"], "LS_shuffled": nop_shuf["summary_x100"]["LS"],
                               "subsets": subset_gaps(nop_own["per_video"], nop_shuf["per_video"],
                                                      set(json.loads(OVERLAP.read_text(encoding="utf-8"))["any_split"]))}
    if not args.skip_dense:
        report["dense_emitted_x100"] = dense_evaluate(preds, gts)["mean_x100"]
        report["dense_merged_x100"] = dense_evaluate(merge_consecutive(preds), gts)["mean_x100"]
    (args.out_dir / "TEST_REPORT.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("LS", "uniq_ratio")}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
