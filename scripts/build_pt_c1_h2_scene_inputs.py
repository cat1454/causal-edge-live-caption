"""Collect the whole-frame view of every C1 tube for hypothesis H2 (local CPU only, resumable, no model).

  python -m scripts.build_pt_c1_h2_scene_inputs --plan       # tube list, plus the AVA / MEVA features that already exist
  python -m scripts.build_pt_c1_h2_scene_inputs --decode     # one lossless WebP column per tube (JPEG moves CLIP features by cosine 0.05-0.2): 8 frames, then the tight crop of steps 0 and 7

Parts: tr / va (v5 cache, same row order), ex / ho (everyday actions, train / holdout), wi (WiMANS bench, report only).
Locked-Test rows are never read. The two crops let Kaggle prove that the decoded frames are the ones the tube was cut from.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from online_lvc_pt import scene_sources as src
from online_lvc_pt.ava_tube_strips import select_steps_8

ROOT = src.ROOT
OUT = ROOT / "output/pt_c1_h2_scene"
COLUMNS = OUT / "columns"
V5_CACHE = ROOT / "output/pt_n4_v5/models/n4_v5_packed_cache.npz"
V7 = ROOT / "output/pt_c1_v7_daily"
WIMANS = Path("D:/datasets/wimans_bench")
CHARADES_ZIP = ROOT / "data/charades_sta/Charades_v1_480.zip"
CHARADES_VIDEO = Path("D:/datasets/charades_transitions/video")
CHECK_STEPS, SIZE, WEBP_LOSSLESS, WORKERS = (0, 7), 224, 101, 4
LOCAL_FPS, LOCAL_TICKS, SEEK_GAP = 2.0, 8, 24


def v5_rows() -> list[dict[str, Any]]:
    """Cache rows in cache order, each with the raw tube it came from."""
    bank, arrays = src.load_banks()
    out = []
    with np.load(V5_CACHE) as z:
        mean, std = z["ns_tight_mean"][0], z["ns_tight_std"][0]
        for part in ("tr", "va"):
            tight = z[f"{part}_t"].astype(np.float32) * std + mean
            for i, j in enumerate(src.match_rows(z[f"{part}_tr"], tight, arrays["traj"], arrays["tight_cls"])):
                out.append({"part": part, "i": i, "row": bank[j], "source": bank[j]["source"], "tight": arrays["tight_cls"][j], "traj": arrays["traj"][j]})
    return out


def action_rows() -> list[dict[str, Any]]:
    from scripts.prepare_pt_action_hint_pilot import SOURCES

    raw = {}
    for path in SOURCES.values():
        with np.load(path.with_suffix(".npz")) as z:
            tight, traj = z["tight_cls"], z["traj"]
        raw |= {r["tube_id"]: (tight[k], traj[k]) for k, r in enumerate(src.read_jsonl(path))}
    return [{"part": part, "i": i, "row": r, "source": "charades_transition" if r["dataset"] == "charades_transition" else "action_clip",
             "tight": raw[r["tube_id"]][0], "traj": raw[r["tube_id"]][1]}
            for part, name in (("ex", "extra_train"), ("ho", "holdout")) for i, r in enumerate(src.read_jsonl(V7 / f"{name}.jsonl"))]


def wimans_rows() -> list[dict[str, Any]]:
    with np.load(WIMANS / "wimans_bench_tubes.npz") as z:
        tight, traj = z["tight_cls"], z["traj"]
    return [{"part": "wi", "i": i, "row": r, "source": "wimans", "tight": tight[i], "traj": traj[i]}
            for i, r in enumerate(src.read_jsonl(WIMANS / "wimans_bench_tubes.jsonl"))]


def local_video(row: dict[str, Any], sources: list[dict[str, Any]]) -> Path:
    found = [s["path"] for s in sources if s["domain"] == row["domain"] and s["path"].name == row["video_id"] and s["session_key"] == row["session_key"]]
    if len(found) != 1:
        raise LookupError(f"{row['tube_id']}: {len(found)} videos")
    return found[0]


def decode_spec(t: dict[str, Any], sources: list[dict[str, Any]]) -> dict[str, Any]:
    r, kind = t["row"], t["source"]
    if kind in ("charades", "charades_transition"):
        path = CHARADES_VIDEO / r["video_id"]
    elif kind == "action_clip":
        path = Path("D:/datasets") / r["dataset"] / r["video_id"]
    elif kind == "wimans":
        path = WIMANS / "video" / f"{r['video_id']}.mp4"
    else:
        path = local_video(r, sources)
    return {"kind": kind, "path": str(path), **{k: r[k] for k in ("start_sec", "end_sec", "run_steps") if k in r}}


def plan() -> None:
    from scripts.extract_pt_n4_v2_leakfree_tubes import (
        discover_n4_v2_leakfree_sources,
    )

    tubes = [*v5_rows(), *action_rows(), *wimans_rows()]
    sources, meva = discover_n4_v2_leakfree_sources(), src.meva_plan()
    frames = src.meva_frame_features(meva[t["row"]["tube_id"]]["video_id"] for t in tubes if t["source"] == "meva")
    index, scene, have = [], np.zeros((len(tubes), src.STEPS, 1024), dtype=np.float16), []
    for n, t in enumerate(tubes):
        tube_id, item = t["row"]["tube_id"], {"part": t["part"], "i": t["i"], "source": t["source"]}
        known = None
        if t["source"] == "ava":
            known = src.ava_scene(t["row"]["video_id"], t["row"]["person_id"], t["tight"])
            if known is None:
                raise LookupError(f"{tube_id}: no whole-frame feature")
        elif t["source"] == "meva":
            known = src.scene_at(meva[tube_id]["frames"], frames.get(meva[tube_id]["video_id"], {}))
            item["meva"] = meva[tube_id]
        else:
            item["decode"] = decode_spec(t, sources)
        item |= {"n": n, "tube_id": tube_id, "video": t["row"]["video_id"], "status": "known" if known is not None else ("download" if t["source"] == "meva" else "decode")}
        have.append(known is not None)
        if known is not None:
            scene[n] = known
        index.append(item)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "known.npz", scene=scene[np.array(have)], n=np.flatnonzero(have), traj=np.stack([t["traj"] for t in tubes]),
             check=np.stack([t["tight"][list(CHECK_STEPS)] for t in tubes]).astype(np.float16))
    (OUT / "index.jsonl").write_text("".join(json.dumps(x) + "\n" for x in index), encoding="utf-8", newline="\n")
    print(json.dumps({"tubes": len(tubes), "by_part": Counter(x["part"] for x in index),
                      "by_source_status": {f"{a}/{b}": c for (a, b), c in Counter((x["source"], x["status"]) for x in index).items()}}, indent=1))


def unzip_charades(index: list[dict[str, Any]]) -> None:
    import zipfile

    need = {Path(x["decode"]["path"]).name for x in index if x.get("decode", {}).get("kind") == "charades"}
    need = {n for n in need if not (CHARADES_VIDEO / n).is_file()}
    if need:
        with zipfile.ZipFile(CHARADES_ZIP) as z:
            for name in z.namelist():
                if Path(name).name in need:
                    (CHARADES_VIDEO / Path(name).name).write_bytes(z.read(name))


def frames_at(path: str, ids: list[int]) -> list[np.ndarray]:
    """Frames by index, read like the v3 Charades extractor: seek on long jumps, else step forward."""
    import cv2

    cap, out, cursor = cv2.VideoCapture(path), [], -1
    for fid in ids:
        if cursor < 0 or fid - cursor > SEEK_GAP:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        else:
            for _ in range(fid - cursor - 1):
                cap.grab()
        if fid != cursor:
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"{path}: cannot read frame {fid}")
            cursor, last = fid, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out.append(last)
    cap.release()
    return out


def local_frames(path: str, start: float, end: float) -> list[np.ndarray]:
    """The extractor read the file in order and kept every k-th frame; a tube is 8 ticks in a row (a lost tick shifts some steps by one)."""
    import cv2

    cap = cv2.VideoCapture(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    step = max(1, round(fps / LOCAL_FPS))
    first, last = round(start * fps / step), round((end - 1.0 / LOCAL_FPS) * fps / step)
    want = [int(t) * step for t in np.linspace(first, last, LOCAL_TICKS).round()]
    got, i = {}, 0
    while i <= want[-1] and cap.grab():
        if i in want:
            got[i] = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    return [got[w] for w in want]


def tube_frames(d: dict[str, Any]) -> list[np.ndarray]:
    if d["kind"] == "local":
        return local_frames(d["path"], d["start_sec"], d["end_sec"])
    if d["kind"] == "wimans":
        from scripts.build_pt_wimans_bench import read_frames

        four = list(read_frames(Path(d["path"])))
        return four + [four[-1]] * (src.STEPS - len(four))
    if d["kind"] == "charades":
        import cv2

        cap = cv2.VideoCapture(d["path"])
        fps, total = float(cap.get(cv2.CAP_PROP_FPS) or 24.0), int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        lo = max(0, min(total - 1, round(d["start_sec"] * fps)))
        hi = max(lo + 1, min(total - 1, round(d["end_sec"] * fps)))
        return frames_at(d["path"], [int(x) for x in np.linspace(lo, hi, src.STEPS)])
    if d["kind"] == "charades_transition":
        from scripts.extract_pt_charades_transitions import read_steps

        frames = read_steps(Path(d["path"]), d["start_sec"], d["end_sec"])
    else:
        from scripts.extract_pt_action_clip_tubes import read_clip

        frames, _ = read_clip(Path(d["path"]))
    first, last = d["run_steps"]
    return [frames[first + k] for k in select_steps_8(list(range(last - first + 1)))]


def clip_view(rgb: np.ndarray) -> np.ndarray:
    """What CLIP sees of one image, as uint8 (the same resize and centre crop as `preprocess_frames`)."""
    from online_lvc_pt.infra.clip_encoder import CLIP_MEAN, CLIP_STD, preprocess_frames

    x = preprocess_frames(rgb[None], device="cpu")[0].permute(1, 2, 0).numpy()
    return ((x * CLIP_STD + CLIP_MEAN) * 255.0).round().clip(0, 255).astype(np.uint8)


def tight_crop(rgb: np.ndarray, step: np.ndarray) -> np.ndarray:
    from online_lvc_pt.meva_crops import DEFAULT_PAD_RATIO, square_padded_box

    h, w = rgb.shape[:2]
    cx, cy, bw, bh = (float(v) for v in step[:4])
    x1, y1, x2, y2 = square_padded_box([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], w, h, DEFAULT_PAD_RATIO)
    return rgb[y1:y2, x1:x2]


def decode_one(job: tuple[dict[str, Any], np.ndarray]) -> str:
    import cv2
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    item, traj = job
    try:
        frames = tube_frames(item["decode"])
        column = np.concatenate([clip_view(f) for f in frames] + [clip_view(tight_crop(frames[k], traj[k])) for k in CHECK_STEPS])
    except (ValueError, KeyError, IndexError, cv2.error) as exc:
        return f"{item['tube_id']}: {type(exc).__name__} {exc}"
    options = [cv2.IMWRITE_WEBP_QUALITY, WEBP_LOSSLESS]
    ok, buf = cv2.imencode(".webp", cv2.cvtColor(column, cv2.COLOR_RGB2BGR), options)
    if not ok:
        return f"{item['tube_id']}: cannot encode"
    tmp = COLUMNS / f"{item['n']}.tmp"
    tmp.write_bytes(buf.tobytes())
    tmp.replace(COLUMNS / f"{item['n']}.webp")
    return ""


def decode(limit: int) -> None:
    COLUMNS.mkdir(parents=True, exist_ok=True)
    index = src.read_jsonl(OUT / "index.jsonl")
    unzip_charades(index)
    with np.load(OUT / "known.npz") as z:
        traj = z["traj"]
    todo = [(x, traj[x["n"]]) for x in index if x["status"] == "decode" and not (COLUMNS / f"{x['n']}.webp").is_file()]
    if limit:
        by_kind = defaultdict(list)
        for t in todo:
            by_kind[t[0]["decode"]["kind"]].append(t)
        todo = [t for ts in by_kind.values() for t in ts[:limit]]
    print(f"{len(todo)} tubes to decode", flush=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        for k, problem in enumerate(pool.map(decode_one, todo, chunksize=4), 1):
            if problem:
                print("FAILED", problem, flush=True)
            if k % 250 == 0:
                print(f"{k}/{len(todo)}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--decode", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="tubes per kind, for a quick look")
    args = ap.parse_args()
    if args.plan:
        plan()
    else:
        decode(args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
