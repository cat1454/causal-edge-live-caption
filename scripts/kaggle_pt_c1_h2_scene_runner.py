"""Kaggle 2x T4: CLIP-L/14 whole-frame features of the decoded C1 tubes (hypothesis H2). No captions, no training.

Also re-encodes the tight crop of steps 0 and 7 of every tube; their cosine with the stored tube feature proves the frames.
MEVA videos without stored features are read from the public MEVA bucket.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

MODULE = "scripts.kaggle_pt_c1_h2_scene_runner"
TRANSFORMERS = "transformers==5.2.0"
S3 = "https://mevadata-public-01.s3.amazonaws.com"
DATA = "output/pt_c1_h2_scene"
CODE, OUT = Path("/kaggle/tmp/code"), Path("/kaggle/working/out")
CHECK_STEPS, SIZE, STEPS, TUBES_PER_BATCH, TRIES = (0, 7), 224, 8, 12, 4


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def column_images(path: Path) -> Any:
    """[10, 224, 224, 3] RGB uint8: 8 frames, then 2 tight crops."""
    import cv2
    import numpy as np

    return np.stack(np.split(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB), STEPS + len(CHECK_STEPS)))


def download(key: str, dst: Path) -> None:
    for attempt in range(TRIES):
        try:
            urllib.request.urlretrieve(f"{S3}/{key.lstrip('/')}", dst)
            return
        except OSError as exc:
            log(f"{key}: {type(exc).__name__}, try {attempt + 1}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not download {key}")


def meva_columns(items: list[dict[str, Any]], traj: Any, tmp: Path) -> Any:
    """Yield (item, images) for the tubes of one MEVA video."""
    import cv2
    import numpy as np

    from scripts.build_pt_c1_h2_scene_inputs import clip_view, tight_crop

    video = tmp / f"{items[0]['meva']['video_id']}.avi"
    download(items[0]["meva"]["s3_key"], video)
    need, frames, cap, i = {f for x in items for f in x["meva"]["frames"]}, {}, cv2.VideoCapture(str(video)), 0
    while i <= max(need) and cap.grab():
        if i in need:
            frames[i] = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    video.unlink()
    for x in items:
        own = [frames[f] for f in x["meva"]["frames"]]
        yield x, np.stack([clip_view(f) for f in own] + [clip_view(tight_crop(own[k], traj[x["n"]][k])) for k in CHECK_STEPS])


def run_shard(k: int, n: int, out: Path, device: str) -> None:
    import numpy as np
    import torch

    from online_lvc_pt.infra.clip_encoder import (
        FrozenClipImageEncoder,
        preprocess_frames,
    )

    data = Path(DATA)
    index = [json.loads(ln) for ln in (data / "index.jsonl").read_text(encoding="utf-8").splitlines()]
    with np.load(data / "known.npz") as z:
        traj, check = z["traj"], z["check"]
    dtype = torch.float16 if device == "cuda" else torch.float32
    clip = FrozenClipImageEncoder.from_pretrained(device=device, dtype=dtype, verify=True)
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in index:
        if x["status"] == "download" or x.get("probe"):
            by_video[x["meva"]["video_id"]].append(x)
    ids, scene, cosines, t0 = [], [], [], time.monotonic()

    def encode(batch: list[tuple[dict[str, Any], Any]]) -> None:
        with torch.no_grad():
            pixels = preprocess_frames(np.concatenate([im for _, im in batch]), device=device)
            cls = clip.encode(pixels.to(dtype))["cls"].float().cpu().numpy().reshape(len(batch), -1, 1024)
        for (x, _), c in zip(batch, cls, strict=True):
            a, b = c[STEPS:], check[x["n"]].astype(np.float32)
            cosines.append((a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1))
            ids.append(x["n"])
            scene.append(c[:STEPS].astype(np.float16))

    def tubes() -> Any:
        for x in [x for x in index if x["status"] == "decode"][k::n]:
            yield x, column_images(data / "columns" / f"{x['n']}.webp")
        for items in list(by_video.values())[k::n]:
            yield from meva_columns(items, traj, out)

    batch = []
    for done, item in enumerate(tubes(), 1):
        batch.append(item)
        if len(batch) == TUBES_PER_BATCH:
            encode(batch)
            batch = []
        if done % 500 == 0:
            log(f"shard {k}: {done} tubes in {(time.monotonic() - t0) / 60:.1f} min")
    if batch:
        encode(batch)
    np.savez(out / f"scene_{k}.npz", n=np.array(ids), scene=np.stack(scene), cosine=np.stack(cosines))
    log(f"shard {k} done: {len(ids)} tubes, crop cosine median {np.median(np.stack(cosines)):.4f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shard", nargs=2, type=int, metavar=("K", "N"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.shard:
        run_shard(*args.shard, args.out, args.device)
        return 0
    found = [p.parents[2] for p in Path("/kaggle/input").rglob("index.jsonl")]
    if len(found) != 1:
        raise FileNotFoundError(f"expected one package, found {found}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", TRANSFORMERS], check=True)
    shutil.copytree(found[0], CODE, dirs_exist_ok=True)
    columns = CODE / DATA / "columns"
    if (CODE / DATA / "columns.zip").is_file():  # Kaggle unpacks some nested archives by itself
        shutil.unpack_archive(CODE / DATA / "columns.zip", columns)
    log(f"{len(list(columns.rglob('*.webp')))} decoded tubes")
    args.out.mkdir(parents=True, exist_ok=True)
    import torch

    n = max(1, torch.cuda.device_count())
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    procs = [subprocess.Popen([sys.executable, "-m", MODULE, "--shard", str(k), str(n)], cwd=CODE, env={**env, "CUDA_VISIBLE_DEVICES": str(k)}) for k in range(n)]
    codes = [p.wait() for p in procs]
    log(f"exit codes {codes}")
    return int(any(codes))


if __name__ == "__main__":
    raise SystemExit(main())
