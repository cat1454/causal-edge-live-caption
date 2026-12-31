import hashlib
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from qwen_v2.protocol import select_distinct, validate_splits
from scratch_caption.common import atomic_json, digest, file_hash, read_json
from scratch_caption.data import Vocabulary, reference_index


def select_pilot(rows):
    validate_splits(rows)
    return dict(train=select_distinct(rows, 'train', 256),
                validation=select_distinct(rows, 'validation', 64))


def training_vocabulary(rows):
    if not rows or any(r['split'] != 'train' for r in rows):
        raise ValueError('Vocabulary requires training data only')
    return Vocabulary.build([c for r in rows for c in r['captions']], min_frequency=1)


def pack_frames(frames):
    if len(frames) != 8 or len({f.size for f in frames}) != 1:
        raise ValueError('Expected eight frames of consistent size')
    width, height = frames[0].size
    scale = min(224 / width, 224 / height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    result = []
    for frame in frames:
        canvas = Image.new('RGB', (224, 224))
        image = frame.convert('RGB').resize(size, Image.Resampling.BILINEAR)
        canvas.paste(image, ((224 - size[0]) // 2, (224 - size[1]) // 2))
        result.append(np.asarray(canvas))
    return np.stack(result), dict(content_size=list(size), canvas=[224, 224],
        source_size=[width, height], letterbox='black', aspect_preserved=True)


def prepare(project, output):
    project, output = Path(project), Path(output)
    data_root = output / 'data'
    manifest_path = data_root / 'manifest.json'
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if digest({k: v for k, v in manifest.items() if k != 'fingerprint'}) != manifest['fingerprint']:
            raise ValueError('Sealed manifest changed')
        return manifest
    source = project / 'output/qwen_scratch_corrected_002/local_results/phases/train_A/selection.json'
    probe = project / 'output/qwen_scratch_corrected_002/A_vs_P_probe_001/selection.json'
    training = read_json(source)['training']
    validation = read_json(probe)['rows']
    chosen = select_pilot(training + validation)
    vocab = training_vocabulary(training)
    data_root.mkdir(parents=True, exist_ok=True)
    atomic_json(data_root / 'vocabulary.json', dict(words=vocab.words, fit_split='train',
        fit_intervals=len(training), min_frequency=1))
    rows = chosen['train'] + chosen['validation']
    archive_path = project / 'data/charades_sta/Charades_v1_480.zip'
    videos = data_root / 'videos'; videos.mkdir(exist_ok=True)
    cache = data_root / 'pixels'; cache.mkdir(exist_ok=True)
    from qwen_parallel.video_frames import raw_clip
    records = []
    with zipfile.ZipFile(archive_path) as archive:
        members = {Path(n).stem: n for n in archive.namelist() if n.endswith('.mp4')}
        for i, row in enumerate(rows):
            row = dict(row)
            key = digest({k: row[k] for k in ['video_id', 'start', 'end']})[:20]
            video = videos / f'{row["video_id"]}.mp4'
            if not video.exists():
                temp = video.with_suffix('.writing')
                with archive.open(members[row['video_id']]) as src, temp.open('wb') as dst:
                    import shutil
                    shutil.copyfileobj(src, dst)
                temp.replace(video)
            row['path'] = str(video.resolve())
            frames, times = raw_clip(row)
            pixels, audit = pack_frames(frames)
            target = cache / f'{key}.npz'
            temp = target.with_suffix('.writing')
            with temp.open('wb') as stream:
                np.savez_compressed(stream, pixels=pixels)
            temp.replace(target)
            records.append(dict(row, cache=str(target.relative_to(data_root)),
                cache_sha256=file_hash(target), video_sha256=file_hash(video),
                frame_sha256=[hashlib.sha256(f.tobytes()).hexdigest() for f in frames],
                timestamps=times, preprocessing=audit))
            atomic_json(output / 'preparation_progress.json', dict(done=i + 1, count=len(rows)))
            if (i + 1) % 16 == 0:
                print('PREPARED', i + 1, '/', len(rows), flush=True)
    manifest = dict(format='scratch-charades-003', role='gated pilot, not full benchmark',
        initialization='random', frames=8, pixels_per_frame=224**2,
        vocabulary_sha256=file_hash(data_root / 'vocabulary.json'),
        source_selection_sha256=file_hash(source), validation_selection_sha256=file_hash(probe),
        training_vocabulary_intervals=len(training), train_count=256, validation_count=64,
        records=records)
    manifest['fingerprint'] = digest(manifest)
    atomic_json(manifest_path, manifest)
    return manifest


class Dataset:
    def __init__(self, data_root, records, vocab, seed=17, config=None):
        self.root, self.records, self.vocab, self.seed = Path(data_root), records, vocab, seed
        self.config = config
        self.cache = {}

    def pixels(self, index):
        if index not in self.cache:
            row = self.records[index]
            path = self.root / row['cache']
            if file_hash(path) != row['cache_sha256']:
                raise ValueError('Pixel cache checksum mismatch')
            with np.load(path, allow_pickle=False) as z:
                pixels = z['pixels'].copy()
            if pixels.shape != (8, 224, 224, 3) or pixels.dtype != np.uint8:
                raise ValueError('Unexpected pixel cache')
            self.cache[index] = torch.from_numpy(pixels).permute(0, 3, 1, 2)
        return self.cache[index].float().div(127.5).sub(1)

    def batch(self, indices, epoch=0, fixed_caption=False, augment=None):
        tokens = []
        for i in indices:
            r = self.records[i]
            ref = 0 if fixed_caption else reference_index(r['video_id'], epoch, self.seed, len(r['captions']))
            tokens.append(torch.tensor(self.vocab.encode(r['captions'][ref], 32)))
        return torch.stack([self.pixels(i) for i in indices]), torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True)

    def order(self, epoch):
        order = list(range(len(self.records)))
        random.Random(self.seed + epoch).shuffle(order)
        return order
