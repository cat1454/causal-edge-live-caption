import hashlib
import json
import math
from pathlib import Path

STUDY_ID='qwen_scratch_corrected_002'
PROTOCOL=dict(version=2,study_id=STUDY_ID,model='Qwen/Qwen3-VL-2B-Instruct',
    revision='89644892e4d85e24eaac8bacfd4f463576704203',initialization='random',fine_tuning=False,
    seed=17,frames=8,pixels_per_frame=50176,preprocessing='qwen-vl-utils-0.0.14-no-double-resize',
    lr=1e-4,weight_decay=.01,clip_norm=1.,warmup_fraction=.05,full_epochs=3,
    max_sequence_tokens=1536,max_new_tokens=64,precision='BF16-parameters-AdamW8bit',
    new_study_max_hours=40,global_total_hours=200,
    overfit=dict(samples=32,updates=400,accumulation=4,exact_fraction=.8),
    pilot=dict(train_samples=256,validation_samples=32,updates=400,accumulation=8))


def validate_splits(rows):
    seen={}
    for r in rows:
        key=(r.get('dataset','charades_sta'),r['video_id'])
        if key in seen and seen[key]!=r['split']:raise ValueError('Video overlap across splits')
        seen[key]=r['split']


def select_distinct(rows,split,count):
    eligible=[r for r in rows if r['split']==split and r.get('dataset','charades_sta')=='charades_sta']
    eligible.sort(key=lambda r:hashlib.sha256(f"17:{r['video_id']}:{r['start']}:{r['end']}".encode()).hexdigest())
    selected=[];ids=set();captions=set()
    for r in eligible:
        caption=r['captions'][0].strip().casefold()
        if r['video_id'] in ids or caption in captions:continue
        ids.add(r['video_id']);captions.add(caption);selected.append(r)
        if len(selected)==count:return selected
    raise ValueError(f'Need {count} distinct {split} videos/captions; found {len(selected)}')


def normalize(s):return ' '.join(s.strip().casefold().split())


def tiny_gate(references,predictions):
    if len(references)!=32 or len(predictions)!=32:return dict(passed=False,reason='32 predictions required')
    exact=sum(normalize(a)==normalize(b) for a,b in zip(references,predictions))/32
    unique=len(set(map(normalize,predictions)))
    return dict(passed=exact>=.8 and unique>=26,exact_fraction=exact,unique_captions=unique)


def pilot_gate(initial_loss,validation_loss,black_loss,predictions):
    finite=all(math.isfinite(v) for v in [initial_loss,validation_loss,black_loss])
    unique=len(set(map(normalize,predictions)))
    return dict(passed=finite and validation_loss<initial_loss*.9 and black_loss-validation_loss>=.005
        and len(predictions)==32 and unique>=8,initial_validation_loss=initial_loss,
        validation_loss=validation_loss,black_validation_loss=black_loss,visual_advantage=black_loss-validation_loss,
        unique_captions=unique,minimum_visual_advantage=.005,minimum_unique_captions=8)


def ledger_seconds(path):
    if not Path(path).exists():return 0.
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    total=0.
    for entry in data['sessions']:
        value=entry['seconds']
        if entry['status']=='running':value=max(value,entry['reserved_seconds'])
        if not math.isfinite(value) or value<0:raise ValueError('Invalid GPU accounting')
        total+=value
    return total


def available_seconds(paths):return max(0.,200*3600-sum(ledger_seconds(p) for p in paths))
