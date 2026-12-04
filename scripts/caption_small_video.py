"""Frozen small-caption CLI for full clips or already-cropped person videos."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from scratch_caption.common import atomic_json,digest,file_hash,file_lock,read_json
from scratch_caption.config import Config
from scratch_caption.data import Vocabulary
from scratch_charades.data import pack_frames
from scratch_charades.model import build_s2vt
from scratch_charades.runner import PROJECT,code_hash,local_budget


def require_gate(status,diagnostic):
    if not status.get('passed') and not diagnostic:
        raise RuntimeError('Pilot has not passed its grounding gate; use --diagnostic only for explicit research inspection')


def validate_clip(row,base):
    row=dict(row)
    start,end=float(row['start']),float(row['end'])
    if not math.isfinite(start) or not math.isfinite(end) or not 0<=start<end:
        raise ValueError('Invalid clip interval')
    p=Path(row['path'])
    if not p.is_absolute():p=Path(base)/p
    p=p.resolve()
    if not p.is_file():raise FileNotFoundError(p)
    return dict(row,path=str(p),start=start,end=end)


@torch.inference_mode()
def predict_pixels(model,vocab,pixels,device):
    if pixels.shape!=(8,224,224,3) or pixels.dtype!=np.uint8:
        raise ValueError('Expected eight uint8 RGB letterboxed frames')
    video=torch.from_numpy(pixels.copy()).permute(0,3,1,2).float().div_(127.5).sub_(1.).unsqueeze(0).to(device)
    model.eval().requires_grad_(False)
    output=model.generate(video,max_tokens=32)
    return vocab.decode(output[0].cpu().tolist())


def load_model(root,arm,diagnostic,device):
    phase=root/'phases'/('pilot_'+arm)
    status=read_json(phase/'status.json');require_gate(status,diagnostic)
    checkpoint=phase/('model.pt' if (phase/'model.pt').exists() else 'last.pt');checksum=file_hash(checkpoint)
    if checksum!=read_json(checkpoint.with_suffix('.sha256.json'))['sha256']:
        raise ValueError('Checkpoint checksum mismatch')
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    identity=read_json(phase/'identity.json')
    manifest=read_json(root/'data/manifest.json')
    if digest({k:v for k,v in manifest.items() if k!='fingerprint'})!=manifest['fingerprint']:
        raise ValueError('Training manifest changed')
    if file_hash(root/'data/vocabulary.json')!=manifest['vocabulary_sha256']:
        raise ValueError('Vocabulary changed')
    if state.get('format') not in ['scratch-charades-checkpoint-v1','scratch-charades-inference-v1'] or state['identity']!=identity \
        or identity['phase']!='pilot' or identity['arm']!=arm or identity['initialization']!='random' \
        or identity['study']!=root.name or state['step']!=status['step'] \
        or identity['code']!=code_hash() or identity['data']!=manifest['fingerprint']:
        raise ValueError('Foreign checkpoint identity')
    cfg=Config(**identity['config']);vocab=Vocabulary(read_json(root/'data/vocabulary.json')['words'])
    model=build_s2vt(len(vocab.words),cfg,identity['seed'],temporal=arm=='S_temporal')
    model.load_state_dict(state['model'],strict=True)
    model.eval().requires_grad_(False).to(device)
    metadata=dict(checkpoint_sha256=checksum,step=state['step'],identity=identity,
        diagnostic_only=bool(diagnostic),automatic_gate_passed=bool(status['passed']),fine_tuning=False,
        inference_script_sha256=file_hash(__file__),
        human_action_review=status.get('human_action_review','pending'))
    return model,vocab,metadata


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--study-root',default='output/scratch_charades_005')
    parser.add_argument('--arm',choices=['S','S_temporal'],default='S')
    parser.add_argument('--input',required=True,help='JSONL: video_id,path,start,end, optional camera_id/track_id/source_start/source_end')
    parser.add_argument('--output',required=True)
    parser.add_argument('--diagnostic',action='store_true')
    args=parser.parse_args()
    root=Path(args.study_root).resolve();source=Path(args.input).resolve();destination=Path(args.output).resolve()
    if destination.exists():raise FileExistsError('Choose a new output file to preserve existing results')
    rows=[validate_clip(json.loads(line),source.parent) for line in source.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows:raise ValueError('No clips provided')
    if any(Path(row['path'])==destination for row in rows):raise ValueError('Output would overwrite input video')
    from qwen_parallel.video_frames import raw_clip
    torch.set_num_threads(4)
    results=[];metadata={}
    with file_lock(PROJECT/'.cache/gpu-job.lock'),local_budget(root,'evaluate','small_clip_inference',300) as budget:
        try:
            model,vocab,metadata=load_model(root,args.arm,args.diagnostic,'cuda')
            for row in rows:
                budget.check(10)
                frames,times=raw_clip(row);pixels,audit=pack_frames(frames)
                caption=predict_pixels(model,vocab,pixels,'cuda')
                results.append(dict(video_id=row['video_id'],start=row['start'],end=row['end'],caption=caption,
                    timestamps=times,frame_sha256=[hashlib.sha256(f.tobytes()).hexdigest() for f in frames],
                    preprocessing=audit,**{k:row[k] for k in ['camera_id','track_id','source_start','source_end'] if k in row}))
                print(row['video_id'],caption,flush=True)
        finally:
            atomic_json(destination,dict(complete=len(results)==len(rows),provenance=metadata,
                input_sha256=file_hash(source),count=len(results),expected=len(rows),results=results))


if __name__=='__main__':main()
