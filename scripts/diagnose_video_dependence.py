"""Frozen, bounded visual-path diagnosis. Never update checkpoint weights or source ledgers."""
import collections
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from scratch_caption.common import atomic_json,digest,file_hash,file_lock,read_json
from scratch_caption.config import Config
from scratch_caption.data import Vocabulary
from scratch_charades.data import Dataset
from scratch_charades.evaluation import normalized,other_video_indices
from scratch_charades.model import build_s2vt
from scratch_charades.runner import PROJECT,code_hash,local_budget
from qwen_v2.protocol import select_distinct


@contextmanager
def batch_statistics(model):
    modes={m:m.training for m in model.modules()}
    momenta={m:m.momentum for m in model.modules() if isinstance(m,nn.BatchNorm2d)}
    buffers={k:v.clone() for k,v in model.named_buffers()}
    try:
        model.eval()
        for m in momenta:m.train();m.momentum=0.
        yield
    finally:
        with torch.no_grad():
            for k,v in model.named_buffers():v.copy_(buffers[k])
        for m,value in momenta.items():m.momentum=value
        for m,value in modes.items():m.training=value


def feature_forward(model,features,tokens):
    state=model.start(features);out=[]
    for token in tokens.unbind(1):
        scores,state=model.step(token,state,features);out.append(scores)
    return torch.stack(out,1)


def feature_generate(model,features,max_tokens=32):
    state=model.start(features);token=torch.ones(len(features),dtype=torch.long,device=features.device)
    finished=torch.zeros_like(token,dtype=torch.bool);generated=[]
    for _ in range(max_tokens):
        scores,state=model.step(token,state,features);scores[:,:2]=-torch.inf
        token=scores.argmax(-1);token=torch.where(finished,torch.zeros_like(token),token)
        generated.append(token);finished|=token.eq(2)
        if bool(finished.all()):break
    return torch.stack(generated,1)


def flat_state(state):return torch.cat([value for pair in state for value in pair],-1)


def relative_difference(a,b):
    return float((a-b).square().mean().sqrt()/a.square().mean().sqrt().clamp_min(1e-12))


def spread(features):
    means=features.mean(1)
    return dict(feature_rms=float(features.square().mean().sqrt()),
        between_video_rms=float((means-means.mean(0)).square().mean().sqrt()),
        within_video_rms=float((features-means[:,None]).square().mean().sqrt()))


def trace(model,features,other,tokens):
    a,b=model.start(features),model.start(other)
    state=[relative_difference(flat_state(a),flat_state(b))];probability=[];counts=[]
    for i,token in enumerate(tokens.unbind(1)):
        x,a=model.step(token,a,features);y,b=model.step(token,b,other)
        valid=(tokens[:,i]!=0)&(tokens[:,i]!=2);counts.append(int(valid.sum()))
        probability.append(float((x.softmax(-1)-y.softmax(-1)).abs().sum(-1)[valid].mean()) if bool(valid.any()) else None)
        state.append(relative_difference(flat_state(a)[valid],flat_state(b)[valid]) if bool(valid.any()) else None)
    return dict(state_relative_rms=state,probability_l1=probability,
        valid_sequences=counts,
        prefix='identical ground-truth tokens for both videos; includes BOS')


def feature_scores(model,features,tokens,vocab,rows):
    mapping=other_video_indices(rows);other=features[mapping]
    predictions=[];scores={}
    for condition,f in [('real',features),('other',other),('zero_features',torch.zeros_like(features))]:
        logits=feature_forward(model,f,tokens[:,:-1]);target=tokens[:,1:]
        losses=F.cross_entropy(logits.transpose(1,2),target,ignore_index=0,reduction='none')
        nll=losses.sum(1)/(target!=0).sum(1)
        generated=[vocab.decode(x) for x in feature_generate(model,f).cpu().tolist()]
        scores[condition]=dict(mean_clip_nll=float(nll.mean()),token_weighted_nll=float(losses.sum()/(target!=0).sum()),
            nll=nll.cpu().tolist(),unique=len(set(generated)),
            exact=sum(normalized(c) in {normalized(x) for x in r['captions']} for c,r in zip(generated,rows)))
        predictions.append(generated)
    records=[dict(video_id=r['video_id'],references=r['captions'],real=predictions[0][i],
        other=predictions[1][i],zero_features=predictions[2][i]) for i,r in enumerate(rows)]
    return dict(scores=scores,predictions=records,feature_spread=spread(features),
        changed_on_other=sum(a!=b for a,b in zip(predictions[0],predictions[1])),
        changed_on_zero=sum(a!=b for a,b in zip(predictions[0],predictions[2])),
        trace=trace(model,features,other,tokens[:,:-1]))


def source_snapshot():
    result={}
    for study,phase,checkpoint in [('004','overfit32_S','qualified.pt'),('005','pilot_S','last.pt'),('006','pilot_S','last.pt')]:
        base=PROJECT/f'output/scratch_charades_{study}'
        for relative in ['data/manifest.json','data/vocabulary.json','gpu_budget.json',
            f'phases/{phase}/{checkpoint}',f'phases/{phase}/identity.json',f'phases/{phase}/status.json']:
            p=base/relative
            if p.exists():result[str(p)]=file_hash(p)
    return result


def load_source(study,phase,checkpoint):
    root=PROJECT/f'output/scratch_charades_{study}';folder=root/'phases'/phase
    cp=folder/checkpoint;expected=read_json(cp.with_suffix('.sha256.json'))['sha256']
    if file_hash(cp)!=expected:raise ValueError('Source checkpoint checksum mismatch')
    state=torch.load(cp,map_location='cpu',weights_only=checkpoint=='qualified.pt')
    identity=read_json(folder/'identity.json')
    if state['identity']!=identity or identity['code']!=code_hash():raise ValueError('Foreign source identity')
    return state,identity,expected


def encode(model,dataset,budget):
    features=[]
    for i in range(0,len(dataset.records),4):
        budget.check(15)
        video,_=dataset.batch(list(range(i,min(i+4,len(dataset.records)))),fixed_caption=True)
        features.append(model.encoder(video.cuda()).detach())
    return torch.cat(features)


def main():
    torch.set_num_threads(4)
    output=PROJECT/'output/scratch_charades_007_diagnosis';output.mkdir(exist_ok=True)
    before=source_snapshot();atomic_json(output/'source_hashes_before.json',before)
    source=PROJECT/'output/scratch_charades_006';manifest=read_json(source/'data/manifest.json')
    rows=dict(train32=select_distinct(manifest['records'],'train',32),
        validation32=[r for r in manifest['records'] if r['split']=='validation'][:32])
    atomic_json(output/'selection.json',dict(rows=rows,scope='frozen diagnostic; not a new validation gate'))
    vocab=Vocabulary(read_json(source/'data/vocabulary.json')['words']);results={}
    with file_lock(PROJECT/'.cache/gpu-job.lock'),local_budget(output,'evaluate','frozen_visual_path',300) as budget:
        for study,phase,cp in [('006','pilot_S','last.pt'),('005','pilot_S','last.pt'),('004','overfit32_S','qualified.pt'),('random',None,None)]:
            budget.check(30)
            if study!='random':state,identity,checksum=load_source(study,phase,cp)
            else:identity=read_json(source/'phases/pilot_S/identity.json');state=None;checksum=None
            cfg=Config(**identity['config']);model=build_s2vt(len(vocab.words),cfg).cuda();model.eval()
            initial={k:p.detach().cpu().clone() for k,p in model.named_parameters()}
            if state:model.load_state_dict(state['model'],strict=True)
            parameter_delta={}
            for group in ['encoder','visual_projection','visual_lstm','language_lstm','embedding','output']:
                pairs=[(p.detach().cpu(),initial[k]) for k,p in model.named_parameters() if k.split('.')[0]==group]
                parameter_delta[group]=float(torch.stack([(a-b).square().sum() for a,b in pairs]).sum().sqrt()/torch.stack([b.square().sum() for a,b in pairs]).sum().sqrt().clamp_min(1e-12))
            result=dict(checkpoint_sha256=checksum,step=state['step'] if state else 0,parameter_relative_l2_from_seed17=parameter_delta)
            with torch.inference_mode():
                for split,records in rows.items():
                    dataset=Dataset(source/'data',records,vocab,config=cfg)
                    _,tokens=dataset.batch(list(range(len(records))),fixed_caption=True);tokens=tokens.cuda()
                    features=encode(model,dataset,budget)
                    # Check cached-feature replay against the actual native implementation.
                    video,_=dataset.batch([0],fixed_caption=True);video=video.cuda()
                    native=model(video,tokens[:1,:-1]);replay=feature_forward(model,features[:1],tokens[:1,:-1])
                    error=float((native-replay).abs().max())
                    if error>1e-3:raise ValueError('Cached replay differs from native implementation')
                    result[split]=feature_scores(model,features,tokens,vocab,records)
                    result[split]['native_replay_max_error']=error
                    if study in ['006','004']:
                        with batch_statistics(model):bn_features=encode(model,dataset,budget)
                        result[split]['batchnorm_batch_statistics']=feature_scores(model,bn_features,tokens,vocab,records)
                    atomic_json(output/f'{study}.json',result)
            results[study]=result
            print('DIAGNOSED',study,{s:{'unique':result[s]['scores']['real']['unique'],
                'real_nll':result[s]['scores']['real']['mean_clip_nll'],
                'other_nll':result[s]['scores']['other']['mean_clip_nll']} for s in rows},flush=True)
            del model,state,initial;torch.cuda.empty_cache()
        atomic_json(output/'results.json',dict(models=results,weights_updated=False,trained_updates=0,
            core_code_hash=code_hash(),scope='32 TRAIN + first 32 of existing validation; different from full 64-case choice test',
            bn_caveat='Batch statistics are a counterfactual diagnostic; they depend on other examples, not deployment metrics.',
            gpu_seconds=budget.elapsed))
    after=source_snapshot()
    if before!=after:raise ValueError('Source checkpoint, data or ledger changed')
    atomic_json(output/'preservation_audit.json',dict(source_files_unchanged=True,hashes=after,core_code_hash=code_hash()))


if __name__=='__main__':main()
