"""Caption CE plus a length-normalized true/wrong-video margin, with shared dropout."""
import csv
import re
from pathlib import Path

import torch
from torch.nn import functional as F

from scratch_caption.common import capture_rng,restore_rng,atomic_json,digest,file_hash,read_json
from scripts.diagnose_video_dependence import feature_forward


def ranking_penalty(positive_nll,negative_nll,margin):
    return F.relu(margin+positive_nll-negative_nll).mean()


def paired_objective(positive,negative,target,weight=.5,margin=.2,ce_scale=1.,rank_scale=1.):
    counts=(target!=0).sum(1)
    if bool((counts==0).any()):raise ValueError('Empty caption in pair loss')
    pos=F.cross_entropy(positive.transpose(1,2),target,ignore_index=0,reduction='none')
    neg=F.cross_entropy(negative.transpose(1,2),target,ignore_index=0,reduction='none')
    pos_nll=pos.sum(1)/counts;neg_nll=neg.sum(1)/counts
    ce=F.cross_entropy(positive.reshape(-1,positive.shape[-1]),target.reshape(-1),ignore_index=0)
    ranking=ranking_penalty(pos_nll,neg_nll,margin)
    return ce_scale*ce+weight*rank_scale*ranking,dict(ce=ce.detach(),ranking=ranking.detach(),
        true_nll=pos_nll.detach().mean(),wrong_nll=neg_nll.detach().mean())


def paired_decode(model,positive,negative,tokens):
    before=capture_rng();a=feature_forward(model,positive,tokens);after=capture_rng()
    try:
        restore_rng(before);b=feature_forward(model,negative,tokens)
    finally:restore_rng(after)
    return a,b


PATTERNS={
 'hold':r'\bhold(?:ing|s)?\b|\bgrasp',
 'place':r'\bput(?:s|ting)?\b|\bputs? away\b',
 'retrieve':r'\btak(?:e|es|ing|en)\b|\btook\b|\bgrab|\breach',
 'throw':r'\bthrow|\btoss', 'tidy':r'\btidy|\btidi|\bsweep|\bdust',
 'wash':r'\bwash|\bdry|\bclean', 'open':r'\bopen|\bleaving the door open',
 'close':r'\bclos(?:e|es|ed|ing)\b|\bshut', 'fix':r'\bfix',
 'sit':r'\bsit|\bsat\b', 'stand':r'\bstand|\bstood\b|\bgets up\b|\bget up\b',
 'work':r'\bwork|\bhomework', 'play':r'\bplay|\bcheck.*phone|\buses? a? ?phone',
 'talk':r'\btalk', 'smile_laugh':r'\bsmil|\blaugh',
 'observe':r'\bwatch|\bread|\blook', 'cook':r'\bcook|\bmaking a sandwich',
 'eat':r'\beat|\bbite|\bconsum', 'cuddle':r'\bsnuggl',
 'walk':r'\bwalk|\bleav(?:e|es|ing)\b', 'run':r'\brun',
 'light':r'\bturn.*light|\blight.*(?:on|off)|\bshut.*light',
 'drink':r'\bdrink', 'pour':r'\bpour|\bserve.*water',
 'lie':r'\bly(?:ing)?\b|\blaying|\blie\b', 'wake':r'\bawaken|\bwaking',
 'dress':r'\bdress|\bredress|\bclothes (?:back )?on',
 'undress':r'\bundress|\btak.*off.*(?:shoes|clothes)', 'sneeze':r'\bsneez',
 'photo':r'\btak.*picture',
}


def action_tags(text):return {k for k,p in PATTERNS.items() if re.search(p,text.lower())}


def compatible_negative(pos_tags,neg_tags,pos_classes,neg_classes):
    return bool(pos_tags and neg_tags and pos_classes and neg_classes and not pos_tags&neg_tags and not pos_classes&neg_classes)


def perfect_matching(candidates,seed=17):
    n=len(candidates);assigned={}
    ordered=[sorted(js,key=lambda j:digest([seed,i,j])) for i,js in enumerate(candidates)]
    def assign(i,seen):
        for j in ordered[i]:
            if j in seen:continue
            seen.add(j)
            if j not in assigned or assign(assigned[j],seen):assigned[j]=i;return True
        return False
    for i in sorted(range(n),key=lambda i:(len(candidates[i]),i)):
        if not assign(i,set()):raise ValueError('No balanced matching under the negative exclusions')
    mapping=[None]*n
    for j,i in assigned.items():mapping[i]=j
    return mapping


def prepare_pairs(project,output,records):
    output=Path(output);classes={line.split(' ',1)[0]:line.split(' ',1)[1] for line in (output/'Charades_v1_classes.txt').read_text(encoding='utf-8').splitlines() if line.strip()}
    source=Path(project)/'data/charades_sta/annotations/Charades_v1_train.csv'
    annotation={r['id']:r for r in csv.DictReader(source.open(encoding='utf-8'))}
    info=[]
    for row in records:
        actions=[(z.split()[0],float(z.split()[1]),float(z.split()[2])) for z in annotation[row['video_id']]['actions'].split(';') if z]
        active={c for c,s,e in actions if s<row['end'] and e>row['start']}
        whole={c for c,s,e in actions if s<row['end']+1 and e>row['start']-1}
        positive=set().union(*(action_tags(c) for c in row['captions']))
        negative=set().union(*(action_tags(classes[c]) for c in whole))|set().union(*(action_tags(c) for c in row['captions']))
        if not active or not positive or not negative:raise ValueError('Missing action evidence')
        info.append(dict(video_id=row['video_id'],positive_tags=sorted(positive),negative_context_tags=sorted(negative),
            active_classes=sorted(active),negative_context_classes=sorted(whole),captions=row['captions']))
    candidates=[[j for j,b in enumerate(info) if i!=j and compatible_negative(set(a['positive_tags']),set(b['negative_context_tags']),set(a['active_classes']),set(b['negative_context_classes']))] for i,a in enumerate(info)]
    atomic_json(output/'negative_eligibility.json',dict(rows=info,candidate_counts=[len(c) for c in candidates]))
    mappings=[]
    for round_id in range(4):
        remaining=[[j for j in js if all(m[i]!=j for m in mappings)] for i,js in enumerate(candidates)]
        mappings.append(perfect_matching(remaining,17+round_id))
    plan=dict(format='annotation-excluded-negative-bijections-v1',count=len(records),mappings=mappings,rows=info,
        candidate_counts=[len(c) for c in candidates],csv_sha256=file_hash(source),classes_sha256=file_hash(output/'Charades_v1_classes.txt'),
        review_status='annotation and caption-family exclusion; not human-verified full-video negatives',
        eligibility='positive caption action families disjoint from every annotated family overlapping negative interval +/- 1 second; no shared positive active / negative context action classes',
        caveat='Source annotations may omit compatible simultaneous actions; no claim of perfect semantic negatives.')
    plan['fingerprint']=digest(plan);atomic_json(output/'negative_pairs.json',plan)
    fields=['round','positive_id','positive_caption','negative_id','negative_caption','positive_tags','negative_context_tags']
    with (output/'negative_pair_review.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=fields);w.writeheader()
        for k,m in enumerate(mappings):
            for i,j in enumerate(m):w.writerow(dict(round=k,positive_id=info[i]['video_id'],positive_caption=' / '.join(info[i]['captions']),negative_id=info[j]['video_id'],negative_caption=' / '.join(info[j]['captions']),positive_tags=','.join(info[i]['positive_tags']),negative_context_tags=','.join(info[j]['negative_context_tags'])))
    return plan
