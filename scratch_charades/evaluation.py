import collections
import math
import random

import torch
from torch.nn import functional as F

from scratch_caption.data import tokenize


def normalized(text):
    return ' '.join(tokenize(text))


def other_video_indices(rows):
    if len(rows) < 2 or len({r['video_id'] for r in rows}) != len(rows):
        raise ValueError('Controls require distinct videos')
    order = list(range(len(rows)))
    random.Random(734).shuffle(order)
    result = [None] * len(rows)
    for i, index in enumerate(order):
        result[index] = order[(i + 1) % len(rows)]
    return result


def caption_choices(rows, seed=17):
    rng = random.Random(seed)
    result = []
    for i, row in enumerate(rows):
        correct = normalized(row['captions'][0])
        alternatives = sorted({normalized(r['captions'][0]) for j, r in enumerate(rows)
            if j != i and r['video_id'] != row['video_id'] and normalized(r['captions'][0]) != correct})
        if len(alternatives) < 3:
            raise ValueError('Need four distinct captions')
        # This is an automatic diagnostic. Lexically distinct descriptions can
        # still be semantically compatible; manual review remains necessary.
        distractors = rng.sample(alternatives, 3)
        texts = [row['captions'][0]] + distractors
        correct_index = rng.randrange(4)
        texts[0], texts[correct_index] = texts[correct_index], texts[0]
        result.append(dict(captions=texts, correct=correct_index))
    return result


def grounding_gate(metrics):
    # Operational pilot thresholds, not universal scientific accuracy thresholds.
    n = metrics['count']
    accuracy = metrics['choice_correct'] / n if n else 0
    gain = (metrics['choice_correct'] - metrics['other_choice_correct']) / n if n else 0
    passed = n >= 64 and accuracy >= .5 and gain >= .15 and metrics['unique_captions'] >= 16 \
        and metrics['choice_true_nll'] + .02 < metrics['choice_other_nll'] \
        and metrics['true_minus_other_cider'] > 0
    return dict(passed=bool(passed), choice_accuracy=accuracy, choice_gain=gain,
        thresholds=dict(min_count=64, min_choice_accuracy=.5, min_choice_gain=.15,
            min_unique=16, min_nll_advantage=.02, min_cider_advantage=0),
        human_action_review_required=True)


@torch.inference_mode()
def evaluate(model, dataset, device, max_tokens=32, check=lambda: None, choices=True):
    model.eval()
    rows = dataset.records
    mapping = other_video_indices(rows)
    predictions, contrasts = [], []
    choice_rows = caption_choices(rows) if choices else None
    counters = dict(count=len(rows), choice_correct=0, other_choice_correct=0,
                    choice_true_nll=0., choice_other_nll=0.)
    for i, row in enumerate(rows):
        check()
        video = dataset.pixels(i).unsqueeze(0).to(device)
        other = dataset.pixels(mapping[i]).unsqueeze(0).to(device)
        controls = torch.cat([video, torch.full_like(video, -1.), other])
        generated = model.generate(controls, max_tokens)
        captions = [dataset.vocab.decode(x) for x in generated.cpu().tolist()]
        predictions.append(dict(video_id=row['video_id'], start=row['start'], end=row['end'],
            references=row['captions'], real=captions[0], black=captions[1], other=captions[2],
            other_video_id=rows[mapping[i]]['video_id']))
        if choices:
            choice = choice_rows[i]
            tokens = [torch.tensor(dataset.vocab.encode(c, max_tokens)) for c in choice['captions']]
            tokens = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True).to(device)
            losses = []
            for pixels in [video, other]:
                logits = model(pixels.expand(4, -1, -1, -1, -1), tokens[:, :-1])
                loss = F.cross_entropy(logits.transpose(1, 2), tokens[:, 1:], reduction='none', ignore_index=0)
                loss = loss.sum(1) / (tokens[:, 1:] != 0).sum(1)
                losses.append(loss.cpu().tolist())
            correct = choice['correct']
            counters['choice_correct'] += min(range(4), key=lambda j: losses[0][j]) == correct
            counters['other_choice_correct'] += min(range(4), key=lambda j: losses[1][j]) == correct
            counters['choice_true_nll'] += losses[0][correct] / len(rows)
            counters['choice_other_nll'] += losses[1][correct] / len(rows)
            contrasts.append(dict(video_id=row['video_id'], **choice, true_nll=losses[0], other_nll=losses[1]))
    from stream_caption.caption_metrics import compute_metrics
    references = {i: r['captions'] for i, r in enumerate(rows)}
    scores = {condition: compute_metrics(references, {i: p[condition] for i, p in enumerate(predictions)}, full=False)['scores']['CIDEr']
              for condition in ['real', 'black', 'other']}
    counters.update(unique_captions=len({normalized(r['real']) for r in predictions}),
        changed_on_black=sum(r['real'] != r['black'] for r in predictions),
        changed_on_other=sum(r['real'] != r['other'] for r in predictions),
        exact=sum(normalized(r['real']) in {normalized(c) for c in r['references']} for r in predictions),
        true_minus_other_cider=scores['real'] - scores['other'], cider=scores)
    return dict(metrics=counters, predictions=predictions, caption_choices=contrasts,
                automatic_gate=grounding_gate(counters) if choices else None,
                caveat='Automatic caption-choice and similarity controls are not human action accuracy.')
