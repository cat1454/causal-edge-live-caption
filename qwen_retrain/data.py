import hashlib
import math
import re


def parse_sta(text, split):
    grouped = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            span, caption = line.split('##', 1)
            video, start, end = span.split()
            start, end = float(start), float(end)
        except (ValueError, TypeError) as exc:
            raise ValueError('Invalid STA annotation') from exc
        if not re.fullmatch(r'[A-Za-z0-9_-]+', video) or not caption.strip():
            raise ValueError('Invalid video ID or caption')
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError('Invalid temporal interval')
        key = video, start, end
        row = grouped.setdefault(key, dict(video_id=video, start=start, end=end, captions=[], split=split))
        if caption.strip() not in row['captions']:
            row['captions'].append(caption.strip())
    return list(grouped.values())


def split_records(train, test, seed=2026):
    ids = {r['video_id'] for r in train}
    if ids & {r['video_id'] for r in test}:
        raise ValueError('Official train/test video overlap')
    if len(ids) < 2:
        raise ValueError('Need at least two training videos')
    order = sorted(ids, key=lambda s: hashlib.sha256(f'{seed}:{s}'.encode()).hexdigest())
    validation = set(order[:max(1, round(len(order) * .1))])
    rows = [dict(r, split='validation' if r['video_id'] in validation else 'train') for r in train]
    rows.extend(dict(r, split='test') for r in test)
    return sorted(rows, key=lambda r: (r['split'], r['video_id'], r['start'], r['end']))


def validate_records(rows, videos):
    valid, errors = [], []
    for row in rows:
        info = videos.get(row['video_id'])
        reason = None
        if info is None:
            reason = 'missing_video'
        elif not math.isfinite(info['duration']) or info['duration'] <= 0:
            reason = 'invalid_video_duration'
        elif row['end'] > info['duration']:
            reason = 'end_after_video'
        if reason:
            errors.append(dict(row, reason=reason))
        else:
            valid.append(dict(row, path=info['path']))
    return valid, errors


def frame_indices(times, start, end, count):
    available = [i for i, t in enumerate(times) if start <= t <= end]
    if count <= 0 or not available:
        raise ValueError('No valid frames or invalid frame count')
    return [available[round(i * (len(available) - 1) / max(1, count - 1))] for i in range(count)]


def caption_record(row):
    if row.get('review_status') != 'human_verified' or not row.get('reviewer'):
        raise ValueError('Caption requires human review')
    start, end = float(row['start']), float(row['end'])
    available = float(row['available_at'])
    if not 0 <= start <= available <= end or not math.isfinite(end) or not row['caption'].strip():
        raise ValueError('Invalid reviewed event')
    return dict(row, captions=[row['caption']], split='private_test')
