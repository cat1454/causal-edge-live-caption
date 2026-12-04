"""Reparse saved raw text; never fabricate or alter recorded inference timings."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from ai_bench.vlm import parse_lines

directory = root / 'results/qwen3vl_2b_bf16_w448'
for filename in ['predictions.jsonl', 'replay.jsonl']:
    path = directory / filename
    if not path.exists():
        continue
    original = path.with_name('before_separator_normalization_' + path.name)
    if not original.exists():
        original.write_bytes(path.read_bytes())
    records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    for row in records:
        parsed = parse_lines(row['text'])
        row['missing_ids_strict_pipe_protocol'] = row['missing_ids']
        row['captions'] = parsed
        row['missing_ids'] = sorted(set(row['requested_ids']) - set(parsed))
        row['extra_ids'] = sorted(set(parsed) - set(row['requested_ids']))
        normalized = re.sub(r'</(?:Response|Standby|Silence)>', '\n', row['text'])
        counts = Counter(re.findall(r'(?:^|\n)[ \t]*(P\d+)[ \t]*[|:]', normalized))
        row['duplicate_ids'] = sorted(key for key, count in counts.items() if count > 1)
        row['complete_id_coverage'] = not row['missing_ids'] and not row['extra_ids'] and not row['duplicate_ids']
        row['colon_separator_used'] = bool(re.search(r'(?:^|\n)[ \t]*P\d+[ \t]*:', normalized))
        row['abstaining_id_count'] = sum(action.lower().strip(' .') == 'action unclear' for action in parsed.values())
        row['per_person_line_timestamps_missing'] = sorted(set(parsed) - set(row['per_person_line_sec']))
        row['postprocessing_note'] = 'Accept pipe or colon; original raw text/timings retained. Missing line timestamps remain missing.'
    path.write_text(''.join(json.dumps(row) + '\n' for row in records), encoding='utf-8')
    if filename == 'predictions.jsonl':
        summary_path = directory / 'summary.json'
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        for count, group in summary['by_people_count'].items():
            selected = [r for r in records if r['people_count'] == int(count)]
            group['complete_id_responses'] = sum(r['complete_id_coverage'] for r in selected)
            group['complete_responses_within_2sec'] = sum(r['complete_id_coverage'] and r['full_response_sec'] <= 2 for r in selected)
            group['abstaining_id_count'] = sum(r['abstaining_id_count'] for r in selected)
            group['requested_id_count'] = sum(len(r['requested_ids']) for r in selected)
        summary['postprocessing_note'] = 'Colon is accepted as an ID separator; recorded timings unchanged.'
        summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    else:
        summary_path = directory / 'replay_summary.json'
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        summary['requests_with_missing_ids'] = sum(not r['complete_id_coverage'] for r in records)
        summary['complete_requests_within_2sec'] = sum(r['complete_id_coverage'] and bool(r['requested_ids']) and
                                                     r['frame_to_full_caption_sec'] <= 2 for r in records)
        summary['per_person_line_timings_complete'] = all(not r['per_person_line_timestamps_missing'] for r in records)
        summary['postprocessing_note'] = 'Colon is accepted as an ID separator; original drop/clock/timing records unchanged.'
        summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
print('Normalized observed ID separators without changing inference timing')
