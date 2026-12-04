"""Transparent assistant-coded reference coverage on the approved dev probes.

Not a certified semantic accuracy or hallucination measurement. All judgments
are explicit below and are pinned to the exact reference/prediction texts.
"""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / 'review'
names = ['qwen3vl_2b_bf16', 'qwen35_2b_bf16', 'onestreamer_4b_nf4', 'qwen35_08b_bf16']
labels_path = REVIEW / 'person_action_labels.jsonl'
labels = {row['review_key']: row for row in map(json.loads, labels_path.read_text(encoding='utf-8').splitlines())}
assert len(labels) == 24 and all(row['review_status'] == 'human_verified' for row in labels.values())
lock = json.loads((ROOT / 'results/coverage_judgment_inputs.lock.json').read_text(encoding='utf-8'))
def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
assert digest({key: row['reference_caption'] for key, row in labels.items()}) == lock['reference_texts_sha256'], \
    'References changed; review the semantic judgments rather than reusing the old codes.'
integrity = json.loads((REVIEW / 'input_integrity.json').read_text(encoding='utf-8'))
group_for = {row['review_key']: row['exact_input_group'] for row in integrity['records']}

# C: covers the core approved action (location/furniture details may differ).
# P: only a component or coarser motion is covered; not full coverage.
# N: core reference action is not described, or a different motion is described.
# These are coverage judgments, not truth judgments for all extra assertions.
case_suffixes = ['02_s_4p_0058', '02_s_4p_0098', '03_s_4p_1214', '03_s_8p_1214', '03_s_4p_1254']
expected_ids = [[1,4,10,13], [2,8,18,22], [1,3,4,18], [1,3,4,5,6,14,16,18], [1,2,6,10]]
codes = {
 'qwen3vl_2b_bf16': ['NPNC', 'PNNC', 'NPNC', 'NPNNCNCC', 'NPCC'],
 'qwen35_2b_bf16': ['NNCC', 'PNNN', 'NPCC', 'NPCNNNCC', 'NPCC'],
 'onestreamer_4b_nf4': ['NPNN', 'PNNC', 'PPNC', 'PPNNNNNC', 'NNCC'],
 'qwen35_08b_bf16': ['NNCC', 'PCNN', 'NPNN', 'NPNNNNCN', 'NPCC'],
}
reasons = {
 '02_s_4p_0058:P1': 'Reference is action unclear; a specific posture/object action is not the requested abstention.',
 '02_s_4p_0058:P4': 'Item handling at sink is the target; standing misses manipulation. A named box/tool adds unverified detail.',
 '02_s_4p_0058:P10': 'Standing is the reference posture; holding an object alone does not describe it.',
 '02_s_4p_0058:P13': 'Standing is the reference posture; a phone claim alone does not describe it.',
 '02_s_4p_0098:P2': 'Reaching/picking/putting is a possible component of handling; the exact motion/object was not verified.',
 '02_s_4p_0098:P8': 'Reference is standing; walking away/past camera differs.',
 '02_s_4p_0098:P18': 'Reference is bending forward and looking down; holding/moving an item or standing misses those cues.',
 '02_s_4p_0098:P22': 'Reference is walking. Only endpoint ROI box exists; temporal reference uses full-scene evidence.',
 '03_s_4p_1214:P1': 'Hand near mouth is the key cue. Looking down misses it; wiping face adds an unverified motion.',
 '03_s_4p_1214:P3': 'Standing covers posture but omits forearm contact with the counter.',
 '03_s_4p_1214:P4': 'Reference is standing at endpoint; walking differs.',
 '03_s_4p_1214:P18': 'Walking is the reference locomotion; running differs. Direction is not scored here.',
 '03_s_8p_1214:P5': 'Turning is the reference motion; placing or holding an object does not describe turning.',
 '03_s_8p_1214:P6': 'Sitting is the reference posture; chair versus bench is not treated as a core-posture error.',
 '03_s_8p_1214:P14': 'Extended arm is the reference cue; looking/standing/phone holding does not describe the arm position.',
 '03_s_8p_1214:P16': 'Reference is standing; walking differs.',
 '03_s_4p_1254:P1': 'Reference is lowering a hand from face; standing, generic touch, or phone-to-ear misses that motion.',
 '03_s_4p_1254:P2': 'Standing covers posture but omits forearm contact with the counter.',
 '03_s_4p_1254:P6': 'Standing is the reference posture.',
 '03_s_4p_1254:P10': 'Walking is the reference motion; direction is not scored here.',
}
for identity in [1,3,4,18]:
    reasons[f'03_s_8p_1214:P{identity}'] = reasons[f'03_s_4p_1214:P{identity}']
results, summary = [], {}
for name in names:
    path = ROOT / f'results/{name}_roi160x224_current_end_v2/predictions.jsonl'
    predictions = {row['case_id']: row for row in map(json.loads, path.read_text(encoding='utf-8').splitlines())}
    texts = {case + ':' + identity: caption for case, row in predictions.items() for identity, caption in row['captions'].items()}
    assert digest(texts) == lock['prediction_texts_sha256'][name], \
        'Predictions changed; review the semantic judgments rather than reusing the old codes.'
    model_rows = []
    for suffix, ids, judgments in zip(case_suffixes, expected_ids, codes[name]):
        assert len(ids) == len(judgments)
        case_id = 'cafe_camera_' + suffix
        prediction = predictions[case_id]
        assert prediction['requested_ids'] == [f'P{i}' for i in ids]
        for numeric, code in zip(ids, judgments):
            identity = f'P{numeric}'
            key = case_id + ':' + identity
            row = dict(model=name, review_key=key, exact_input_group=group_for[key],
                       reference_caption=labels[key]['reference_caption'],
                       predicted_caption=prediction['captions'].get(identity),
                       core_reference_coverage=code, rationale=reasons[suffix + ':' + identity],
                       adjudicator='assistant', adjudication_status='provisional_assistant_judgment',
                       roi_temporal_reference_mismatch=bool(labels[key].get('proposal_requires_crop_repair')),
                       extra_claims_truth_evaluated=False,
                       references_sha256=hashlib.sha256(labels_path.read_bytes()).hexdigest(),
                       predictions_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            assert row['predicted_caption'] and code in 'CPN'
            model_rows.append(row)
    groups = defaultdict(list)
    for row in model_rows:
        groups[row['exact_input_group']].append(row)
    # Aliases have identical category judgments in this cohort; fail rather than
    # silently choosing a favorable batch result if that changes.
    assert all(len({row['core_reference_coverage'] for row in items}) == 1 for items in groups.values())
    distinct = [items[0] for items in groups.values()]
    comparable = [row for row in distinct if not row['roi_temporal_reference_mismatch']]
    summary[name] = dict(instances=len(model_rows), instance_counts=dict(Counter(row['core_reference_coverage'] for row in model_rows)),
                         distinct_inputs=len(distinct), distinct_counts=dict(Counter(row['core_reference_coverage'] for row in distinct)),
                         roi_observation_matched_distinct_inputs=len(comparable),
                         roi_observation_matched_counts=dict(Counter(row['core_reference_coverage'] for row in comparable)))
    results.extend(model_rows)
output = ROOT / 'results/approved_reference_coverage.jsonl'
output.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in results), encoding='utf-8')
(ROOT / 'results/approved_reference_coverage_summary.json').write_text(json.dumps(dict(
    rubric_version='core-reference-coverage-v1', rubric={'C':'core action covered','P':'partial or coarser coverage','N':'core action not covered or different motion'},
    semantic_accuracy_certified=False, hallucination_rate_measured=False,
    independent_blind_test=False, assistant_judgments_not_human_verified=True,
    reference_origin='assistant-assisted drafts approved by owner; two initial direct owner answers',
    cohort='5 dev cases, 24 target instances, 20 exact input groups; 1 group has only endpoint ROI box',
    models=summary), indent=2), encoding='utf-8')
lines = ['# Đối chiếu caption với nhãn đã duyệt', '',
         '**24 dòng nhãn đã được bạn xác nhận, tương ứng 20 input khác nhau.** '
         'Dưới đây là đối chiếu trên dev probe đã dùng để sửa input/prompt. '
         'Phân loại ngữ nghĩa do trợ lý thực hiện, chưa được người dùng chấm độc lập.', '',
         'C = mô tả được hành động chính; P = chỉ mô tả một phần hoặc động tác thô hơn; '
         'N = chưa mô tả hành động chính hoặc mô tả động tác khác. '
         'Đây là mức bao phủ reference, **không phải accuracy hoặc hallucination rate đã chứng nhận**. '
         'Một chi tiết không có trong reference chưa đủ để kết luận chi tiết đó sai.', '',
         '| Model | C / 20 input | P / 20 | N / 20 | C / 19 input có điều kiện ROI phù hợp hơn |',
         '|---|---:|---:|---:|---:|']
for name, value in summary.items():
    count = value['distinct_counts']
    lines.append(f'| {name} | {count.get("C",0)} | {count.get("P",0)} | {count.get("N",0)} | '
                 f'{value["roi_observation_matched_counts"].get("C",0)} |')
lines += ['', 'Cột 19 input tách riêng P22 camera 02: chuyển động đi bộ được duyệt từ toàn cảnh, '
          'nhưng input crop chỉ có box ở frame cuối. Dòng này vẫn giữ trong bảng 20 và chi tiết bên dưới; '
          'không xóa khỏi bộ thử để làm đẹp kết quả. Batch 4/8 lặp được gộp theo input khi đếm 20.', '',
          'Không tính điểm tổng hợp với trọng số tùy ý cho C/P/N. Không chọn model chỉ từ số C '
          'trên bộ nhỏ này. Cần kết hợp tốc độ, độ cụ thể, chi tiết thêm có bằng chứng và kiểm chứng riêng.', '',
          '## Từng đầu ra ROI', '',
          '| Model | Review key | Reference đã duyệt | Caption đã sinh | C/P/N |', '|---|---|---|---|---|']
safe = lambda value: str(value).replace('|','/').replace('\n',' ')
for row in results:
    lines.append('| ' + ' | '.join(safe(row[key]) for key in ['model','review_key','reference_caption','predicted_caption','core_reference_coverage']) + ' |')
lines += ['', 'Rationale từng dòng và hash của input đánh giá nằm trong '
          '[JSONL](../results/approved_reference_coverage.jsonl); '
          '[summary JSON](../results/approved_reference_coverage_summary.json). '
          'Các đầu ra gốc và timing không bị ghi đè. Chưa chạy fine-tuning.', '']
(REVIEW / 'MODEL_VS_VERIFIED_LABELS.md').write_text('\n'.join(lines), encoding='utf-8')
print(json.dumps(summary))
