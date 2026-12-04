"""Compare crop captions with the previous scene captions, preserving source times."""
import html
import json
from collections import Counter
from pathlib import Path

root=Path('output/cafe_person_holdout/cli_l4_crops_001')
manifest=json.loads((root/'input/manifest.json').read_text(encoding='utf-8'))
source={r['video_id']:r for r in manifest}
runs={a:json.loads((root/f'{a}_cafe_predictions.json').read_text(encoding='utf-8')) for a in ('P','A','B')}
full_root=Path('output/cafe_pab_holdout/cli_l4_run_001')
full={a:json.loads((full_root/f'{a}_cafe_predictions.json').read_text(encoding='utf-8')) for a in runs}
stats={};lookup={}
keys=lambda r:[(x['video_id'],x['start'],x['end']) for x in r['results']]
assert keys(runs['P'])==keys(runs['A'])==keys(runs['B'])
for arm,run in runs.items():
    assert run['complete'] and len(run['results'])==436
    for key in ('checkpoint_hash','prompt','frames','max_pixels','max_new_tokens','source_hash'):
        assert run['identity'][key]==full[arm]['identity'][key],(arm,key)
    counts=Counter(r['prediction'] for r in run['results'])
    stats[arm]=dict(count=len(run['results']),unique_captions=len(counts),most_common=counts.most_common(5),
        full_scene_unique_captions=len({r['prediction'] for r in full[arm]['results']}),
        full_scene_count=len(full[arm]['results']),gpu=run['gpu'])
    lookup[arm]={r['video_id']:r['prediction'] for r in run['results']}
parts=['''<!doctype html><meta charset="utf-8"><title>Caption từng người: P/A/B</title>
<style>body{font:16px system-ui;max-width:1400px;margin:30px auto;background:#f4f6fa}table{width:100%;border-collapse:collapse}td,th{border:1px solid #ccc;padding:12px;vertical-align:top}video{width:180px}th{background:#e4ecf5}details{margin-top:15px;color:#555}</style>
<h1>YOLO11s + ByteTrack → crop → caption P/A/B</h1>
<p>Giữ prompt, 8 frame, max_pixels=50176, greedy và giới hạn 64 token như lượt toàn cảnh.
436 crop là các ID/đoạn, không phải số người thật. Đoạn crop có thể ngắn hơn đoạn toàn cảnh vì chỉ giữ thời gian track xuất hiện.
Đây chưa phải so sánh ghép cặp chỉ thay vùng ảnh tuyệt đối. Không có nhãn chuẩn để tính accuracy.</p>
<table><tr><th>Camera / ID / thời điểm nguồn</th><th>Crop</th><th>P</th><th>A</th><th>B</th></tr>''']
for row in manifest:
    vid=row['video_id']
    parts.append(f'<tr><td>{html.escape(row["source_video_id"])}<br>P{row["track_id"]}<br>{row["source_start"]:.1f}–{row["source_end"]:.1f}s</td><td><video controls preload="none" src="input/{html.escape(row["file"])}"></video></td>')
    for arm in ('P','A','B'):
        earlier=next((r['prediction'] for r in full[arm]['results'] if r['video_id']==row['source_video_id']
                      and r['start']<=row['source_start']<r['end']), 'Không có đoạn tương ứng')
        parts.append('<td>'+html.escape(lookup[arm][vid])+'<details><summary>Toàn cảnh trước đó</summary>'+html.escape(earlier)+'</details></td>')
    parts.append('</tr>')
parts.append('</table>')
(root/'review.html').write_text(''.join(parts),encoding='utf-8')
(root/'statistics.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(stats,ensure_ascii=False,indent=2))
