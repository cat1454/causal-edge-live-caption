"""Create an offline, timestamped side-by-side review for both 90-second replays."""
from pathlib import Path
import json
import html
import sys
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"pbl6_ai_package"))
from ai_engine import PBL6AIEngine
from person_captioning import PersonHistory, summarize_observations
from train_breakfast_person_caption import load_candidate


def main():
    folder = ROOT/"output/demo_trinhcaphe"
    pilot = ROOT/"output/breakfast_person_pilot"
    key = "online_lvc_chapter_scratch"
    engine = PBL6AIEngine()
    model = engine.get_model(key)
    load_candidate(engine,model,pilot)
    for camera in ("camera_03","camera_04"):
        meta = json.loads((folder/(camera+"_revised_boundary_replay.json")).read_text(encoding="utf8"))["meta"]
        replay = json.loads((folder/(camera+"_live_person_replay.json")).read_text(encoding="utf8"))
        video = next((folder/"raw").rglob(meta["source"]))
        cap = cv2.VideoCapture(str(video))
        frame_idx = -1
        history = PersonHistory(video.name)
        rows = []
        snapshots = pilot/camera
        snapshots.mkdir(exist_ok=True)
        evidence = [p for f in replay["frames"] for p in f["persons"]]
        chapters = [summarize_observations(c,evidence) for c in replay["chapters"]]
        for record in replay["frames"]:
            t, people = record["t_sec"],record["persons"]
            idx = round(t*meta["fps"])
            while frame_idx < idx:
                if not cap.grab():
                    raise ValueError((video,idx))
                frame_idx += 1
            ok,frame = cap.retrieve()
            if not ok:
                raise ValueError((video,idx))
            h,w = frame.shape[:2]
            scale = min(854/w,480/h,1.)
            frame = cv2.resize(frame,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
            history.update(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),people,t)
            if not any("raw_model_caption" in p for p in people):
                continue
            start = time.perf_counter()
            preds = []
            for offset in range(0,len(people),6):
                batch = people[offset:offset+6]
                clips = np.stack([history.clip(p["person_id"],8) for p in batch])
                preds.extend(engine.caption_person_clips(clips,batch,key))
            latency = round((time.perf_counter()-start)*1000,1)
            h,w = frame.shape[:2]
            for p,pred in zip(people,preds):
                x,y,xx,yy = np.rint(np.array(p["box"])*[w,h,w,h]).astype(int)
                cv2.rectangle(frame,(x,y),(xx,yy),(30,240,80),2)
                cv2.putText(frame,f'P{p["person_id"]}',(x,max(16,y)),0,.55,(30,240,80),2)
                p["candidate"] = pred["raw_model_caption"]
            image = snapshots/f"{idx}.jpg"
            if not cv2.imwrite(str(image),frame):
                raise OSError(image)
            chapter = next((c for c in chapters if c["evidence_start_sec"]<=idx/meta["fps"]<c["evidence_end_sec"]),None)
            rows.append(dict(t=t,image=image.relative_to(pilot).as_posix(),people=people,
                             chapter=chapter["chapter_id"] if chapter else None,batch_ms=latency))
        cap.release()
        (pilot/(camera+".json")).write_text(json.dumps(rows,indent=2),encoding="utf8")
        body = ['<meta charset=utf-8><title>Caption replay</title><style>body{font:15px system-ui;max-width:1050px;margin:auto}td,th{padding:5px;text-align:left}img{width:min(100%,650px)}</style>',
                f"<h1>{camera} · 0–90 s</h1>"]
        for c in chapters:
            body.append(f'<h2>{c["time_range"]}</h2><p>{html.escape(c["summary_en"])}</p>')
            for row in rows:
                if row["chapter"] != c["chapter_id"]:
                    continue
                body.append(f'<details><summary>{row["t"]:.2f}s</summary><img src="{row["image"]}"><table><tr><th>ID<th>Live<th>Run 020<th>Pilot')
                for p in row["people"]:
                    body.append("<tr>"+"".join("<td>"+html.escape(str(p.get(k,""))) for k in
                                ("person_id","caption","raw_model_caption","candidate")))
                body.append("</table></details>")
        (pilot/(camera+".html")).write_text("\n".join(body),encoding="utf8")


if __name__ == "__main__":
    main()
