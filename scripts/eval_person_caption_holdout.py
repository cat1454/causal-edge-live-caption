"""Compare fixed-box, tracked Run 020, and the pilot on the same reference IDs."""
import html
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"pbl6_ai_package"))
from ai_engine import PBL6AIEngine
from person_captioning import PersonHistory, prepare_person_clips
from train_breakfast_person_caption import load_candidate
from ai_core.vocab import Vocabulary
from train_breakfast_person_caption import resize_vocabulary


def main():
    out = ROOT/"output/breakfast_person_pilot"
    if "--teacher" in sys.argv:
        out = ROOT/"output/breakfast_teacher_pilot"
    if "--full" in sys.argv:
        out = ROOT/"output/cafe_full_finetune"
    engine = PBL6AIEngine(use_fp16=False)
    key = "online_lvc_chapter_scratch"
    model = engine.get_model(key)
    references = {r["review_key"]:r for r in map(json.loads,(ROOT/"review/person_action_labels.jsonl").read_text(encoding="utf8").splitlines())}
    rows, clips = [], []
    for case in json.loads((ROOT/"data/cases.json").read_text(encoding="utf8")):
        hist = PersonHistory()
        with np.load(case["roi_bundle"]) as data:
            frames = data["frames"]
        h,w = frames.shape[1:3]
        for frame,boxes,t in zip(frames,case["frame_xyxy_pixels"],case["frame_timestamps_sec"]):
            people = [dict(person_id=p,box=(np.array(b)/[w,h,w,h]).tolist()) for p,b in boxes.items()]
            hist.update(frame,people,t)
        for p in people:
            pid = p["person_id"]
            ref = references[case["case_id"]+":"+pid]
            row = dict(case=case["case_id"],id=pid,reference=ref["reference_caption"],
                       available_frames=len(hist.tracks[pid]),display=hist.describe(pid,0)["caption"])
            if len(hist.tracks[pid]) >= 2:
                fixed = prepare_person_clips(frames,[p["box"]])
                tracked = hist.clip(pid,8)
                results = engine.caption_person_clips(np.concatenate([fixed,tracked[None]]),[p,p],key)
                row.update(fixed=results[0]["raw_model_caption"],tracked=results[1]["raw_model_caption"])
                clips.append((row,tracked,p))
            rows.append(row)
    if "--full" in sys.argv:
        vocab=Vocabulary.from_json(out/"chapter_vocabulary.json")
        resize_vocabulary(model,vocab.words)
        engine.chapter_vocab=vocab
        model.load_state_dict(torch.load(out/"online_lvc_chapter_scratch.pt",map_location=engine.device,weights_only=False)["model"])
    else:
        load_candidate(engine,model,out)
    for row,clip,p in clips:
        start = time.perf_counter()
        row["candidate"] = engine.caption_person_clips(clip[None],[p],key)[0]["raw_model_caption"]
        row["candidate_ms"] = round(1000*(time.perf_counter()-start),1)
    (out/"cafe_holdout.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    cols = ["case","id","available_frames","reference","fixed","tracked","candidate","display"]
    table = "<table border=1><tr>"+"".join(f"<th>{c}</th>" for c in cols)+"</tr>"
    for row in rows:
        table += "<tr>"+"".join("<td>"+html.escape(str(row.get(c,"—")))+"</td>" for c in cols)+"</tr>"
    (out/"cafe_holdout.html").write_text('<meta charset="utf-8"><title>Café caption holdout</title>'+table+"</table>",encoding="utf8")


if __name__ == "__main__":
    main()
