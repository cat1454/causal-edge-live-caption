"""Pilot a Run 020 decoder on person crops from annotated Breakfast RGB videos."""
import hashlib
from collections import Counter
import json
from pathlib import Path
import sys
import tarfile

import cv2
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "pbl6_ai_package")]
from ai_engine import PBL6AIEngine
from ai_core.vocab import Vocabulary, tokenize
from online_lvc.multiperson import PersonDetector
from person_captioning import crop_observation

DATA = ROOT / "data/breakfast_actions"
OUT = ROOT / "output/breakfast_person_pilot"
CAPTIONS = {
    "take_cup": "a person picks up a cup",
    "pour_coffee": "a person pours liquid",
    "pour_milk": "a person pours liquid",
    "pour_water": "a person pours liquid",
    "pour_juice": "a person pours liquid",
    "add_teabag": "a person adds a tea bag",
    "take_plate": "a person picks up a plate",
    "cut_orange": "a person cuts an orange",
    "squeeze_orange": "a person squeezes an orange",
    "stir_coffee": "a person stirs a drink",
}


def resize_vocabulary(model, words):
    decoder = model.decoder
    old = decoder.word_embed
    if len(words) == old.num_embeddings:
        return
    emb = torch.nn.Embedding(len(words),old.embedding_dim,padding_idx=0).to(old.weight)
    head = torch.nn.Linear(old.embedding_dim,len(words)).to(old.weight)
    with torch.no_grad():
        torch.nn.init.normal_(emb.weight,std=.02)
        emb.weight[:old.num_embeddings].copy_(old.weight)
        head.bias.zero_()
        head.bias[:old.num_embeddings].copy_(decoder.lm_head.bias)
    head.weight = emb.weight
    decoder.word_embed, decoder.lm_head = emb, head
    model.vocab_size = decoder.vocab_size = len(words)


def load_candidate(engine,model,out):
    vocab = Vocabulary.from_json(out/"vocabulary.json")
    if vocab.words[:len(engine.chapter_vocab.words)] != engine.chapter_vocab.words:
        raise ValueError("Candidate changes existing vocabulary IDs")
    resize_vocabulary(model,vocab.words)
    engine.chapter_vocab = vocab
    model.decoder.load_state_dict(torch.load(out/"decoder.pt",map_location=engine.device,weights_only=True))


def read_clip(images, first, last, detector):
    indices = np.linspace(max(first, last-59), last, 8).round().astype(int)
    if any(i not in images for i in indices):
        return None
    frames = [images[i] for i in indices]
    boxes = detector.detect_frames(np.stack(frames))
    if any(len(b) != 1 for b in boxes):
        return None
    centers = np.array([(.5*(b[0][0][0]+b[0][0][2]), .5*(b[0][0][1]+b[0][0][3])) for b in boxes])
    if np.any(np.linalg.norm(np.diff(centers,axis=0),axis=1) > .25):
        return None
    return np.stack([crop_observation(f, b[0][0]) for f, b in zip(frames, boxes)])


def main():
    global OUT
    teacher_mode = "--teacher" in sys.argv
    if teacher_mode:
        OUT = ROOT/"output/breakfast_teacher_pilot"
    torch.manual_seed(20)
    OUT.mkdir(exist_ok=True, parents=True)
    engine = PBL6AIEngine(use_fp16=False)
    model = engine.get_model("online_lvc_chapter_scratch").float().eval()
    device, vocab = engine.device, engine.chapter_vocab
    detector = PersonDetector(score_thresh=.55)
    records, memories, inventory = [], [], []
    with tarfile.open(DATA / "segmentation_coarse.tar.gz") as archive:
        for video in sorted(DATA.glob("videos/*/cam01/*.avi")):
            actor, activity = video.stem.split("_")
            name = f"segmentation_coarse/{activity}/{actor}_cam01_{video.stem}.txt"
            cap = cv2.VideoCapture(str(video))
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if abs(fps-15) > .1 or count < 2:
                raise ValueError(video)
            spans = []
            needed = set()
            for line in archive.extractfile(name).read().decode().splitlines():
                span, action = line.split()
                if action not in CAPTIONS:
                    continue
                a, b = (int(x)-1 for x in span.split("-"))
                if not 0 <= a <= b < count:
                    continue
                end = (a+b)//2
                needed.update(np.linspace(max(a,end-59),end,8).round().astype(int))
                spans.append((action,a,b,end))
            images = {}
            decoded = 0
            while True:
                ok,frame = cap.read()
                if not ok:
                    break
                if decoded in needed:
                    images[decoded] = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                decoded += 1
            cap.release()
            inventory.append(dict(video=str(video.relative_to(DATA)), frames=count, decoded=decoded, fps=fps,
                                  source="CVML-TueAI/Breakfast-Actions",
                                  revision="bb37af4aba4b599e221c5af291b1fc1f293fc774",
                                  annotation_source="Serrelab/breakfast-actions",
                                  sha256=hashlib.sha256(video.read_bytes()).hexdigest()))
            for action,a,b,end in spans:
                if b >= decoded:
                    continue
                clip = read_clip(images, a, end, detector)
                if clip is None:
                    continue
                frames = torch.from_numpy(clip).to(device).permute(0,3,1,2)[None].float()/127.5-1
                with torch.no_grad():
                    memories.append(model.encoder(frames)["rich_tokens"].detach())
                records.append(dict(video=video.stem, actor=actor, start=max(a,end-59)/fps,
                                    end=end/fps, action=action, caption=CAPTIONS[action],
                                    split="validation" if actor in {"P08","P09"} or
                                    (int(actor[1:]) > 10 and int(actor[1:]) % 5 == 0) else "train"))
    if teacher_mode:
        labels = {(r["video"],r["end"]):r["teacher_caption"] for r in json.loads((OUT/"teacher_labels.json").read_text())}
        for i,r in enumerate(list(records)):
            text = labels.get((r["video"],r["end"]))
            if r["split"]=="train" and isinstance(text,str) and text.strip():
                records.append(dict(r,caption=text,origin="api_visual_teacher"))
                memories.append(memories[i])
    (OUT/"sources.json").write_text(json.dumps(inventory,indent=2))
    (OUT/"examples.json").write_text(json.dumps(records,indent=2))
    memory = torch.cat(memories)
    train = [i for i,r in enumerate(records) if r["split"]=="train"]
    val = [i for i,r in enumerate(records) if r["split"]=="validation"]
    if not train or not val:
        raise ValueError("Missing person-disjoint training or validation examples")
    frequencies = Counter(w for i in train for w in tokenize(records[i]["caption"]))
    missing = {w:n for w,n in frequencies.items() if w not in vocab.lookup}
    (OUT/"train_vocabulary_audit.json").write_text(json.dumps(dict(missing=missing,counts=frequencies),indent=2))
    vocab_spec = json.loads((engine.weights_dir/"chapter_vocabulary.json").read_text(encoding="utf8"))
    vocab = Vocabulary(vocab.words+sorted(w for w,n in missing.items() if n >= vocab_spec["min_freq"]))
    resize_vocabulary(model,vocab.words)
    labels = [[vocab.lookup["<bos>"], *[vocab.lookup.get(w,3) for w in tokenize(r["caption"])],
               vocab.lookup["<eos>"]] for r in records]
    tokens = torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in labels],batch_first=True).to(device)
    def loss(ids):
        logits = model.decoder.forward_logits(memory[ids],tokens[ids,:-1])
        return F.cross_entropy(logits.flatten(0,1), tokens[ids,1:].reshape(-1),ignore_index=0)
    def decode():
        return model.decoder.generate(memory[val],vocab,mode_id=0,beam_size=1,max_words=16)
    baseline = decode()
    optim = torch.optim.AdamW(model.decoder.parameters(),lr=3e-5)
    best = float("inf")
    for epoch in range(40):
        model.decoder.train()
        for batch in torch.randperm(len(train)).split(8):
            optim.zero_grad()
            loss([train[i] for i in batch.tolist()]).backward()
            torch.nn.utils.clip_grad_norm_(model.decoder.parameters(),1.)
            optim.step()
        model.decoder.eval()
        with torch.no_grad():
            score = loss(val).item()
            if score < best:
                best = score
                torch.save(model.decoder.state_dict(),OUT/"decoder.pt")
                predictions = decode()
    (OUT/"vocabulary.json").write_text(json.dumps(dict(vocab_spec,words=vocab.words,size=len(vocab.words))),encoding="utf8")
    result = dict(train=len(train), validation=len(val), validation_loss=best,
                  predictions=[dict(**records[i], baseline=x, candidate=y)
                               for i,x,y in zip(val,baseline,predictions)])
    (OUT/"validation.json").write_text(json.dumps(result,indent=2))
    print(len(train),len(val),best)


if __name__ == "__main__":
    main()
