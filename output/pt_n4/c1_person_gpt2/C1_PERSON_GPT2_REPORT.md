# Stage 2 N4-v2 — `C1-Person-GPT2` (Pretrained `distilgpt2` + Causal Visual Prefix Adapter, 3 Seeds)

- **Split:** `1169` train → `242` unseen holdout | Trainable: `20.17M` (total `87.91M` incl. `distilgpt2` Apache-2.0)
- **Strict causality:** `max_causality_diff = 0.0e+00`, `‖ΔW‖₂ = 113.4 > 0`, Clarity acc: `80.17%`, Latency: **`20.09 ms/person`** (`0` VLM live).
- **3-Seed Mean ± Std:** ROUGE-L = **`55.65 ± 0.44`** | BLEU-4 = **`32.27 ± 0.37`** | Grounding Gap RL = **`+15.69 ± 0.21`** | Grammar Defect = **`0.14% ± 0.19%`** (Teacher 8B ref: `0.00%`).

## Side-by-Side Holdout Samples (`C1-Person-GPT2` vs old Scratch BPE `C1-Person` vs `Qwen3-VL-8B`)

- **[breakfast]** `P05_tea.avi` (COCO: `['bottle', 'cup', 'chair']`)
  - Teacher 8B: _A person in dark shirt holds and manipulates a black kettle on a counter._
  - Old Scratch BPE: `a person in liquid shirt pours liquid into a cup.`
  - **C1-Person-GPT2:** **A person in a black shirt pours liquid from a bottle into a cup.**
- **[cafe_cctv]** `cafe_camera_01.mp4` (COCO: `['bottle', 'book', 'cup', 'chair', 'car', 'handbag']`)
  - Teacher 8B: _A person in a dark shirt and pants holds a phone while standing._
  - Old Scratch BPE: `a person in a blue shirt holds a phone while standing at a counter.`
  - **C1-Person-GPT2:** **A person in a dark shirt holds a phone while standing at a counter.**
- **[cafe_pilot]** `place_F.mp4` (COCO: `['chair', 'bottle', 'handbag', 'book', 'cell_phone', 'cup']`)
  - Teacher 8B: _A person in dark green shirt gestures while seated at table._
  - Old Scratch BPE: `a person in a dark shirt sits at a table holding a phone.`
  - **C1-Person-GPT2:** **A person in a blue shirt sits at a table holding a cup.**
- **[kitchen_cctv]** `P30_112.mp4` (COCO: `['chair']`)
  - Teacher 8B: _A person holds oven mitt, bends to retrieve item from oven._
  - Old Scratch BPE: `a person holds a container under running water in a sink.`
  - **C1-Person-GPT2:** **A person holds a wooden spoon while standing near a sink.**
- **[meva_open]** `ex006-close-vehicle-door.mp4` (COCO: `['truck', 'umbrella', 'suitcase']`)
  - Teacher 8B: _A person in dark clothing bends near a dumpster, holding a small object._
  - Old Scratch BPE: `a person in dark clothing stands near a car, holding a small.`
  - **C1-Person-GPT2:** **A person in dark clothing stands near a truck, holding nothing visible.**
- **[mpii_cook]** `s21-d42-cam-002.avi` (COCO: `['laptop']`)
  - Teacher 8B: _A person bends over a counter, wearing dark clothes, handling a metallic pot._
  - Old Scratch BPE: `a person bends dark clothing bends over a sink, wearing clothing.`
  - **C1-Person-GPT2:** **A person in dark clothing bends over, handling items near a sink.**
- **[breakfast]** `P05_tea.avi` (COCO: `['bottle', 'chair', 'cup', 'book']`)
  - Teacher 8B: _A person in a black shirt handles a black kettle on a counter._
  - Old Scratch BPE: `a person in black shirt holds a cup while standing at a counter.`
  - **C1-Person-GPT2:** **A person in a black shirt holds a cup while standing at a counter.**
- **[cafe_cctv]** `cafe_camera_01.mp4` (COCO: `['car', 'motorcycle', 'chair', 'backpack', 'cup', 'bicycle']`)
  - Teacher 8B: _A person in dark clothing rides a scooter while holding handlebars._
  - Old Scratch BPE: `a person in dark clothing stands at a motorcycle, holding a handlebars.`
  - **C1-Person-GPT2:** **A person in dark clothing rides a motorcycle while riding a motorcycle.**
