# Stage 2 N4 — Open-Vocabulary `C1-Person` Distilled from `Qwen3-VL-8B-Instruct` (Holdout Eval)

- Train: `1169` tubes | Holdout (unseen videos + unseen 25% cafe tails): `242` tubes | Params: `5.91M`
- Causality verified: `max_causality_diff = 0.0e+00`, `‖ΔW‖₂ = 164.9 > 0`, Clarity head acc: `76.5%`.
- **Honest disclosure:** Val holdout uses unseen videos + unseen final 25% cafe tails; references are Qwen3-VL-8B consensus-filtered silver captions pending manual review of SILVER_AUDIT_GALLERY.html.

| Method | ROUGE-L | BLEU-4 | Shuffled RL | Grounding Gap RL (CI95) | Unique Ratio | Privacy Violations |
|---|---:|---:|---:|---:|---:|---:|
| `train_centroid` | **44.62** | **18.44** | 44.62 | **+0.00** `[+0.00, +0.00]` | 0.004 | **0** |
| `visual_knn` | **51.13** | **28.25** | 38.09 | **+13.04** `[+10.84, +15.50]` | 0.409 | **0** |
| `c1_person_greedy` | **55.71** | **31.25** | 40.39 | **+15.32** `[+13.22, +17.63]` | 0.843 | **0** |
| `c1_person_e8_beam3` | **56.87** | **32.54** | 40.73 | **+16.14** `[+13.93, +18.48]` | 0.802 | **0** |

## Sample Holdout Predictions (`C1-Person` vs `Qwen3-VL-8B` Teacher)

- **[breakfast]** `P05_tea.avi` (COCO: `['bottle', 'cup', 'chair']`)
  - Teacher 8B: _A person in dark shirt holds and manipulates a black kettle on a counter._
  - **C1-Person:** **a person in liquid shirt pours liquid into a cup.**
- **[cafe_cctv]** `cafe_camera_01.mp4` (COCO: `['bottle', 'book', 'cup', 'chair', 'car', 'handbag']`)
  - Teacher 8B: _A person in a dark shirt and pants holds a phone while standing._
  - **C1-Person:** **a person in a blue shirt holds a phone while standing at a counter.**
- **[cafe_pilot]** `place_F.mp4` (COCO: `['chair', 'bottle', 'handbag', 'book', 'cell_phone', 'cup']`)
  - Teacher 8B: _A person in dark green shirt gestures while seated at table._
  - **C1-Person:** **a person in a dark shirt sits at a table holding a phone.**
- **[kitchen_cctv]** `P30_112.mp4` (COCO: `['chair']`)
  - Teacher 8B: _A person holds oven mitt, bends to retrieve item from oven._
  - **C1-Person:** **a person holds a container under running water in a sink.**
- **[meva_open]** `ex006-close-vehicle-door.mp4` (COCO: `['truck', 'umbrella', 'suitcase']`)
  - Teacher 8B: _A person in dark clothing bends near a dumpster, holding a small object._
  - **C1-Person:** **a person in dark clothing stands near a car, holding a small.**
- **[mpii_cook]** `s21-d42-cam-002.avi` (COCO: `['laptop']`)
  - Teacher 8B: _A person bends over a counter, wearing dark clothes, handling a metallic pot._
  - **C1-Person:** **a person bends dark clothing bends over a sink, wearing clothing.**
- **[breakfast]** `P05_tea.avi` (COCO: `['bottle', 'chair', 'cup', 'book']`)
  - Teacher 8B: _A person in a black shirt handles a black kettle on a counter._
  - **C1-Person:** **a person in black shirt holds a cup while standing at a counter.**
- **[cafe_cctv]** `cafe_camera_01.mp4` (COCO: `['car', 'motorcycle', 'chair', 'backpack', 'cup', 'bicycle']`)
  - Teacher 8B: _A person in dark clothing rides a scooter while holding handlebars._
  - **C1-Person:** **a person in dark clothing stands at a motorcycle, holding a handlebars.**
