# Official CVPR 2024 UCA Test Benchmark (`UCFCrime_Test.json`: 207 Videos / 1669 Human Events)

- **Zero-leakage verified:** `0` video overlap between `Train (5613)`, `Val (1280)`, and `Test (1669)`; `max_causality_diff = 0.0e+00`, `‖ΔW‖₂ = 75.5`.

## Task 1 — Official UCA Video Captioning (GT Proposals, x100 Scale) vs CVPR 2024 `SwinBERT`

| Model | B@1 | B@4 | METEOR | ROUGE-L | CIDEr | Grounding Gap RL (CI95) | Uniq | Grammar Defect |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *SwinBERT (VidSwin, CVPR'24 ref)* | 25.02 | 6.33 | 11.15 | 27.16 | 25.29 | — | — | — |
| *v2-exp-013 (0% Scratch, prior)* | 28.33 | 4.77 | 20.46 | 24.15 | 18.68 | — | — | — |
| `train_centroid` | 23.91 | **3.00** | **23.23** | **22.60** | **10.95** | **+0.00** `[+0.00, +0.00]` | 0.001 | 0.0% |
| `visual_knn` | 21.28 | **2.64** | **16.97** | **19.56** | **12.15** | **+2.74** `[+2.19, +3.34]` | 0.310 | 8.2% |
| `c1_uca_gpt2_causal` | 27.84 | **5.23** | **21.06** | **26.20** | **22.91** | **+3.02** `[+2.46, +3.60]` | 0.237 | 4.2% |
| `c1_activitynet_zeroshot` | 23.27 | **1.56** | **14.91** | **20.43** | **5.93** | **+1.62** `[+1.13, +2.06]` | 0.869 | 3.8% |

## Task 2 — Causal Streaming Dense Video Captioning + `SODA_c` vs CVPR 2024 `PDVC`

| Model | Mode | Avg Ch/Vid | Loc F1 | B@1 | B@4 | METEOR | ROUGE-L | CIDEr | **SODA_c** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *PDVC (C3D, CVPR'24 ref)* | Offline | — | — | 8.09 | 0.56 | 4.00 | — | 8.86 | **1.21** |
| *PDVC (I3D, CVPR'24 ref)* | Offline | — | — | 8.47 | 0.91 | 4.45 | — | 7.65 | **1.28** |
| **`C1-UCA-GPT2` (Ours)** | **Causal Streaming** | 5.91 | 23.09 | 6.94 | 1.33 | 5.23 | 6.91 | 5.90 | **6.38** |

## Sample Official UCA Test Predictions (Human Reference vs `C1-UCA-GPT2`)

- `Abuse037_x264`
  - Human UCA: _A white car with double flashes slowly appeared on the screen, crushing the black dog walking in the middle of the road._
  - **C1-UCA-GPT2:** **A man wearing a white shirt walked to the door of the store**
- `Abuse037_x264`
  - Human UCA: _The white car was driving in the middle of the road, and several dogs ran onto the road._
  - **C1-UCA-GPT2:** **A white car passed by**
- `Abuse037_x264`
  - Human UCA: _There was a black dog left on the road. It walked to the middle of the road next to the dog that had just been crushed._
  - **C1-UCA-GPT2:** **A white car passed by**
- `Abuse037_x264`
  - Human UCA: _The black dog walked away and left the middle of the road_
  - **C1-UCA-GPT2:** **A white car passed by**
- `Abuse037_x264`
  - Human UCA: _The gray dog pulled out the tail of the dog that had just been run over by the car, then stayed for a few minutes and left._
  - **C1-UCA-GPT2:** **A white car passed by**
- `Abuse038_x264`
  - Human UCA: _Several adults were talking on the side of the road. There were many vehicles on the road. Later, two puppies appeared on the road. A black car hit the two puppies._
  - **C1-UCA-GPT2:** **A man in a white shirt walked to the door of the store.**
