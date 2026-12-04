# Official CVPR 2024 `pycocoevalcap` + Java `METEOR-1.5` UCA Benchmark (`207` Videos / `1669` Human Events)

- **Exact evaluator:** `pycocoevalcap` (`PTBTokenizer` + `Bleu(4)` + `meteor-1.5.jar -l en -norm -a paraphrase-en.gz` + `Rouge` + `Cider`) | `java version "24.0.1" 2025-04-15`.
- **Checkpoint:** `output/pt_uca/official_test/c1_uca_gpt2_best.pt` | `max_causality_diff = 0.0e+00` | `0` Train/Test overlap.
- **Important caveat:** Kaggle mirror `alirakhmaev/ucf-crime-full` covers `207/310` test videos (`1,669/4,331` events, omitting `Normal_Videos_*`); `SwinBERT` & `PDVC` CVPR'24 published numbers are on all `310` test videos.

## Task 1 — Official UCA Video Captioning (GT Proposals, `pycocoevalcap` + Java `METEOR-1.5`)

| Model | Mode | B@1 | B@2 | B@3 | B@4 | **METEOR-1.5 (Java)** | **ROUGE-L** | **CIDEr** | Gap M-Java (CI95) | Uniq | GramDef |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *SwinBERT (VidSwin, CVPR'24, 310v)* | Offline | 25.02 | 15.60 | 9.98 | 6.33 | **11.15** | **27.16** | **25.29** | — | — | — |
| `train_centroid` | Dummy | 15.37 | 7.50 | 3.07 | 1.32 | **10.47** | **18.27** | **0.97** | +0.00 `[-0.31, +0.31]` | 0.001 | 0.0% |
| `c1_activitynet_zeroshot` | Zero-Shot | 23.34 | 10.44 | 3.68 | 1.57 | **7.98** | **20.41** | **5.35** | +0.91 `[+0.62, +1.16]` | 0.870 | 3.8% |
| `c1_uca_gpt2_causal` | **Causal** | 27.90 | 16.21 | 9.31 | 5.25 | **10.54** | **25.97** | **21.57** | +1.90 `[+1.53, +2.28]` | 0.234 | 4.3% |

### Audit: Official Java `pycocoevalcap` vs Legacy Python `online_lvc.metrics` (`C1-UCA-GPT2`)

| Evaluator | B@1 | B@4 | METEOR | ROUGE-L | CIDEr |
|---|---:|---:|---:|---:|---:|
| **Official `pycocoevalcap` + Java `METEOR-1.5`** | 27.90 | 5.25 | **10.54** | 25.97 | 21.57 |
| Legacy Python `online_lvc.metrics` (reproduced locally) | 27.83 | 5.23 | 21.04 *(unstemmed F1)* | 26.20 | 22.91 |

## Task 2 — Causal Streaming DVC (`pycocoevalcap` + Java `METEOR-1.5` + Exact Fujita `SODA_c`) vs `PDVC (CVPR'24)`

| Model | Mode | Avg Ch/Vid | Loc F1 | B@1 | B@4 | **METEOR-1.5 (Java)** | ROUGE-L | **CIDEr** | **`SODA_c` (Fujita Java)** | `SODA_c` (IoU×M Java) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *PDVC (C3D, CVPR'24, 310v)* | Offline | — | — | 8.09 | 0.56 | **4.00** | — | **8.86** | **1.21** | — |
| *PDVC (I3D, CVPR'24, 310v)* | Offline | — | — | 8.47 | 0.91 | **4.45** | — | **7.65** | **1.28** | — |
| **`C1-UCA-GPT2` (Ours, 207v)** | **Causal Streaming** | 5.91 | 23.07 | 6.98 | 1.35 | **2.72** | 6.80 | **5.55** | **7.40** | 3.44 |
