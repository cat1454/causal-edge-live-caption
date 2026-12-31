# Causal Edge Live Video Captioning (Direction A)

> **Strictly Causal (`max_causality_diff = 0.0`), 0-AGPL, 0-VLM-at-Runtime Edge CCTV Video Understanding & Per-Person Live Captioning**

**[Download Live v2.0.0](https://github.com/cat1454/causal-edge-live-caption/releases/tag/live-v2.0.0)** · [Setup and checksums](#2-model-weights) · [Original source](https://github.com/cat1454/causal-edge-live-caption/tree/27ce81a)

Live v2 combines R1 v3 Scene4D action recognition, ViTPose+, scene memory, R4 v2 timelines and a refined GRU captioner for each person. It reuses R2, R3 and C2. The pipeline summarizes scenes in 15-second windows by default. The original architecture figure and benchmark results below describe the earlier models.

![Original System Architecture](figures/fig7_system_architecture_and_pipeline.png)

## 1. Original architecture and measurements

This repository implements a strictly causal, real-time multi-person video understanding and live captioning system designed to run locally on a single **8 GB consumer GPU (RTX 4060 Laptop)** with **zero live VLM calls** and **zero AGPL dependencies**:

1. **Frozen Pretrained Infrastructure (`online_lvc_pt/infra/`, MIT / Apache-2.0, pinned SHA-256):**
   - `D-FINE-M` (COCO, Apache-2.0) + optional `SAHI 2×2` for `<64px` distant persons
   - `CausalByteTracker` (0-AGPL clean-room 2-stage Kalman + IoU tracker)
   - `CLIP ViT-L/14` (MIT, Dual-Crop: `Tight 1.15× + Context 2.2×` + temporal difference `Δx_t = x_t − x_{t-1}`)
   - `distilgpt2` (Apache-2.0, pinned revision `2290a626`)
2. **Self-Trained Strictly Causal Heads (`max_causality_diff = 0.0e+00` verified in FP32):**
   - **Structured Multi-Task Heads (MEVA Unseen Cameras):** `R1` Action (22-cl / 9-cl Selective), `R2` Person-Object Role (6-cl), `R3` Carry Attributes (4-attr), `R4` Spatial Timeline.
   - **Causal Captioners:** `C1` (ActivityNet / YouCook2), **`C1-Person-GPT2`** (distilled offline from `Qwen3-VL-8B-Instruct` on 6 domains → `20.09 ms/person`, `0.14%` grammar defect rate, `0` demographic leaks), and **`C1-UCA-GPT2`** (evaluated on Official CVPR 2024 UCA Test with exact Java `METEOR-1.5` & `pycocoevalcap`).
3. **Live Edge Footprint (verified on `cafe_camera_03.mp4`):** **`1.28 GB VRAM`**, **`240.6 ms`** for **8 simultaneous tracked persons**, `0` live VLM weights, `0` external API calls.

---

## 2. Model weights

### Live v2.0.0

[GitHub Release](https://github.com/cat1454/causal-edge-live-caption/releases/tag/live-v2.0.0) · [Download SHA256SUMS.txt](https://github.com/cat1454/causal-edge-live-caption/releases/download/live-v2.0.0/SHA256SUMS.txt) · [Checksums pinned in this repository](scripts/SHA256SUMS.txt)

Run from the repository root. The default download fetches **six checkpoints (203.60 MB)** from GitHub. It checks each SHA-256 before installing, skips matching files and leaves existing files intact if a download fails.

```bash
python -m scripts.download_weights --preset live
python -m scripts.download_weights --preset live --verify-only
```

For manual installation, save each file at its listed path and run the verification command. The checksum file uses bare filenames for checking all six downloads in one directory with `sha256sum -c SHA256SUMS.txt`.

| Direct download | Destination | MB | SHA-256 |
|---|---|---:|---|
| [R1 v3 Scene4D](https://github.com/cat1454/causal-edge-live-caption/releases/download/live-v2.0.0/r1_v3_scene4d_dev_winner.pt) | `output/pt_scene_memory_full/r1_v3_scene4d_dev_winner.pt` | 82.05 | `89d9149209738e9e016d250432cdf91663ac0ebd4edf7bed02c80d92c2dba383` |
| [R2 interaction](https://github.com/cat1454/causal-edge-live-caption/releases/download/live-v2.0.0/r2_late_gated_det.pt) | `output/pt_n2/r2_late_gated_det.pt` | 24.69 | `4d4ee3983321c353947517d68af7c5c47b811d19595df4d7bd8ca2d471973e27` |
| [R3 attributes](https://github.com/cat1454/causal-edge-live-caption/releases/download/live-v2.0.0/r3_causal_temporal_det.pt) | `output/pt_n2/r3_causal_temporal_det.pt` | 20.62 | `78cd17ecc12ce94b0f0a14049f6ab149ae8dba9b7a852b1b6d420e0addbc5c75` |
| [R4 v2 timeline](https://github.com/cat1454/causal-edge-live-caption/releases/download/live-v2.0.0/r4_v2_causal_trained.pt) | `output/pt_r4_v2/r4_v2_causal_trained.pt` | 7.25 | `50ce91e695a56c4b87441e45a716894a981ad684ae81f80efc745d0a7ed522fe` |
| [C1 GRU refined](https://github.com/cat1454/causal-edge-live-caption/releases/download/live-v2.0.0/A_gru_s42_lr0.5_f1_T2.pt) | `output/pt_c1_refined/kaggle_out/out/A_gru_s42_lr0.5_f1_T2.pt` | 65.27 | `fed049d429f0ab09731fe4ca6f7ff6f83378d1c12dd67716a823cd720420e014` |
| [C2 events](https://github.com/cat1454/causal-edge-live-caption/releases/download/live-v2.0.0/c2_event_captioner.pt) | `output/pt_stage3/c2_event_captioner.pt` | 3.73 | `bedd28ee7aae0096db7265fff07f9d02b2e0233e1dc547156abd52714eca5893` |

The six files cover the trained heads. The first inference run also needs access to the pretrained D-FINE, CLIP and ViTPose+ models or a populated local cache.

### Original weights and comparison

[Google Drive archive with all 11 checkpoints](https://drive.google.com/drive/folders/1F1C_---ODC6z5p2XAnBWNUg7EdZsgNeN?usp=sharing) · [Original code and README](https://github.com/cat1454/causal-edge-live-caption/tree/27ce81a)

Use a separate checkout for comparisons. The pipeline selects newer checkpoints automatically when present. The original demo uses the ActivityNet scene captioner and GPT-2 person captioner.

```bash
python -m pip install gdown
python -m scripts.download_weights --preset legacy-live  # original web demo
python -m scripts.download_weights --preset legacy       # all 11 original files
python -m scripts.download_weights --preset uca          # official UCA checkpoint
python -m scripts.download_weights --preset all          # both sets, 14 unique files
```

| Model | Target Local Path | Size | Google Drive Link | SHA-256 (prefix) |
|---|---|---:|---|---|
| **`C1-Person-GPT2`** *(Live Per-Person)* | `output/pt_n4/c1_person_gpt2/best.pt` | 77.00 MB | [Download](https://drive.google.com/file/d/1xBIF8wf_HLj1UiS2gwxt6-oXRXTmNCzu/view?usp=sharing) | `dff36886319237fb` |
| **`C1-UCA-GPT2`** *(Official CVPR'24 UCA)* | `output/pt_uca/official_test/c1_uca_gpt2_best.pt` | 74.02 MB | [Download](https://drive.google.com/file/d/1pDpYDZcAxFuXi-NIHzglkquNUoo7BZZp/view?usp=sharing) | `f3a4a2484255a484` |
| **`C1-ActivityNet`** *(Stage 1 s22)* | `output/pt_c1/main_s22/best.pt` | 122.39 MB | [Download](https://drive.google.com/file/d/1V158-6Ia-V30RyLHIW8-Kv9MHOWWHS8Q/view?usp=sharing) | `cdf29af4229ea600` |
| **`C1-YouCook2`** *(Cross-Domain E7)* | `output/pt_c1/e7_youcook2_main/best.pt` | 120.39 MB | [Download](https://drive.google.com/file/d/1P2yeFTnboeAbgM7e_fzfnmOPHh65aDrz/view?usp=sharing) | `3373c424ca020b95` |
| **`R1` Appearance** *(MEVA Causal)* | `output/pt_n1_part_a/r1a_app_temporal_causal.pt` | 33.76 MB | [Download](https://drive.google.com/file/d/1ENhFyUo4pawTQPjyZr9BRovoQoUST_L3/view?usp=sharing) | `90a7052b50854dda` |
| **`R1` Trajectory** *(MEVA Causal)* | `output/pt_n1_part_a/r1a_traj_only_ema.pt` | 26.23 MB | [Download](https://drive.google.com/file/d/1IBznIZCKxG9bxy6j-sT4LI4JZSAXU05U/view?usp=sharing) | `99f31718d2f6df8f` |
| **`R2` Role** *(6-class MEVA)* | `output/pt_n2/r2_late_gated_det.pt` | 23.55 MB | [Download](https://drive.google.com/file/d/1LrEOYVsjo2o3pw6HhYdujWgKP7VNdZ4o/view?usp=sharing) | `4d4ee3983321c353` |
| **`R3` Carry** *(4-attr MEVA)* | `output/pt_n2/r3_causal_temporal_det.pt` | 19.66 MB | [Download](https://drive.google.com/file/d/1pQvRnKTRoneNu1Q6bwxfhPqZNUp7xHiH/view?usp=sharing) | `78cd17ecc12ce94b` |
| **`R4` Timeline** *(Spatial Causal)* | `output/pt_n3/r4_causal_trained.pt` | 6.91 MB | [Download](https://drive.google.com/file/d/1EiccFUKbY59B_WfTPi_Js-b4byLyisJ6/view?usp=sharing) | `e85c14585d0e94ae` |
| **`C2` Event Captioner** *(Stage 3)* | `output/pt_stage3/c2_event_captioner.pt` | 3.55 MB | [Download](https://drive.google.com/file/d/1kO0zrP64DxtooZNX5HAULo0m22wkNgUe/view?usp=sharing) | `bedd28ee7aae0096` |
| **`C1-Person` Scratch BPE** *(Grammar Baseline)* | `output/pt_n4/c1_person/best.pt` | 23.45 MB | [Download](https://drive.google.com/file/d/11TNL3RXPXXzx4qYuf8_y7Y9B6DCJMK-a/view?usp=sharing) | `6ace226a81d7c031` |
| **`SHA256SUMS.txt`** | `SHA256SUMS.txt` | 1 KB | [Download](https://drive.google.com/file/d/1vbeUy0-LxVURvdxZBgW5ZsGVzVxqa8td/view?usp=sharing) | — |

---

## 3. Main Benchmark Results (Honest & Reproducible)

### A. Official CVPR 2024 UCA Test (`pycocoevalcap` + Stanford `PTBTokenizer` + Java `meteor-1.5.jar`)

| Model | Mode | B@1 | B@4 | **METEOR-1.5 (Java)** | **ROUGE-L** | **CIDEr** | Gap M-Java (CI95) |
|---|---|---:|---:|---:|---:|---:|---:|
| *SwinBERT (VidSwin, CVPR'24, 310v\*)* | Offline | 25.02 | **6.33** | **11.15** | **27.16** | **25.29** | — |
| `train_centroid` (207v) | Dummy | 15.37 | 1.32 | 10.47 | 18.27 | 0.97 | `+0.00 [-0.31, +0.31]` |
| `c1_activitynet_zeroshot` (207v) | Zero-Shot | 23.34 | 1.57 | 7.98 | 20.41 | 5.35 | `+0.91 [+0.62, +1.16]` |
| **`C1-UCA-GPT2` (Ours, 207v)** | **Causal** | **27.90** | **5.25** | **10.54** | **25.97** | **21.57** | **`+1.90 [+1.53, +2.28]`** |

**Task 2 — Causal Streaming Dense Video Captioning (Java `METEOR-1.5` + Fujita `SODA_c`):**
- *PDVC (C3D / I3D, CVPR'24 offline, 310v\*):* `B@1 8.09–8.47 | B@4 0.56–0.91 | Java-M 4.00–4.45 | CIDEr 7.65–8.86 | SODA_c 1.21–1.28`
- **`C1-UCA-GPT2` (Ours, Causal Streaming, 207v):** `Loc F1 23.07 | B@1 6.98 | B@4 1.35 | Java-M 2.72 | ROUGE-L 6.80 | CIDEr 5.55 | SODA_c (Fujita Java) 7.40 | SODA_c (IoU×M Java) 3.44`

> **Mandatory Disclosure:** Kaggle mirror `alirakhmaev/ucf-crime-full` covers `207/310` UCA test videos (`1,669/4,331` human events, omitting `103` `Normal_Videos_*`), whereas `SwinBERT`/`PDVC` CVPR'24 report on all `310` videos. On Task 2, our causal streaming detector trails offline `PDVC` on Java `METEOR-1.5` (`2.72 vs 4.00–4.45`) and `CIDEr` (`5.55 vs 7.65–8.86`).

![Official CVPR 2024 UCA Java Benchmark](figures/fig5_uca_official_java_benchmark.png)

### B. Stage 2 Structured Heads on MEVA Unseen Cameras (`test_new_camera`, 5 Unseen Cams, `N = 5,011`)

| Head | Setup | Top-1 Acc | Macro-F1 | Additional Metric |
|---|---|---:|---:|---|
| **`R1` Action (Pre-registered 22-cl)** | 100% cov | 58.13% | 38.80% | GT ceiling `70.6% / 54.9%` |
| **`R1` Action (9-cl Non-overlapping)** | 100% cov | **79.37%** | **70.37%** | AURC = **`7.17`** |
| **`R1` Action (9-cl Selective `τ=0.510`)** | 72.0% cov | **88.77%** | **80.30%** | Mean Diag = `78.32%` |
| **`R2` Person-Object Role (6-cl)** | 100% cov | **78.11%** | **71.84%** | GT ceiling `80.4%` F1 |
| **`R3` Carry Attributes (4-attr)** | Multi-label | — | **67.50%** | **Macro-AUROC = `95.78%`** |

### C. Stage 2 N4-v2 — `C1-Person-GPT2` (3 Seeds, 6-Domain Holdout `N = 242`)

- **ROUGE-L:** `55.65 ± 0.44` | **BLEU-4:** `32.27 ± 0.37` | **Grounding Gap RL:** `+15.69 ± 0.21`
- **Grammar Defect Rate:** **`0.14% ± 0.19%`** (eliminating scratch-BPE defects such as `"liquid shirt"`, `"holding a small"`)
- **Clarity Acc:** `80.17%` (`+3.72 pp`) | **Privacy Violations:** `0` | **Latency:** **`20.09 ms/person`** (30.9× faster than offline `Qwen3-VL-8B` teacher)

![Qualitative and Failure Cases](figures/fig10_qualitative_and_failure_cases.png)

---

## 4. Quickstart

### Run Live v2 on a local video

```bash
python -m pip install -r requirements.txt
python -m scripts.download_weights --preset live
```

Start Python from the repository root after downloading. Replace the example path with a local video. Use `device="cpu"` for a CPU check.

```python
from pathlib import Path
from online_lvc_pt.live_pipeline import LivePerPersonPipeline

pipeline = LivePerPersonPipeline(device="cuda")
print(pipeline.describe_config())
result = pipeline.process_video_stream(Path("example.mp4"), max_seconds=30)
print(result)
```

### Run the original web demo (`http://127.0.0.1:8010/`)
```bash
python -m pip install -r requirements.txt
python -m scripts.download_weights --preset legacy-live
python -m scripts.run_pt_live_demo --host 127.0.0.1 --port 8010 --auto-start path/to/video.mp4
```

[REST, MJPEG, RTSP and webcam integration guide](docs/API_INTEGRATION.md)

### Train the Live v2 heads

The script behind each released checkpoint, the run order and the data you need to supply are listed in [docs/TRAINING.md](docs/TRAINING.md) (Vietnamese).

### Run Unit Tests (Causality, Decoding, Official Java `METEOR-1.5`)
```bash
pytest -q tests/test_pt_n4_c1_person.py tests/test_pt_pycocoevalcap_java.py
```

---

## 5. Complete Publication Figure Suite (`figures/`, 300 DPI)

- **Architecture, Pipeline & Datasets:** `fig7_system_architecture_and_pipeline.png`, `fig8_offline_distillation_and_causal_adapter.png`, `fig9_dataset_setup_and_splits.png`
- **Training, Ablations & Fine-Tuning:** `fig1_stage1_c1_training_curves.png`, `fig2_stage1_ablations_and_e8_decoding.png`, `fig3_stage2_n1_n2_structured_progression.png`, `fig4_stage2_n4_c1_person_gpt2_finetuning.png`
- **Benchmarks, Audits & Edge Efficiency:** `fig5_uca_official_java_benchmark.png`, `fig6_metric_audit_and_edge_latency.png`, `fig10_qualitative_and_failure_cases.png`, `fig11_risk_coverage_and_calibration.png`, `fig12_causal_streaming_timeline.png`
- **Confusion Matrices (MEVA Unseen Cameras):** `cm_r1_9class_full_test.png`, `cm_r1_9class_selective_test.png`, `cm_r2_6class_test_new_camera.png`, `cm_r3_4attr_test_new_camera.png`, `cm_r1_22class_test_new_camera.png` (Appendix)

## License

Apache License 2.0 (see [LICENSE](LICENSE)). All pretrained infrastructure weights (`CLIP ViT-L/14` MIT, `D-FINE-M` Apache-2.0, `distilgpt2` Apache-2.0, `Qwen3-VL-8B-Instruct` Apache-2.0 offline teacher) carry permissive licenses with zero AGPL components.
