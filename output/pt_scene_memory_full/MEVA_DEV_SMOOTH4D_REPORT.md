# Approach #4 Full MEVA Dev Ablation — Smooth Bounded `4D` Scene-Zone Memory (`0` Test Touch)

- **Dev Gate Status:** `PASS -> LOCKED FOR ONE-SHOT TEST` (`winner=D2_smooth4d_camstream_drop25`, `max_causality_diff=0.0e+00`)
- **3-Seed Stability (`[20261202, 11, 22]`):**
  - `B0_v2e_baseline`: Top-1 **`54.48 ± 0.43%`**, Macro-F1 **`41.28 ± 0.45%`**
  - `D2_smooth4d_camstream_drop25` (`camstream`): Top-1 **`55.88 ± 0.70%`**, Macro-F1 **`41.97 ± 0.76%`** (per-seed ΔF1: `[1.19, 0.58, 0.28]`)
  - `D2_smooth4d_camstream_drop25` (`cold_start scene=0`): Top-1 **`55.48 ± 0.40%`**, Macro-F1 **`41.89 ± 0.62%`**

## 1. Main Dev Ablation (Seed 20261202, 5 Unseen Dev Cameras / 6,006 Events)

| Variant | Regime | Top-1% | Macro-F1% | ΔTop-1 (CI95) | ΔF1 (CI95) | ECE | Small Top-1/F1 | G509 | G639 |
|---|---|---:|---:|---|---|---:|---|---:|---:|
| `B0_v2e_baseline` | `camstream` | **54.98** | **41.84** | — | — | 0.0630 | 42.77 / 28.86 | 56.16 | 31.73 |
| `D1_smooth4d_video_drop25` | `cold_start` | **55.31** | **41.74** | +0.33 `[-0.49, +1.19]` | -0.10 `[-1.01, +0.92]` | 0.0402 | 43.98 / 27.76 | 56.16 | 28.93 |
| `D1_smooth4d_video_drop25` | `per_video` | **56.28** | **42.49** | +1.30 `[+0.42, +2.19]` | +0.65 `[-0.33, +1.69]` | 0.0479 | 43.37 / 27.92 | 56.65 | 31.33 |
| `D1_smooth4d_video_drop25` | `camstream` | **56.19** | **42.28** | +1.22 `[+0.40, +2.06]` | +0.43 `[-0.51, +1.51]` | 0.0480 | 43.98 / 27.76 | 57.14 | 32.13 |
| `D2_smooth4d_camstream_drop25` | `cold_start` | **55.99** | **42.76** | +1.02 `[+0.00, +2.02]` | +0.92 `[-0.21, +2.13]` | 0.0415 | 45.18 / 30.64 | 60.59 | 34.00 |
| `D2_smooth4d_camstream_drop25` | `per_video` | **56.48** | **43.03** | +1.50 `[+0.48, +2.54]` | +1.19 `[+0.07, +2.34]` | 0.0463 | 45.18 / 30.82 | 60.10 | 35.73 |
| `D2_smooth4d_camstream_drop25` | `camstream` | **56.83** | **43.03** | +1.85 `[+0.80, +2.87]` | +1.18 `[+0.09, +2.36]` | 0.0522 | 45.18 / 30.18 | 62.56 | 36.53 |
| `D3_smooth4d_camstream_drop40` | `cold_start` | **54.50** | **41.50** | -0.48 `[-1.27, +0.33]` | -0.34 `[-1.23, +0.64]` | 0.0331 | 43.37 / 28.93 | 57.14 | 29.07 |
| `D3_smooth4d_camstream_drop40` | `per_video` | **54.76** | **41.49** | -0.22 `[-1.02, +0.59]` | -0.35 `[-1.23, +0.57]` | 0.0364 | 42.77 / 28.62 | 55.67 | 29.47 |
| `D3_smooth4d_camstream_drop40` | `camstream` | **54.90** | **41.76** | -0.08 `[-0.86, +0.71]` | -0.08 `[-1.00, +0.95]` | 0.0379 | 43.37 / 28.98 | 57.64 | 29.73 |

## 2. Top Per-Class Macro-F1 Gains & Regressions (Winner vs B0)

| Class | B0 F1% | Winner F1% | ΔF1 |
|---|---:|---:|---:|
| `person_picks_up_object` | 34.15 | 40.66 | **+6.51** |
| `person_closes_vehicle_door` | 21.78 | 27.78 | **+6.00** |
| `person_opens_vehicle_door` | 28.93 | 34.18 | **+5.25** |
| `person_rides_bicycle` | 85.11 | 90.00 | **+4.89** |
| `person_enters_scene_through_structure` | 61.65 | 65.43 | **+3.78** |
| `person_talks_to_person` | 55.90 | 59.36 | **+3.46** |
| `person_puts_down_object` | 41.16 | 40.25 | **-0.91** |
| `person_carries_heavy_object` | 42.72 | 39.25 | **-3.47** |
| `person_enters_vehicle` | 42.11 | 38.10 | **-4.01** |
| `person_exits_vehicle` | 38.55 | 34.48 | **-4.07** |
