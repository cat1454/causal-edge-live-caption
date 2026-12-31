# MEVA Official ONE-SHOT Test (`test_new_camera`) — R1 v3 (`SAHI + ViTPose + Smooth 4D Scene-Zone Memory`)

- **Checkpoint:** `D2_smooth4d_camstream_drop25` | **Events:** `5011` across `291` videos / 5 unseen test cameras `['G326', 'G340', 'G341', 'G420', 'G423']`
- **Strict Causality:** `v2=0.0e+00`, `v3=0.0e+00` | **Zero camera overlap verified.**

## 1. Overall & Regime Comparison vs Locked `R1 v2`

| Model / Regime | Top-1% | Macro-F1% | ΔTop-1 (CI95) | ΔF1 (CI95) | Small Top-1/F1 | ECE | G326 | G340 | G341 | G420 | G423 |
|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| `r1_v2_baseline` | **61.35** | **48.36** | — | — | 42.79 / 38.01 | 0.1340 | 57.81 | 41.18 | 59.89 | 74.82 | 64.84 |
| `r1_v3_cold_start` | **62.16** | **48.65** | +0.82 `[-0.08, +1.73]` | +0.29 `[-1.54, +1.80]` | 41.38 / 36.33 | 0.1013 | 62.47 | 40.77 | 58.85 | 76.00 | 66.48 |
| `r1_v3_per_video` | **62.48** | **48.75** | +1.14 `[+0.25, +2.08]` | +0.38 `[-1.48, +1.93]` | 41.22 / 36.36 | 0.1026 | 62.19 | 40.22 | 59.01 | 76.36 | 67.36 |
| `r1_v3_camstream` | **62.58** | **48.98** | +1.24 `[+0.35, +2.16]` | +0.62 `[-1.22, +2.16]` | 41.38 / 37.29 | 0.1029 | 63.01 | 40.22 | 58.93 | 76.24 | 67.58 |
