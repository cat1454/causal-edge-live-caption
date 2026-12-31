# Phase 0.1 — `R4 v2` Retrained on `R1 v3` OOF (`SAHI + ViTPose + Smooth 4D`) — MEVA Dev Report

- **Dev Gate:** `PASS` | `max_causality_diff = 0.0e+00` | `‖ΔW‖₂ = 54.8`
- **OOF Thresholds:** `boundary_thresh = 0.625` | `unknown_thresh = 0.560`

### 1. Protocol A: Stitched Variable-Duration Episodes (`max_events=12`, N3 Reference) (`620` timelines / `40697` ticks)

| Method | Bound-F1 (±1) | Bound-F1 (±2) | Step Top-1 | Step Macro-F1 | Flicker ↓ | Seg Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `raw_r1_argmax` | **54.52%** | **57.01%** | **47.12%** | **34.09%** | **19.91%** | 1.96x |
| `causal_median_w3` | **60.53%** | **64.36%** | **43.67%** | **31.49%** | **19.89%** | 1.40x |
| `causal_median_w5` | **23.73%** | **63.41%** | **41.12%** | **29.04%** | **17.50%** | 1.19x |
| `causal_ema_hysteresis` | **39.39%** | **61.29%** | **42.15%** | **28.50%** | **11.80%** | 0.84x |
| `r4_v1_mismatched` | **87.01%** | **87.51%** | **47.51%** | **33.18%** | **10.28%** | 0.83x |
| `r4_v2_no_pool` | **90.87%** | **92.36%** | **52.12%** | **34.07%** | **15.02%** | 0.91x |
| `r4_v2_retrained` | **90.87%** | **92.36%** | **49.65%** | **31.68%** | **7.61%** | 0.91x |

- **r4_v2_retrained vs raw_r1_argmax**: ΔBound-F1(±1) `+36.35 pp` `[+35.53, +37.21]` | ΔStep-Acc `+2.53 pp` `[+1.12, +3.89]` | ΔFlicker `-12.30 pp` `[-12.93, -11.66]`
- **r4_v2_retrained vs causal_median_w3**: ΔBound-F1(±1) `+30.34 pp` `[+29.25, +31.56]` | ΔStep-Acc `+5.98 pp` `[+4.55, +7.35]` | ΔFlicker `-12.28 pp` `[-12.83, -11.62]`
- **r4_v2_retrained vs causal_ema_hysteresis**: ΔBound-F1(±1) `+51.48 pp` `[+49.93, +53.15]` | ΔStep-Acc `+7.50 pp` `[+5.91, +8.85]` | ΔFlicker `-4.19 pp` `[-4.66, -3.69]`
- **r4_v2_retrained vs r4_v1_mismatched**: ΔBound-F1(±1) `+3.86 pp` `[+3.12, +4.75]` | ΔStep-Acc `+2.14 pp` `[+0.90, +3.37]` | ΔFlicker `-2.67 pp` `[-3.11, -2.24]`
- **OOF `unknown` Abstention (`tau=0.560`):** Coverage `44.8%` → Selective Step Top-1 **`72.67%`**

### 2. Protocol B: Full Unchunked Video Streams (`max_events=all`, 0 Internal Resets) (`257` timelines / `40756` ticks)

| Method | Bound-F1 (±1) | Bound-F1 (±2) | Step Top-1 | Step Macro-F1 | Flicker ↓ | Seg Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `raw_r1_argmax` | **56.12%** | **58.64%** | **47.10%** | **34.07%** | **19.92%** | 1.95x |
| `causal_median_w3` | **62.18%** | **66.14%** | **43.61%** | **31.43%** | **20.27%** | 1.36x |
| `causal_median_w5` | **24.34%** | **65.24%** | **40.90%** | **28.82%** | **17.73%** | 1.14x |
| `causal_ema_hysteresis` | **39.68%** | **62.26%** | **42.30%** | **28.60%** | **12.02%** | 0.80x |
| `r4_v1_mismatched` | **80.86%** | **81.23%** | **46.40%** | **32.11%** | **10.02%** | 0.71x |
| `r4_v2_no_pool` | **83.19%** | **84.11%** | **51.61%** | **33.48%** | **14.35%** | 0.76x |
| `r4_v2_retrained` | **83.19%** | **84.11%** | **47.50%** | **29.26%** | **6.77%** | 0.76x |

- **r4_v2_retrained vs raw_r1_argmax**: ΔBound-F1(±1) `+27.07 pp` `[+25.36, +28.86]` | ΔStep-Acc `+0.40 pp` `[-1.03, +1.92]` | ΔFlicker `-13.15 pp` `[-13.84, -12.43]`
- **r4_v2_retrained vs causal_median_w3**: ΔBound-F1(±1) `+21.01 pp` `[+18.86, +23.31]` | ΔStep-Acc `+3.89 pp` `[+2.46, +5.38]` | ΔFlicker `-13.50 pp` `[-14.16, -12.78]`
- **r4_v2_retrained vs causal_ema_hysteresis**: ΔBound-F1(±1) `+43.51 pp` `[+41.05, +46.19]` | ΔStep-Acc `+5.20 pp` `[+3.67, +6.59]` | ΔFlicker `-5.25 pp` `[-5.81, -4.60]`
- **r4_v2_retrained vs r4_v1_mismatched**: ΔBound-F1(±1) `+2.33 pp` `[+1.38, +3.40]` | ΔStep-Acc `+1.10 pp` `[-0.27, +2.49]` | ΔFlicker `-3.25 pp` `[-3.65, -2.85]`
- **OOF `unknown` Abstention (`tau=0.560`):** Coverage `42.0%` → Selective Step Top-1 **`70.58%`**
