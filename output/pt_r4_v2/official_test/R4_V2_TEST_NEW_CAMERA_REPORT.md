# Official ONE-SHOT Test (`test_new_camera`) — `R4 v2` (`R1 v3 + R2 + R3` Matched Causal State & Boundary Model)

- **Test Split:** `5,011` events across 5 unseen test cameras `['G326', 'G340', 'G341', 'G420', 'G423']` (`0` camera overlap)
- **Strict Causality:** `max_causality_diff = 0.0e+00` | **OOF-Locked Thresholds:** `tau_b = 0.625`, `tau_u = 0.560`
- **Protocol Disclosure:** Reports BOTH `stitched_ep12` (apples-to-apples with N3 dev protocol) and `full_video_stream` (unchunked 5-minute video timelines with zero internal resets), plus explicit audit of `r4_v1_mismatched` vs `r4_v2_retrained`.

### 1. Protocol A: Stitched Variable-Duration Episodes (`max_events=12`) (`542` timelines / `32866` ticks)

| Method | Bound-F1 (±1) | Bound-F1 (±2) | Step Top-1 | Step Macro-F1 | Flicker ↓ | Seg Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `raw_r1_argmax` | **52.27%** | **55.67%** | **47.11%** | **34.66%** | **20.27%** | 1.86x |
| `causal_median_w3` | **56.89%** | **61.89%** | **43.17%** | **31.03%** | **18.71%** | 1.29x |
| `causal_median_w5` | **23.61%** | **58.93%** | **40.37%** | **28.14%** | **16.19%** | 1.08x |
| `causal_ema_hysteresis` | **37.48%** | **57.74%** | **42.29%** | **29.62%** | **11.44%** | 0.80x |
| `r4_v1_mismatched` | **81.15%** | **82.20%** | **44.63%** | **32.32%** | **9.36%** | 0.76x |
| `r4_v2_no_pool` | **86.82%** | **89.01%** | **53.75%** | **34.35%** | **13.69%** | 0.87x |
| `r4_v2_retrained` | **86.82%** | **89.01%** | **50.40%** | **31.66%** | **6.84%** | 0.87x |

- **r4_v2_retrained vs raw_r1_argmax**: ΔBound-F1(±1) `+34.56 pp` `[+33.47, +35.52]` | ΔStep-Acc `+3.30 pp` `[+2.02, +4.57]` | ΔFlicker `-13.43 pp` `[-14.24, -12.57]`
- **r4_v2_retrained vs causal_median_w3**: ΔBound-F1(±1) `+29.93 pp` `[+28.87, +31.10]` | ΔStep-Acc `+7.24 pp` `[+5.96, +8.40]` | ΔFlicker `-11.87 pp` `[-12.40, -11.24]`
- **r4_v2_retrained vs causal_ema_hysteresis**: ΔBound-F1(±1) `+49.34 pp` `[+47.66, +50.96]` | ΔStep-Acc `+8.11 pp` `[+6.89, +9.35]` | ΔFlicker `-4.60 pp` `[-4.98, -4.18]`
- **r4_v2_retrained vs r4_v1_mismatched**: ΔBound-F1(±1) `+5.67 pp` `[+4.71, +6.70]` | ΔStep-Acc `+5.77 pp` `[+4.57, +7.01]` | ΔFlicker `-2.51 pp` `[-2.98, -2.03]`
- **OOF `unknown` Abstention (`tau=0.560`):** Coverage `43.7%` → Selective Step Top-1 **`73.84%`**

### 2. Protocol B: Full Unchunked Video Streams (`max_events=all`) (`272` timelines / `32947` ticks)

| Method | Bound-F1 (±1) | Bound-F1 (±2) | Step Top-1 | Step Macro-F1 | Flicker ↓ | Seg Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `raw_r1_argmax` | **53.73%** | **57.23%** | **47.12%** | **34.67%** | **20.27%** | 1.85x |
| `causal_median_w3` | **58.44%** | **63.47%** | **43.12%** | **30.98%** | **19.01%** | 1.26x |
| `causal_median_w5` | **24.25%** | **60.61%** | **40.23%** | **27.97%** | **16.42%** | 1.05x |
| `causal_ema_hysteresis` | **37.86%** | **58.67%** | **42.22%** | **29.56%** | **11.68%** | 0.76x |
| `r4_v1_mismatched` | **78.08%** | **78.95%** | **44.24%** | **31.94%** | **8.87%** | 0.69x |
| `r4_v2_no_pool` | **82.78%** | **84.51%** | **53.58%** | **33.41%** | **13.92%** | 0.78x |
| `r4_v2_retrained` | **82.78%** | **84.51%** | **49.48%** | **29.42%** | **6.39%** | 0.78x |

- **r4_v2_retrained vs raw_r1_argmax**: ΔBound-F1(±1) `+29.05 pp` `[+27.71, +30.44]` | ΔStep-Acc `+2.36 pp` `[+1.11, +3.74]` | ΔFlicker `-13.88 pp` `[-14.76, -12.99]`
- **r4_v2_retrained vs causal_median_w3**: ΔBound-F1(±1) `+24.34 pp` `[+22.93, +25.94]` | ΔStep-Acc `+6.36 pp` `[+5.08, +7.74]` | ΔFlicker `-12.62 pp` `[-13.25, -11.94]`
- **r4_v2_retrained vs causal_ema_hysteresis**: ΔBound-F1(±1) `+44.92 pp` `[+43.01, +46.89]` | ΔStep-Acc `+7.26 pp` `[+5.95, +8.69]` | ΔFlicker `-5.29 pp` `[-5.76, -4.82]`
- **r4_v2_retrained vs r4_v1_mismatched**: ΔBound-F1(±1) `+4.70 pp` `[+3.72, +5.76]` | ΔStep-Acc `+5.23 pp` `[+4.13, +6.47]` | ΔFlicker `-2.48 pp` `[-2.94, -2.00]`
- **OOF `unknown` Abstention (`tau=0.560`):** Coverage `41.3%` → Selective Step Top-1 **`74.30%`**
