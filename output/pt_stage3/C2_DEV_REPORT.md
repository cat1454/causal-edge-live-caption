# Stage 3 — C2 Evidence-Grounded Per-Person Captioner Report (MEVA Unseen Cameras)

- Train Event Table rows: `10355` | Eval unseen-camera rows: `500` | Params: `0.93M` | Vocab: `77`
- Strict autoregressive causality: `max_causality_diff = 0.0e+00`, `‖ΔW‖₂ = 99.7 > 0`.

| Method | ROUGE-L | BLEU-4 | Faithful % | Unsupported Details | Privacy Violations | Unclear Calib % | Fallback % | ms / caption |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `template_baseline` | **100.00** | **100.00** | **100.00%** | **0** | **0** | 100.0% | 0.0% | 0.91 ms |
| `c2_neural_raw` | **100.00** | **100.00** | **100.00%** | **0** | **0** | 100.0% | 0.0% | 82.59 ms |
| `c2_neural_verified` | **100.00** | **100.00** | **100.00%** | **0** | **0** | 100.0% | 0.0% | 85.44 ms |
