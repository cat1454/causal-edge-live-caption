# E8 Dev Decoding Report (dev only — test not run)

- Checkpoint: `output\pt_c1\main_s22\best.pt` (epoch `3`, window `32.0s`)
- Dev videos: `500`
- Train vocabulary: `10497` pieces (`sha256=1aba226d5583f63e...`, saved to `output\pt_e8\train_vocab.json`)
- Greedy sanity check vs `payload['row']`: `ok=True`
- Decision rule: Accept a variant if dev LS-METEOR >= greedy LS-METEOR, dev gap METEOR >= greedy gap METEOR - 0.2, and invented-word rate < greedy invented-word rate. Among accepted variants choose the highest LS-METEOR (ties broken by lower ms/emission); if none is accepted, keep greedy.
- **Chosen variant:** `beam3+vocab+norepeat3`

| Variant | LS B1*/M/RL | Shuf B1*/M/RL | Gap B1*/M/RL | Gap M CI95 | Uniq | Inv % | Rep3 % | Flicker % | FB | ms/emit | Acc |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `greedy` | 22.12/11.58/24.09 | 14.39/6.18/16.39 | 7.73/5.40/7.70 | [4.85, 5.97] | 0.6861 | 10.73% | 10.43% | 71.99% | 0 | 3.258 | no |
| `greedy+vocab` | 22.12/11.58/24.10 | 14.40/6.19/16.39 | 7.71/5.39/7.71 | [4.85, 5.96] | 0.6833 | 0.00% | 10.60% | 71.76% | 0 | 3.926 | yes |
| `greedy+norepeat3` | 22.21/11.63/24.15 | 14.41/6.19/16.39 | 7.79/5.44/7.77 | [4.90, 6.02] | 0.6877 | 11.12% | 0.07% | 72.15% | 0 | 3.761 | no |
| `greedy+vocab+norepeat3` | 22.21/11.64/24.17 | 14.43/6.20/16.39 | 7.78/5.43/7.78 | [4.90, 6.01] | 0.6844 | 0.02% | 0.06% | 71.87% | 3 | 3.720 | yes |
| `beam3+vocab+norepeat3` | 22.65/11.80/24.73 | 14.30/6.28/16.23 | 8.35/5.51/8.50 | [4.96, 6.06] | 0.5926 | 0.00% | 0.05% | 64.45% | 5 | 11.060 | yes |
