# Activation Patching Analysis

- Units: 338 (26 layers × 13 token positions)
- Prompts: 100
- Score range: 0.00000000–0.52875000
- Top-10 cumulative coverage: 12.01%
- Top-20 cumulative coverage: 20.33%
- Units needed for coverage: 50%=75, 80%=190, 90%=242, 95%=272

## Top-20 units

| Rank | Layer | Position | Score | Cumulative coverage |
|---:|---:|---:|---:|---:|
| 1 | 17 | 2 | 0.52875000 | 2.17% |
| 2 | 18 | 2 | 0.35375000 | 3.61% |
| 3 | 16 | 2 | 0.32375000 | 4.94% |
| 4 | 25 | 12 | 0.29250000 | 6.14% |
| 5 | 0 | 2 | 0.25875000 | 7.20% |
| 6 | 17 | 0 | 0.24875000 | 8.22% |
| 7 | 19 | 2 | 0.23250000 | 9.17% |
| 8 | 24 | 12 | 0.23250000 | 10.12% |
| 9 | 15 | 2 | 0.23000000 | 11.06% |
| 10 | 21 | 2 | 0.23000000 | 12.01% |
| 11 | 0 | 8 | 0.22875000 | 12.94% |
| 12 | 6 | 2 | 0.22500000 | 13.86% |
| 13 | 22 | 12 | 0.21125000 | 14.73% |
| 14 | 20 | 8 | 0.20625000 | 15.57% |
| 15 | 17 | 8 | 0.20000000 | 16.39% |
| 16 | 0 | 0 | 0.19875000 | 17.21% |
| 17 | 4 | 2 | 0.19875000 | 18.02% |
| 18 | 20 | 12 | 0.19750000 | 18.83% |
| 19 | 18 | 0 | 0.18625000 | 19.59% |
| 20 | 7 | 2 | 0.17875000 | 20.33% |

## Position 12 semantics

Across 100 prompt pairs (200 clean/corrupted sequences):
- Last prompt token: 200/200
- Equals answer_position: 200/200
- Padding token: 0/200
- Punctuation/symbol token: 0/200
- Unique clean decoded tokens: 1 — ' to'
- Unique corrupted decoded tokens: 1 — ' to'

The model logits at `answer_position` predict the following answer token. Therefore, when position 12 equals both `answer_position` and the last prompt token, it represents the final context token used to predict the answer; it is not the answer token itself.

### First 10 prompt pairs

| Prompt | Variant | Length | Answer pos | Token piece | Decoded | Last | Padding | Punctuation |
|---|---|---:|---:|---|---|---|---|---|
| ioi_0419 | clean | 15 | 14 | `▁to` | `' to'` | True | False | False |
| ioi_0419 | corrupted | 15 | 14 | `▁to` | `' to'` | True | False | False |
| ioi_0459 | clean | 16 | 15 | `▁to` | `' to'` | True | False | False |
| ioi_0459 | corrupted | 16 | 15 | `▁to` | `' to'` | True | False | False |
| ioi_0130 | clean | 16 | 15 | `▁to` | `' to'` | True | False | False |
| ioi_0130 | corrupted | 16 | 15 | `▁to` | `' to'` | True | False | False |
| ioi_0431 | clean | 15 | 14 | `▁to` | `' to'` | True | False | False |
| ioi_0431 | corrupted | 15 | 14 | `▁to` | `' to'` | True | False | False |
| ioi_0370 | clean | 15 | 14 | `▁to` | `' to'` | True | False | False |
| ioi_0370 | corrupted | 15 | 14 | `▁to` | `' to'` | True | False | False |
| ioi_0026 | clean | 15 | 14 | `▁to` | `' to'` | True | False | False |
| ioi_0026 | corrupted | 15 | 14 | `▁to` | `' to'` | True | False | False |
| ioi_0201 | clean | 15 | 14 | `▁to` | `' to'` | True | False | False |
| ioi_0201 | corrupted | 15 | 14 | `▁to` | `' to'` | True | False | False |
| ioi_0056 | clean | 15 | 14 | `▁to` | `' to'` | True | False | False |
| ioi_0056 | corrupted | 15 | 14 | `▁to` | `' to'` | True | False | False |
| ioi_0366 | clean | 15 | 14 | `▁to` | `' to'` | True | False | False |
| ioi_0366 | corrupted | 15 | 14 | `▁to` | `' to'` | True | False | False |
| ioi_0108 | clean | 15 | 14 | `▁to` | `' to'` | True | False | False |
| ioi_0108 | corrupted | 15 | 14 | `▁to` | `' to'` | True | False | False |
