# Bilingual patching stability: exploratory results

Gemma 2 2B; 33 source pairs, two disjoint seed cohorts (16/17), two prompt templates. All frozen samples were retained after raw behavior checks. The two templates reuse the same source pairs; bootstrap resamples IDs as clusters. Ranking uses mean absolute clean-minus-patched effect; signed effects are reported separately. 95% percentile intervals use 2,000 paired ID draws.

| Group | Source pairs | EN/ZH Spearman [95% CI] | Top-5 overlap [95% CI] | EN greedy flip | ZH greedy flip |
|---|---:|---:|---:|---:|---:|
| pooled | 33 | 0.89 [0.80, 0.91] | 3 [3.00, 4.00] | 0.97 | 0.98 |
| original | 33 | 0.83 [0.71, 0.87] | 3 [2.00, 4.00] | 1.00 | 1.00 |
| framed | 33 | 0.86 [0.75, 0.89] | 3 [2.00, 4.00] | 0.94 | 0.97 |
| s11 | 16 | 0.88 [0.73, 0.89] | 3 [1.00, 4.00] | 0.94 | 1.00 |
| s11_original | 16 | 0.85 [0.61, 0.87] | 3 [1.00, 4.00] | 1.00 | 1.00 |
| s11_framed | 16 | 0.83 [0.63, 0.87] | 3 [1.00, 4.00] | 0.88 | 1.00 |
| s29 | 17 | 0.82 [0.70, 0.86] | 3 [2.00, 4.00] | 1.00 | 0.97 |
| s29_original | 17 | 0.79 [0.51, 0.85] | 3 [2.00, 4.00] | 1.00 | 1.00 |
| s29_framed | 17 | 0.80 [0.61, 0.85] | 3 [2.00, 4.00] | 1.00 | 0.94 |

## Signed effects at layer 25

Positive clean-minus-patched means the corrupted-source patch lowers the clean answer margin. This is damage to the clean run, not restoration.
- pooled: EN -0.271 [-0.409, -0.152], ZH 0.134 [-0.006, 0.261].
- original: EN -0.314 [-0.447, -0.193], ZH 0.146 [0.011, 0.271].
- framed: EN -0.227 [-0.383, -0.095], ZH 0.123 [-0.023, 0.252].
- s11: EN -0.250 [-0.391, -0.141], ZH 0.109 [-0.125, 0.332].
- s11_original: EN -0.273 [-0.414, -0.156], ZH 0.113 [-0.113, 0.340].
- s11_framed: EN -0.227 [-0.383, -0.094], ZH 0.105 [-0.148, 0.332].
- s29: EN -0.290 [-0.529, -0.088], ZH 0.158 [0.015, 0.290].
- s29_original: EN -0.353 [-0.566, -0.147], ZH 0.176 [0.044, 0.309].
- s29_framed: EN -0.228 [-0.485, -0.007], ZH 0.140 [-0.007, 0.294].

Full per-layer signed effects and intervals, and control point estimates, are in summary.json. Source pair selection used one model and raw behavior, so results do not generalize to unselected prompts or other models. Thirty-three source pairs are too few for a strong cross-language mechanism claim.

Pooled layer-25 EN minus ZH signed effect: -0.405 [-0.555, -0.248]. English and Chinese effects have opposite signs here, so rank similarity does not establish a shared directional mechanism.
Pooled Top-5 layers: EN [17, 20, 18, 25, 22]; ZH [18, 25, 24, 17, 15].
Pooled pairwise behavior flip rates: EN 1.00; ZH 0.98.
