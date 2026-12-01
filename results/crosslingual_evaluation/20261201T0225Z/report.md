# Method B MLP end-position comparison

Scores are projected to `(layer, end)`: A/C use each task prompt’s answer position; B uses its single answer-relative position, documented as the last input token. Every comparison has 26 layers. This is descriptive because the methods used different task samples. Pilot, followup, and heldout are separate batches and were not pooled.

## Fixed condition: A/B/C rankings at end position

| Condition | B batch | Pair | Spearman | Kendall tau-b | k | Common layers | Jaccard | Disagreement |
|---|---|---|---:|---:|---:|---:|---:|---:|
| en | pilot | A_vs_B | 0.7968 | 0.6173 | 5 (n=5) | 3 | 0.4286 | 0.5714 |
| en | pilot | A_vs_B | 0.7968 | 0.6173 | 10 (n=10) | 9 | 0.8182 | 0.1818 |
| en | pilot | A_vs_B | 0.7968 | 0.6173 | 20 (n=20) | 17 | 0.7391 | 0.2609 |
| en | pilot | A_vs_C | 0.7409 | 0.5446 | 5 (n=5) | 3 | 0.4286 | 0.5714 |
| en | pilot | A_vs_C | 0.7409 | 0.5446 | 10 (n=10) | 9 | 0.8182 | 0.1818 |
| en | pilot | A_vs_C | 0.7409 | 0.5446 | 20 (n=20) | 16 | 0.6667 | 0.3333 |
| en | pilot | B_vs_C | 0.8085 | 0.6363 | 5 (n=5) | 4 | 0.6667 | 0.3333 |
| en | pilot | B_vs_C | 0.8085 | 0.6363 | 10 (n=10) | 8 | 0.6667 | 0.3333 |
| en | pilot | B_vs_C | 0.8085 | 0.6363 | 20 (n=20) | 17 | 0.7391 | 0.2609 |
| en | followup | A_vs_B | 0.8317 | 0.6659 | 5 (n=5) | 3 | 0.4286 | 0.5714 |
| en | followup | A_vs_B | 0.8317 | 0.6659 | 10 (n=10) | 8 | 0.6667 | 0.3333 |
| en | followup | A_vs_B | 0.8317 | 0.6659 | 20 (n=20) | 18 | 0.8182 | 0.1818 |
| en | followup | A_vs_C | 0.7409 | 0.5446 | 5 (n=5) | 3 | 0.4286 | 0.5714 |
| en | followup | A_vs_C | 0.7409 | 0.5446 | 10 (n=10) | 9 | 0.8182 | 0.1818 |
| en | followup | A_vs_C | 0.7409 | 0.5446 | 20 (n=20) | 16 | 0.6667 | 0.3333 |
| en | followup | B_vs_C | 0.8135 | 0.6342 | 5 (n=5) | 3 | 0.4286 | 0.5714 |
| en | followup | B_vs_C | 0.8135 | 0.6342 | 10 (n=10) | 9 | 0.8182 | 0.1818 |
| en | followup | B_vs_C | 0.8135 | 0.6342 | 20 (n=20) | 17 | 0.7391 | 0.2609 |
| en | heldout | A_vs_B | 0.8301 | 0.6656 | 5 (n=5) | 3 | 0.4286 | 0.5714 |
| en | heldout | A_vs_B | 0.8301 | 0.6656 | 10 (n=10) | 9 | 0.8182 | 0.1818 |
| en | heldout | A_vs_B | 0.8301 | 0.6656 | 20 (n=20) | 18 | 0.8182 | 0.1818 |
| en | heldout | A_vs_C | 0.7409 | 0.5446 | 5 (n=5) | 3 | 0.4286 | 0.5714 |
| en | heldout | A_vs_C | 0.7409 | 0.5446 | 10 (n=10) | 9 | 0.8182 | 0.1818 |
| en | heldout | A_vs_C | 0.7409 | 0.5446 | 20 (n=20) | 16 | 0.6667 | 0.3333 |
| en | heldout | B_vs_C | 0.9098 | 0.7647 | 5 (n=5) | 3 | 0.4286 | 0.5714 |
| en | heldout | B_vs_C | 0.9098 | 0.7647 | 10 (n=10) | 10 | 1.0000 | 0.0000 |
| en | heldout | B_vs_C | 0.9098 | 0.7647 | 20 (n=20) | 18 | 0.8182 | 0.1818 |
| zh | pilot | A_vs_B | 0.5267 | 0.3844 | 5 (n=5) | 3 | 0.4286 | 0.5714 |
| zh | pilot | A_vs_B | 0.5267 | 0.3844 | 10 (n=10) | 6 | 0.4286 | 0.5714 |
| zh | pilot | A_vs_B | 0.5267 | 0.3844 | 20 (n=20) | 16 | 0.6667 | 0.3333 |
| zh | pilot | A_vs_C | 0.5904 | 0.4646 | 5 (n=5) | 2 | 0.2500 | 0.7500 |
| zh | pilot | A_vs_C | 0.5904 | 0.4646 | 10 (n=10) | 7 | 0.5385 | 0.4615 |
| zh | pilot | A_vs_C | 0.5904 | 0.4646 | 20 (n=20) | 17 | 0.7391 | 0.2609 |
| zh | pilot | B_vs_C | 0.7170 | 0.5212 | 5 (n=5) | 2 | 0.2500 | 0.7500 |
| zh | pilot | B_vs_C | 0.7170 | 0.5212 | 10 (n=10) | 7 | 0.5385 | 0.4615 |
| zh | pilot | B_vs_C | 0.7170 | 0.5212 | 20 (n=20) | 17 | 0.7391 | 0.2609 |
| zh | followup | A_vs_B | 0.6034 | 0.4508 | 5 (n=5) | 2 | 0.2500 | 0.7500 |
| zh | followup | A_vs_B | 0.6034 | 0.4508 | 10 (n=10) | 6 | 0.4286 | 0.5714 |
| zh | followup | A_vs_B | 0.6034 | 0.4508 | 20 (n=20) | 17 | 0.7391 | 0.2609 |
| zh | followup | A_vs_C | 0.5904 | 0.4646 | 5 (n=5) | 2 | 0.2500 | 0.7500 |
| zh | followup | A_vs_C | 0.5904 | 0.4646 | 10 (n=10) | 7 | 0.5385 | 0.4615 |
| zh | followup | A_vs_C | 0.5904 | 0.4646 | 20 (n=20) | 17 | 0.7391 | 0.2609 |
| zh | followup | B_vs_C | 0.7237 | 0.5447 | 5 (n=5) | 4 | 0.6667 | 0.3333 |
| zh | followup | B_vs_C | 0.7237 | 0.5447 | 10 (n=10) | 8 | 0.6667 | 0.3333 |
| zh | followup | B_vs_C | 0.7237 | 0.5447 | 20 (n=20) | 17 | 0.7391 | 0.2609 |
| zh | heldout | A_vs_B | 0.6112 | 0.4837 | 5 (n=5) | 2 | 0.2500 | 0.7500 |
| zh | heldout | A_vs_B | 0.6112 | 0.4837 | 10 (n=10) | 8 | 0.6667 | 0.3333 |
| zh | heldout | A_vs_B | 0.6112 | 0.4837 | 20 (n=20) | 17 | 0.7391 | 0.2609 |
| zh | heldout | A_vs_C | 0.5904 | 0.4646 | 5 (n=5) | 2 | 0.2500 | 0.7500 |
| zh | heldout | A_vs_C | 0.5904 | 0.4646 | 10 (n=10) | 7 | 0.5385 | 0.4615 |
| zh | heldout | A_vs_C | 0.5904 | 0.4646 | 20 (n=20) | 17 | 0.7391 | 0.2609 |
| zh | heldout | B_vs_C | 0.8196 | 0.6140 | 5 (n=5) | 4 | 0.6667 | 0.3333 |
| zh | heldout | B_vs_C | 0.8196 | 0.6140 | 10 (n=10) | 9 | 0.8182 | 0.1818 |
| zh | heldout | B_vs_C | 0.8196 | 0.6140 | 20 (n=20) | 18 | 0.8182 | 0.1818 |

## Fixed B batch: EN vs ZH at end position

| B batch | Spearman | Kendall tau-b | k | Common layers | Jaccard | Disagreement |
|---|---:|---:|---:|---:|---:|---:|
| pilot | 0.6943 | 0.5664 | 5 (n=5) | 2 | 0.2500 | 0.7500 |
| pilot | 0.6943 | 0.5664 | 10 (n=10) | 6 | 0.4286 | 0.5714 |
| pilot | 0.6943 | 0.5664 | 20 (n=20) | 17 | 0.7391 | 0.2609 |
| followup | 0.7927 | 0.6162 | 5 (n=5) | 2 | 0.2500 | 0.7500 |
| followup | 0.7927 | 0.6162 | 10 (n=10) | 7 | 0.5385 | 0.4615 |
| followup | 0.7927 | 0.6162 | 20 (n=20) | 18 | 0.8182 | 0.1818 |
| heldout | 0.9332 | 0.8050 | 5 (n=5) | 3 | 0.4286 | 0.5714 |
| heldout | 0.9332 | 0.8050 | 10 (n=10) | 8 | 0.6667 | 0.3333 |
| heldout | 0.9332 | 0.8050 | 20 (n=20) | 20 | 1.0000 | 0.0000 |

## B matched ZH-EN-name intervention experiment

The refreshed Method B branch has a separate 79-pair ZH-EN-name MLP experiment at layers 23–25 and the last input token. It records signed changes in candidate-answer logit margin after patching. These values are not the nonnegative 26-layer `ComponentScores` importance scores used above, so they are presented separately and do not enter A/B/C Top-k overlap.

| Layer | Intervention | EN mean | ZH mean | ZH-EN-name mean | Mixed − ZH mean [95% CI] |
|---|---|---:|---:|---:|---:|
| mlp23 | zero_on_clean | -0.616 | -0.540 | -0.159 | +0.381 [+0.132, +0.642] |
| mlp23 | corrupted_on_clean | -0.171 | +0.124 | -0.116 | -0.240 [-0.324, -0.161] |
| mlp23 | clean_on_corrupted | -0.122 | +0.121 | -0.159 | -0.280 [-0.355, -0.208] |
| mlp24 | zero_on_clean | -0.391 | -0.604 | +0.521 | +1.125 [+0.727, +1.519] |
| mlp24 | corrupted_on_clean | -0.089 | +0.136 | -0.192 | -0.328 [-0.471, -0.192] |
| mlp24 | clean_on_corrupted | -0.076 | +0.157 | -0.163 | -0.320 [-0.449, -0.197] |
| mlp25 | zero_on_clean | -0.361 | -0.714 | -0.966 | -0.251 [-0.635, +0.138] |
| mlp25 | corrupted_on_clean | -0.278 | +0.156 | -0.463 | -0.619 [-0.760, -0.478] |
| mlp25 | clean_on_corrupted | -0.259 | +0.113 | -0.465 | -0.578 [-0.706, -0.450] |

For `corrupted_on_clean`, positive means the patch lowered the clean candidate’s margin; negative means it raised that margin. At layers 23–25, ZH is positive while ZH-EN-name is negative. The paired mixed-minus-ZH intervals exclude zero for all three layers. The source summary also reports `clean_on_corrupted`, where the sign definition is reversed; see its `definition` field for exact interpretation.

The fixed 20-pair generation check reports zero specified-answer flips after each listed MLP intervention. The `targeted_zh_enname_scores.csv` file contains all 45 condition/intervention/layer statistics, including the original confidence intervals. These end-only data still cannot yield a six-role distribution: IO, S1, S2, place, and object positions were not scored by this MLP experiment.

Top-k intersection details and full layer rank differences for the 26-layer batches are in `metrics.json`; a flat component-by-component list is in `disagreement.csv`. Inputs and SHA-256 hashes are in `manifest.json`. Scores are not averaged across batches.
