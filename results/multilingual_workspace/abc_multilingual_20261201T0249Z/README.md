# Multilingual workspace results

## Fixed language

Each condition folder has component-level layer/token scores, pairwise comparison metrics, and rank disagreements. A/C full grids are compared directly; B 26-layer end scores are compared with the A/C end projection for EN and ZH, with batches kept separate. ZH-EN-name B targeted patch effects are stored separately because their signed 3-layer measure is different.

## Fixed method

A/C provide six-role distributions and layer×role scores. B head results provide the measured io/s1/s2/end distribution on selected heads; B MLP results provide end-role scores only. The condition comparisons are descriptive because the source tasks differ.

Input hashes and the exact YAML are in manifest.json and config_used.yaml.
