# Bilingual direction validation: final-token layer 25

## Design and scope

This is a patch-unseen validation cohort, not an untouched dataset. The 29 source IDs are the remainder of the previously fixed 63-pair test candidate pool after excluding the 33 pairs used in the stability study. Selection used only prompts and prior unpatched answer-token margins: clean margin above zero and corrupted margin below zero in both languages. None of the 29 was chosen using patch results. This is a broader rule than the earlier 33-pair greedy-token flip cohort. The old 40-pair held-out task is a separate source partition and was also excluded by ID.

The [manifest](manifest.json) fixes both templates, layers 24 and 25, MLP and attention output hooks at the final prompt token, both patch directions, and three independently seeded derangements per language/template. Derangements use another source ID's corrupted activation at the same final token. Exact tasks, partner IDs, and source-file hashes are saved. Four results JSON files and [cases.csv](cases.csv) contain each sample. The model is Gemma 2 2B, bfloat16, in the same GPU container.

For corrupted-to-clean patching, the signed effect is clean margin minus patched-clean margin. Positive means the patch reduces the correct-answer margin; negative means it raises it. For clean-to-corrupted patching, rescue is patched-corrupted margin minus corrupted margin. Positive means recovery. Each number below first averages the two templates per source ID, then averages the 29 IDs. 95% percentile intervals use 5,000 paired source-cluster bootstrap draws. Multiple components and directions were inspected, so intervals are descriptive rather than multiplicity-adjusted confirmatory tests.

## Results

All 29 pairs retain positive clean and negative corrupted answer-token margins in both languages and both templates. Mean clean/corrupted margins are +4.563/-3.774 in English and +3.634/-3.623 in Chinese. This verifies that the two nominated candidate-answer logits reverse; it does not establish a greedy next-token flip, much less a complete generated-answer flip. In the original template, English greedy top token equals the nominated clean answer for 7/29 and the nominated corrupted alternative for 7/29; Chinese counts are 21/29 and 27/29. Framed-template counts are English 15/29 and 12/29, Chinese 21/29 and 28/29. The English cohort therefore has a substantial answer-selection limitation.

| Measure, source-averaged | English mean [95% CI] | Chinese mean [95% CI] | Paired EN-ZH [95% CI] |
| --- | ---: | ---: | ---: |
| Layer 25 MLP, corrupted to clean | -0.198 [-0.375, -0.041] | +0.169 [+0.054, +0.263] | -0.368 [-0.583, -0.155] |
| Layer 25 MLP, clean to corrupted | -0.192 [-0.321, -0.073] | +0.113 [+0.019, +0.188] | -0.305 [-0.464, -0.144] |
| Layer 25 MLP, three unrelated donors | -0.052 [-0.182, +0.081] | +0.140 [+0.021, +0.256] | -0.192 [-0.375, -0.009] |
| Layer 25 MLP, matched minus unrelated | -0.147 [-0.379, +0.065] | +0.030 [-0.125, +0.167] | -0.176 [-0.464, +0.092] |
| Layer 24 MLP, corrupted to clean | -0.060 [-0.155, +0.028] | +0.192 [+0.138, +0.248] | -0.252 [-0.355, -0.162] |
| Layer 25 attention, corrupted to clean | -0.155 [-0.310, +0.004] | +0.228 [+0.113, +0.343] | -0.384 [-0.588, -0.188] |

For the matched layer-25 MLP patch, 19/29 English source averages are negative, 25/29 Chinese averages are positive, and 16/29 have strictly opposite signs. The direction gap is visible in both templates. Reverse-direction patching also has opposite mean signs, but the English clean-to-corrupted patch worsens rather than rescues the corrupted margin. The pattern is present at layer 24 MLP and layer 25 attention as well; it is not uniquely localized to layer 25 MLP.

## Case inspection

Source ioi_0085 illustrates the paired pattern. Its original-template clean/corrupted margins are +4.375/-3.125 in English and +3.375/-5.375 in Chinese. Matching the corrupted layer-25 MLP output into the clean final token yields effects of -1.625 in English and +0.375 in Chinese. The framed template gives -1.625 and +0.250. Yet the three unrelated-donor effects range from 0 to +0.625 in original English and from -0.375 to +0.500 in original Chinese, showing substantial donor sensitivity. Source ioi_0078 likewise has matched effects of -1.000/-1.375 in English and +0.500/+0.500 in Chinese across the two templates. Its unrelated-donor effects overlap the Chinese matched effect. These rows, their prompts, answer tokens, token IDs, raw logits and all patch outcomes are inspectable in [cases.csv](cases.csv).

The tasks enforce a single token per nominated answer and equal clean/corrupted sequence lengths within each language. English and Chinese use different answer token IDs and prompt tokenizations. Token ID equality across languages was never assumed.

## Interpretation

The signed language difference seen in the earlier 33-pair cohort replicates on 29 patch-unseen IDs under a broader raw-margin selection rule. The original inference from layer ranking alone remains invalid: similar affected layers coexist with opposite effect signs. However, the unrelated-donor layer-25 MLP control itself has a language contrast, and the matched-minus-unrelated language contrast has a 95% interval spanning zero. The evidence therefore does not identify content-matched activation as the cause of the language contrast, nor establish a shared or different semantic mechanism. Language-specific activation distributions, candidate-answer tokenization, and weaker English greedy-answer behavior remain plausible explanations.

A stronger mechanism claim would require a genuinely new source pool with good greedy answer flips in both languages, controls matched for donor-token and margin properties, and a predeclared primary matched-minus-control contrast. The current result is exploratory.
