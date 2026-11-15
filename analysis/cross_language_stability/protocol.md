# Bilingual patching stability protocol (frozen before patching)

Source: 33 English/Chinese pairs from the pre-registered actor-swap screen. They passed the strict raw greedy A-to-B flip in both languages, using only unpatched answers. No patch output was used in selection. The original 40 held-out pairs are excluded.

Two disjoint cohorts cover the 33 pairs: seed 11 selects 16; seed 29 orders the remaining 17. Each cohort uses both original and framed templates. Framed adds 'In this story, ' or '在这个故事里，' before the existing prompt. The source, exact order, task hashes and token lengths are in manifest.json. Both languages receive the same source IDs.

Before patching, measure each template's raw clean/corrupted A-minus-B logit margins and greedy next-token answers. Report behavior flip rates for both languages; retain all frozen pairs in patching irrespective of this check. Patch the corrupted final-token MLP output into the clean run at each of 26 layers, per sample. Report signed clean-minus-patched effect, signed patch displacement from clean, and a random non-final-token control. No absolute-value effect will be called restoration.

Primary descriptive comparisons: English/Chinese 26-layer Spearman rank correlation, Top-5 overlap count/Jaccard, signed mean effect by layer and language, and raw behavior rates. Bootstrap 95% percentile intervals resample source IDs as paired bilingual clusters within each cohort (2,000 replicates, seed 20261115). Report both templates and cohorts separately as well as pooled, while acknowledging that the two templates reuse the same source pairs. Sample size and selection on a single model's raw behavior limit inference: label the result exploratory.
