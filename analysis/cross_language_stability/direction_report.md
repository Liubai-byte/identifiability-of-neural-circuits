# Layer 25 signed-effect direction audit (exploratory)

## What was patched and what the sign means

For each frozen pair, the original experiment replaced the final-token MLP output of layer 25 in the clean run with the output from that pair's corrupted run. The outcome is the logit margin for the clean answer minus the alternative answer. **Signed effect = clean margin − patched margin**. Thus a negative effect means this patch *increased* the clean answer margin; a positive effect means it *decreased* that margin. These are logit-margin changes, not probabilities or rates of successful answer restoration. The layer rankings in the stability report use absolute effects, so a high rank correlation cannot determine whether effects point in the same direction.

The 33 source pairs each appear under two templates (66 bilingual template pairs). Both languages had a positive average clean margin and a negative average corrupted margin: EN +5.021 / −3.883; ZH +3.998 / −4.633. The language contrast therefore is not explained by one language failing the raw clean-to-corrupted margin reversal. It can still depend on token identity, wording, baseline margin size, and the selected sample set.

## Paired sample audit

| Layer-25 result | English | Chinese | EN − ZH |
| --- | ---: | ---: | ---: |
| Matched corrupted source, mean signed effect | −0.271 [−0.409, −0.152] | +0.134 [−0.006, +0.261] | −0.405 [−0.555, −0.248] |
| Unrelated corrupted source at the same final position | −0.089 [−0.216, +0.038] | +0.063 [−0.085, +0.214] | −0.152 [−0.373, +0.063] |
| Matched minus unrelated source | −0.182 [−0.369, −0.011] | +0.071 [−0.129, +0.251] | −0.253 [−0.530, +0.045] |

Brackets are 95% percentile intervals from 2,000 paired bootstrap draws of source IDs; both templates of each ID are resampled together. The unrelated-source control uses one fixed seeded derangement within each seed/template/language group, with no sample assigned to itself. It is a diagnostic follow-up rather than a preregistered primary comparison. One derangement does not characterize the full distribution of unrelated sources.

Of 66 bilingual template pairs, the matched effect is negative for 49 EN rows (8 zero, 9 positive) and positive for 39 ZH rows (11 zero, 16 negative). There are 26 template pairs with EN < 0 and ZH > 0. Averaging the two templates per source gives EN < 0 for 27/33 source pairs, ZH > 0 for 20/33, and strict opposite signs for 15/33. Original and framed templates agree on the sign for 23/33 EN sources and 29/33 ZH sources. Both seed cohorts have a negative EN−ZH mean contrast. Removing any one source pair leaves the contrast between −0.443 and −0.367. The population pattern is therefore not due solely to a single source, but it is not universal across samples.

An example with opposite signs in both templates is `ioi_0341`: original EN −1.375 vs ZH +0.250; framed EN −1.500 vs ZH +0.125. Its English clean prompt begins “When Kate and Sam went to the park, Sam gave the drink to”; the Chinese counterpart begins “当邓和姚去了公园时，姚把饮料递给了”. These are different lexical realizations of the same role pattern. The case demonstrates the numerical contrast; it does not identify which linguistic feature causes it. Other pairs differ: `ioi_0333` original has EN −1.375 and ZH −0.250, so the two languages do not always have opposite signs. The full paired audit is in `direction_cases.csv`.

## What the controls do and do not show

The original random non-final-position control is exactly zero for all 132 language/template rows at layer 25. This is expected from the intervention location: at the final layer, an earlier-position MLP output has no remaining attention step through which it can influence the final-token logits. Its zero result is therefore **not evidence of content specificity** at layer 25. At earlier layers the same control is nonzero in some rows (20/132 at layer 0, 21/132 at layer 12, 3/132 at layer 24), consistent with that causal-path explanation.

The new unrelated-source control patches the *same* layer and final position, so it can affect the measured logits. Its means are smaller and all three unrelated-source intervals include zero. The matched-minus-unrelated increment is negative for EN with a narrow interval excluding zero, while the ZH increment and the between-language increment contrast include zero. This supports a matched-source contribution in EN under this particular shuffle, but does not establish a distinct bilingual causal mechanism. Generic source perturbation, answer-token identity, translation choices, and activation magnitude remain plausible contributors.

## Interpretation and next discriminating tests

The data establish a **directional asymmetry in this selected set under this margin and patch definition**: the pooled matched EN−ZH contrast is negative with an interval excluding zero. They do not establish that the languages use the same directional mechanism, despite similar absolute layer rankings. ZH's matched mean interval itself crosses zero, and the content-specific EN−ZH increment interval crosses zero. Treat all mechanism claims as exploratory.

To separate the remaining explanations, run several independent unrelated-source derangements, a source matched on names/answer tokens where feasible, and alternative scoring (including token-independent or normalized margins). Freeze those analyses before inspecting new outputs and use new independent source pairs for confirmation.

Reproduce: `.venv/bin/python scripts/diagnose_cross_language_direction.py` and `.venv/bin/python scripts/summarize_cross_language_shuffled.py`. The shuffled patch outputs come from `scripts/run_cross_language_shuffled_control.py`. Machine-readable summaries are `direction_diagnostics.json` and `shuffled_summary.json`.
