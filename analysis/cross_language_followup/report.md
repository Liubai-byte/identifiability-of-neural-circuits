# Bilingual follow-up: disjoint discovery prompts

## Scope and provenance

This batch uses 16 paired English and Chinese IOI prompts from the frozen discovery split. IDs are disjoint from the 8-pair pilot. The sampling script, audit, task JSON, baselines, layer scores, log and run metadata are in this directory. The Chinese answer position is fixed at 13 and the English position at 12. The model is Gemma 2 2B in bf16 on cuda:0; the same 26 MLP output layers and answer-relative activation-patching scorer are used for both languages. The cached model weights remain outside the repository.

## Observed results

| Batch | Language | Paired prompts | Clean positive | Corrupted negative | Clean median logit difference | Corrupted median | Top 5 layers |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Pilot | English | 8 | 8/8 | 4/8 | 3.4375 | -0.625 | 25, 22, 20, 17, 18 |
| Pilot | Chinese | 8 | 8/8 | 7/8 | 4.5000 | -1.4375 | 25, 23, 19, 16, 22 |
| Follow-up | English | 16 | 16/16 | 9/16 | 5.0625 | -0.375 | 24, 25, 20, 22, 21 |
| Follow-up | Chinese | 16 | 16/16 | 8/16 | 3.8125 | 0.000 | 25, 24, 17, 18, 23 |

Across 26 layer scores, English/Chinese Spearman rank correlation is 0.6943 in the pilot and 0.7927 in the follow-up. The top-5 Jaccard overlap is 0.25 in each batch: shared layers 22 and 25 in the pilot, and 24 and 25 in the follow-up. Pilot-to-follow-up rank correlations are 0.7937 for English and 0.7516 for Chinese. These are descriptive layer-level correlations; the 26 layers are not independent observations.

## Interpretation and limits

Both batches show a broad late-layer sensitivity pattern, with some shared high-ranked layers. Exact top-5 membership differs across languages and batches. The scorer aggregates absolute clean-to-patched logit-difference changes, so a high score measures sensitivity and does not establish that patching restores the correct answer. Only 9/16 English and 8/16 Chinese follow-up corruptions made the correct-minus-incorrect logit difference negative; this is an important limitation for causal interpretation. A zero or positive corrupted margin is not evidence of an answer flip.

This batch remains discovery data, despite being disjoint from the pilot. It is not the frozen held-out evaluation, and only one model, one method, one prompt family and one patch location are covered. Before a final consistency claim, select a better validated corruption set, retain signed clean/corrupted/patched per-example records, run the predeclared random-position control, and evaluate the frozen held-out split without revising the scorer.
