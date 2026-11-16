# Per-head patching: exploratory results

## Scope and method

This follow-up uses the 79 paired English/Chinese IOI samples in content_language_manifest.json, the cached google/gemma-2-2b model, and the existing clean/corrupted TaskSpecs. A scan replaces one attention head's hook_z vector at the last prompt token, separately for clean-to-corrupted damage and corrupted-to-clean recovery. It covers all 26 layers and 8 heads, both languages, both directions: 65,728 sample-level rows. The metric is the change in the answer-minus-incorrect-answer next-token logit margin. We also record the next-token argmax; this is not a full generated answer.

The three heads with the strongest exploratory shared-language ranking (L22H4, L16H2, L25H4) were then used for cross-language transfer in both directions. For each recipient we compare a matched opposite-language donor, a different-ID opposite-language donor, an opposite-language same-state donor, and an identity donor. This produces 3,792 rows. All counts and unique keys were validated.

## Observations

| Head | English damage mean | Chinese damage mean | English recovery mean | Chinese recovery mean |
|---|---:|---:|---:|---:|
| L22H4 | +2.359 | +1.994 | +2.256 | +1.881 |
| L16H2 | +2.106 | +1.650 | +2.688 | +1.722 |
| L25H4 | +2.285 | +1.495 | +2.052 | +1.428 |

These heads affect the candidate margin in both languages under within-language patching. The effects are not equivalent to correct-to-incorrect answer flips. For example, English clean-to-corrupted L16H2 changed the next-token argmax on 25/79 samples, but zero became the specified incorrect answer; Chinese L22H4 changed it on 5/79, with one specified incorrect answer. English corrupted-to-clean L16H2 recovered the specified answer as argmax on 1/79; Chinese did so on 1/79. A changed argmax can be an unrelated token.

Cross-language results depend strongly on direction and head. For L16H2, matched opposite-language corrupted activations lowered the clean English margin by 1.434 and the clean Chinese margin by 1.801 on average. However, different-ID donors produced virtually the same effects (1.435 and 1.858). In Chinese corrupted-to-clean, L16H2 raised the candidate margin by 2.237 with matched donors versus 2.286 with shuffled donors; the specified correct token became argmax on 8/79 versus 6/79, respectively. This small difference is insufficient to establish content-specific transfer. For L22H4 Chinese clean-to-corrupted, matched donors produced +0.926 margin damage versus +0.703 for shuffled donors, but same-state opposite-language donors also produced +0.896 and caused a similar number of argmax changes. L25H4 likewise lacks a consistent matched-donor advantage. See per_head_transfer_summary.txt for every condition.

The identity control has maximum absolute margin difference 0.25 across the full run and two argmax changes among its 948 rows, indicating batch/bfloat16 numerical effects. Differences near this magnitude need caution. The strongest within-language score effects exceed this noise scale, but the matched-versus-shuffled differences generally do not show a robust content-specific pattern.

## Interpretation and limitations

This is evidence that several individual attention heads contribute causally to the next-token candidate score in both languages. It does **not** establish a shared name-mover circuit or a cross-language semantic mechanism. The English and Chinese prompts use different names and tokenizations, so a transferred head vector may perturb the recipient for language- or token-specific reasons. Matching and shuffling are based on the current 79 samples; the top three heads were selected on these same samples. Only the last prompt-token head output was patched, one head at a time. There is no held-out confirmation, multi-head/path intervention, or patched full-answer generation here.

## Proposed decision for the professor discussion

Treat L16H2 and L22H4 as candidates for follow-up, not identified mechanisms. The next discriminating experiment should use aligned entity identities and controlled answer tokens across languages, multiple shuffled donors, a held-out sample set, and full-answer generation under patching. If a matched donor then reliably beats shuffled and same-state donors and changes the specified answer, inspect attention patterns and downstream paths. If not, report the current score-versus-behavior gap as an exploratory result.

## Reproduction and files

- Scan: python scripts/run_per_head_scan.py --layers all --batch-heads 8 --output analysis/cross_language_mechanism_confirm/per_head_scan.jsonl
- Scan summary: python scripts/summarize_per_head_scan.py
- Cross-language transfer: python scripts/run_cross_language_head_transfer.py --output analysis/cross_language_mechanism_confirm/per_head_transfer.jsonl
- Raw results, metadata, logs, and per_head_summary.txt / per_head_transfer_summary.txt are on B under this directory.
- Starting code reference: 1de1921 on experiment/cross-language-consistency.
