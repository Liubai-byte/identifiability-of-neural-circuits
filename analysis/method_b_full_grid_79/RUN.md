# Method B full-grid scan on the frozen 79 bilingual pairs

This experiment scans Method B only. Method A/C artifacts are references for
the shared `mlp_layer_token` output schema; their different samples and token
coordinates are not numerically subtracted from these results.

## Frozen cohort

- Source: `analysis/cross_language_mechanism_confirm/content_language_manifest.json`
- Count: 79 unique `selected_ids`, kept in manifest order
- Ordered-ID SHA-256 (newline joined):
  `9af77931c134b689a728107354f521189a0186796c0c31a714f259024ed1e839`
- Conditions: EN, ZH, and Chinese sentences with the matched original English names

## Grid and score definition

The prepare phase tokenizes every clean/corrupted prompt in all three
conditions and chooses the longest right-aligned suffix valid everywhere. If
the minimum sequence length is `K`, formal token positions are `0..K-1`, with
relative offset `token_position-(K-1)`. Thus `K-1` is the final prompt token.
No invalid cell is admitted and no missing component may be silently scored as
zero.

For every layer and logical token position, the paired corrupted MLP output is
patched into the clean run at `blocks.{layer}.hook_mlp_out`. The formal score is
`mean_prompt(abs(clean_margin-patched_clean_margin))`. The signed per-prompt
quantity `clean_margin-patched_clean_margin` is stored in a separate JSONL.

## GPU environment

Observed on 2026-12-01:

- Project: `/ai/B/project/1903_project`
- Environment: `/ai/B/project/1903_project/.venv`
- PyTorch: `2.12.0a0+5aff3928d8.nv26.05`
- CUDA available: `True`
- GPU: NVIDIA GeForce RTX 5090

## Commands

Run from the repository root after checking out the intended commit.

```bash
source .venv/bin/activate
export PYTHONPATH=src

# Materialize the three derived tasks and determine K from actual tokenization.
python scripts/run_method_b_full_grid_79.py --phase prepare

# Small smoke test: two IDs, two layers, first and final logical positions.
# Replace `12` below if preflight.json reports a different final position.
python scripts/run_method_b_full_grid_79.py \
  --phase run --condition all --limit 2 --layers 23,25 --positions 0,12

# Full formal scan after inspecting and validating the smoke outputs.
python scripts/run_method_b_full_grid_79.py --phase run --condition all
```

For every formal condition, require:

- exactly `26*K` unique component rows;
- all scores finite and non-negative;
- exactly `79*26*K` signed-detail rows;
- no missing or duplicate `(layer, token_position)` pair;
- the ordered-ID hash above and the task hashes recorded in metadata;
- the mixed-name preflight to preserve the EN answer/incorrect-name mapping.
