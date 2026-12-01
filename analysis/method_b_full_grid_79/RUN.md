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

`token_position` follows `CONTRACT.md`: it is the absolute zero-based token
index in the prompt, including the prepended BOS.  The prepare phase tokenizes
every clean/corrupted prompt and uses the per-condition union of absolute
positions: EN `0..15`, ZH `0..14`, and ZH with English names `0..14`.

For a shorter prompt, a union-grid position beyond its sequence length is an
explicit invalid per-prompt cell.  It is recorded with
`valid_position=false`, `actual_position=null`, and zero effect, and remains
in the frozen-79 aggregation denominator.  This keeps the formal grid complete
without relabeling an answer-relative coordinate as an absolute coordinate.

For every layer and absolute token position, the paired corrupted MLP output is
patched into the clean run at `blocks.{layer}.hook_mlp_out`. The formal score is
`mean_prompt(abs(clean_margin-patched_clean_margin))`. The signed per-prompt
quantity `clean_margin-patched_clean_margin` is stored in a separate JSONL.

## GPU environment

Used for the formal run on 2026-12-01:

- Clean worktree: `/ai/B/project/1903_project_b79`
- Model files: `/ai/B/project/1903_project/models/gemma-2-2b`
- Python: `/ai/B/tools/python311/python/bin/python3.11`
- Packages: `/ai/B/project/1903_project/.venv/lib/python3.11/site-packages`
- PyTorch: `2.14.1+cu130`
- CUDA available: `True`
- GPU: NVIDIA GeForce RTX 5090

The recovered `.venv/bin/python` symlink pointed to a removed system path, so
the formal run used the preserved Python executable and the preserved venv
site-packages explicitly. The system `/usr/bin/python` CUDA check was not used
for the experiment because that interpreter did not contain the project
dependencies.

## Commands

Run from the repository root after checking out the intended commit.

```bash
export RUNPY=/ai/B/tools/python311/python/bin/python3.11
export PYTHONPATH=src:/ai/B/project/1903_project/.venv/lib/python3.11/site-packages

# Materialize the three derived tasks and determine each absolute position union.
$RUNPY scripts/run_method_b_full_grid_79.py --phase prepare \
  --model-path /ai/B/project/1903_project/models/gemma-2-2b

# Small smoke test at two absolute positions shared by all condition scopes.
$RUNPY scripts/run_method_b_full_grid_79.py \
  --phase run --condition all --limit 2 --layers 23,25 --positions 0,14 \
  --model-path /ai/B/project/1903_project/models/gemma-2-2b

# Exercise EN's explicit invalid-position path (length-15 prompts lack index 15).
$RUNPY scripts/run_method_b_full_grid_79.py \
  --phase run --condition en --limit 2 --layers 23,25 --positions 15 \
  --model-path /ai/B/project/1903_project/models/gemma-2-2b

# Full formal scan after inspecting and validating the smoke outputs.
$RUNPY scripts/run_method_b_full_grid_79.py \
  --phase run --condition all --batch-size 16 \
  --model-path /ai/B/project/1903_project/models/gemma-2-2b
```

For every formal condition, require:

- exactly 416 unique component rows for EN and 390 for each other condition;
- all scores finite and non-negative;
- exactly 32,864 EN signed-detail rows and 30,810 for each other condition;
- no missing or duplicate `(layer, token_position)` pair;
- every valid detail row has `token_position == actual_position`;
- every invalid detail row has `actual_position=null` and zero effect;
- the ordered-ID hash above and the task hashes recorded in metadata;
- the mixed-name preflight to preserve the EN answer/incorrect-name mapping.

## Completed run

- Absolute-coordinate code commit: `60a135f4c470fbc377c085bc71dcdadba32136a1`
- Corrected result commit: `ff0682e`
- Preflight: 79 IDs, EN positions `0..15`, ZH/mixed positions `0..14`, zero issues
- Formal outputs: 416 EN + 390 ZH + 390 mixed = 1,196 cells
- Signed detail: 32,864 EN + 30,810 ZH + 30,810 mixed = 94,484 rows
- Contract validation: all three formal JSON files passed

The earlier result commit `063dcd0` used answer-relative suffix coordinates in
the absolute `token_position` field and is superseded.  Do not use it for
generic layer-token evaluation.

See `report_zh.md` for the parameter audit, descriptive results, and conclusion
boundary.
