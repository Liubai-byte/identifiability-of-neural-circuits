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

# Materialize the three derived tasks and determine K from actual tokenization.
$RUNPY scripts/run_method_b_full_grid_79.py --phase prepare \
  --model-path /ai/B/project/1903_project/models/gemma-2-2b

# Small smoke test: two IDs, two layers, first and final logical positions.
# The preflight reported K=14, so the final logical position is 13.
$RUNPY scripts/run_method_b_full_grid_79.py \
  --phase run --condition all --limit 2 --layers 23,25 --positions 0,13 \
  --model-path /ai/B/project/1903_project/models/gemma-2-2b

# Full formal scan after inspecting and validating the smoke outputs.
$RUNPY scripts/run_method_b_full_grid_79.py \
  --phase run --condition all --batch-size 16 \
  --model-path /ai/B/project/1903_project/models/gemma-2-2b
```

For every formal condition, require:

- exactly `26*K` unique component rows;
- all scores finite and non-negative;
- exactly `79*26*K` signed-detail rows;
- no missing or duplicate `(layer, token_position)` pair;
- the ordered-ID hash above and the task hashes recorded in metadata;
- the mixed-name preflight to preserve the EN answer/incorrect-name mapping.

## Completed run

- Code commit: `4d7b4e719bcc28ff65fe22bf281ea6af250909c0`
- Result commit: `063dcd0`
- Preflight: 79 IDs, `K=14`, positions `0..13`, zero issues
- Formal outputs: 364 unique non-negative finite cells per condition, 1,092 total
- Signed detail: 28,756 rows per condition, 86,268 total
- Contract validation: all three formal JSON files passed

See `report_zh.md` for the parameter audit, descriptive results, and conclusion
boundary.
