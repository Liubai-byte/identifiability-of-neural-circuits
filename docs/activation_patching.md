# Method B activation patching reproducibility

## Final artifact

Use `scores_activation_patching_aligned.json` as the only Method B input for cross-method evaluation. The older `scores_activation_patching.json` uses absolute token positions and must not be used for the final comparison.

## Discovery data

- Task file: `task_discovery.json`
- Split: discovery
- Split seed: `0` from `configs/split.yaml`
- Prompt pairs: `100`
- Component grid: `26 layers x 13 answer-relative token positions`
- Prompt ID SHA-256: `b5a09afe3ac347149e3d6d805d02e6a04d289d054af09f13ab1f2a27258c250b`

The hash is computed from the newline-joined prompt IDs in file order. It lets every method verify that it used the same discovery examples without embedding the full prompt list in its score metadata.

## Environment

- Model identifier: `google/gemma-2-2b`
- Local model path: `models/gemma-2-2b`
- Dtype: `bfloat16`
- Position alignment: `answer_relative`
- Hook: `blocks.{layer}.hook_mlp_out`
- Aggregation: mean absolute clean-logit-difference change over all prompt pairs

## Single-GPU reproduction

Run from the repository root. The implementation automatically selects `cuda:0` when CUDA is available.

```bash
PYTHONPATH=src .venv/bin/python - <<'PY'
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching

task = TaskSpec.from_json("task_discovery.json")
result = ActivationPatching(
    model_path="models/gemma-2-2b",
    dtype="bfloat16",
    position_alignment="answer_relative",
).score(task)

import hashlib
prompt_ids_sha256 = hashlib.sha256(
    "\n".join(prompt.id for prompt in task.prompts).encode()
).hexdigest()
result.method_params.update({
    "task_file": "task_discovery.json",
    "split": "discovery",
    "split_seed": 0,
    "num_prompts": len(task.prompts),
    "prompt_ids_sha256": prompt_ids_sha256,
    "run_instructions": "analysis/activation_patching_aligned/RUN.md",
})
result.to_json("scores_activation_patching_aligned.json")
PY
```

Validate the generated artifact against the same discovery task:

```bash
PYTHONPATH=src .venv/bin/python scripts/validate_scores.py \
  scores_activation_patching_aligned.json task_discovery.json
```

The 338 scores must be finite and non-negative. Position `12` is the final prompt token used to predict the answer token; it is not the answer token itself and is not padding.
