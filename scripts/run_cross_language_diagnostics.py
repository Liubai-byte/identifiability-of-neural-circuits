"""Record signed per-prompt patch effects and a fixed random-position control."""
import hashlib
import json
import random
from glob import glob
from pathlib import Path

import torch
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis' / 'cross_language_heldout'
MODEL = glob('/ai/B/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/*')[0]
TASKS = {lang: TaskSpec.from_json(OUT / f'task_{lang}_test.json') for lang in ('en', 'zh')}
assert [p.id for p in TASKS['en'].prompts] == [p.id for p in TASKS['zh'].prompts]
patcher = ActivationPatching(model_path=MODEL, device='cuda:0', dtype='bfloat16', position_alignment='answer_relative')
model = patcher._load_model(TASKS['en'])
model.eval()
LAYERS = list(range(26))
HOOKS = {layer: f'blocks.{layer}.hook_mlp_out' for layer in LAYERS}

def margin(logits, position, right, wrong):
    values = logits[0, position].float()
    return float((values[right] - values[wrong]).item())

for lang, task in TASKS.items():
    baseline = json.loads((OUT / f'baseline_{lang}_test.json').read_text())
    baseline_by_id = {row['id']: row for row in baseline}
    official = json.loads((OUT / f'scores_activation_patching_{lang}_test.json').read_text())
    official_by_layer = {item['layer']: item['score'] for item in official['component_scores']}
    rows = []
    for i, p in enumerate(task.prompts, 1):
        clean_tokens = model.to_tokens(p.clean)
        corrupt_tokens = model.to_tokens(p.corrupted)
        assert clean_tokens.shape == corrupt_tokens.shape
        position = p.answer_position
        assert position == clean_tokens.shape[1] - 1
        answer_id = model.to_single_token(p.answer_token)
        wrong_id = model.to_single_token(p.incorrect_answer_token)
        seed = int(hashlib.sha256((p.id + lang).encode()).hexdigest()[:16], 16)
        control_position = random.Random(seed).randrange(1, position)
        with torch.inference_mode():
            clean_logits = model(clean_tokens, return_type='logits')
            corrupt_logits, cache = model.run_with_cache(
                corrupt_tokens, names_filter=lambda name: name in HOOKS.values(), return_type='logits'
            )
            clean = margin(clean_logits, position, answer_id, wrong_id)
            corrupted = margin(corrupt_logits, position, answer_id, wrong_id)
            layer_rows = []
            for layer in LAYERS:
                hook = HOOKS[layer]
                source = cache[hook]
                def patch_at(pos):
                    def patch(activation, _hook):
                        result = activation.clone()
                        result[:, pos, :] = source[:, pos, :]
                        return result
                    logits = model.run_with_hooks(clean_tokens, return_type='logits', fwd_hooks=[(hook, patch)])
                    return margin(logits, position, answer_id, wrong_id)
                patched = patch_at(position)
                control = patch_at(control_position)
                layer_rows.append({'layer': layer, 'patched_logit_diff': patched,
                                   'control_patched_logit_diff': control})
        old = baseline_by_id[p.id]
        assert abs(clean - old['clean_logit_diff']) < 0.1
        assert abs(corrupted - old['corrupted_logit_diff']) < 0.1
        rows.append({'id': p.id, 'clean_logit_diff': clean,
                     'corrupted_logit_diff': corrupted,
                     'control_position': control_position, 'layers': layer_rows})
        if i % 10 == 0:
            print(lang, i, '/', len(task.prompts), flush=True)
    reproduced = {layer: sum(abs(r['clean_logit_diff'] - r['layers'][layer]['patched_logit_diff']) for r in rows) / len(rows)
                  for layer in LAYERS}
    max_error = max(abs(reproduced[layer] - official_by_layer[layer]) for layer in LAYERS)
    assert max_error < 0.1, max_error
    path = OUT / f'signed_diagnostics_{lang}_test.json'
    path.write_text(json.dumps({'language': lang, 'split': 'test',
                                'patch_direction': 'clean_mlp_out<-corrupted_mlp_out',
                                'control': 'same corrupted source patched at a fixed random nonfinal position per prompt',
                                'random_seed': 'sha256(id + language) first 16 hex digits',
                                'max_reproduction_error': max_error,
                                'rows': rows}, ensure_ascii=False, indent=2) + chr(10))
    print(lang, 'saved', path, 'max score error', max_error, flush=True)
print('DONE', flush=True)
