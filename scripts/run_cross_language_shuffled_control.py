"""Patch an unrelated corrupted source at layer 25 final token as a diagnostic control."""
import json
import random
from glob import glob
from pathlib import Path
import torch
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis' / 'cross_language_stability'
MODEL = glob('/ai/B/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/*')[0]
HOOK = 'blocks.25.hook_mlp_out'
model = ActivationPatching(model_path=MODEL, device='cuda:0', dtype='bfloat16', position_alignment='answer_relative')._load_model(TaskSpec.from_json(OUT/'task_s11_original_en.json'))
model.eval()

for seed in (11, 29):
    for template in ('original', 'framed'):
        for lang in ('en', 'zh'):
            task = TaskSpec.from_json(OUT/f'task_s{seed}_{template}_{lang}.json')
            old = json.loads((OUT/f'patch_s{seed}_{template}_{lang}.json').read_text())
            old_rows = {r['id']: r for r in old['rows']}
            prompts = list(task.prompts)
            order = list(range(len(prompts)))
            rng = random.Random(20261115 + seed + (template == 'framed')*101 + (lang == 'zh')*1009)
            while True:
                rng.shuffle(order)
                if all(i != j for i,j in enumerate(order)): break
            sources = []
            with torch.inference_mode():
                for p in prompts:
                    tokens = model.to_tokens(p.corrupted)
                    _, cache = model.run_with_cache(tokens, names_filter=lambda name: name == HOOK, return_type=None)
                    sources.append(cache[HOOK][:,-1,:].clone())
                rows = []
                for i,p in enumerate(prompts):
                    source = sources[order[i]]
                    clean = model.to_tokens(p.clean)
                    answer = model.to_single_token(p.answer_token)
                    wrong = model.to_single_token(p.incorrect_answer_token)
                    def patch(act, hook):
                        result = act.clone()
                        result[:,-1,:] = source
                        return result
                    logits = model.run_with_hooks(clean, return_type='logits', fwd_hooks=[(HOOK,patch)])
                    v = logits[0,-1].float()
                    patched = float((v[answer]-v[wrong]).item())
                    base = old_rows[p.id]['clean_margin']
                    rows.append({'id':p.id,'partner_id':prompts[order[i]].id,
                                 'shuffled_margin':patched,'shuffled_signed_effect':base-patched,
                                 'main_signed_effect':old_rows[p.id]['layers'][25]['signed_effect']})
            path = OUT/f'shuffled_s{seed}_{template}_{lang}.json'
            path.write_text(json.dumps({'seed':seed,'template':template,'language':lang,
                                        'direction':'unrelated corrupted MLP out into clean final token at layer 25',
                                        'rows':rows},indent=2)+chr(10))
            print(path.name, len(rows), flush=True)
