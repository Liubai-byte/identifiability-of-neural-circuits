"""Run frozen bilingual per-sample, per-layer MLP patching with resumable JSON."""
import hashlib
import json
import random
import subprocess
from glob import glob
from pathlib import Path
import torch
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis' / 'cross_language_stability'
MODEL = glob('/ai/B/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/*')[0]
LAYERS = list(range(26))
HOOKS = {i: f'blocks.{i}.hook_mlp_out' for i in LAYERS}
TASKS = {(s,t,l): TaskSpec.from_json(OUT / f'task_s{s}_{t}_{l}.json')
         for s in (11,29) for t in ('original','framed') for l in ('en','zh')}
model = ActivationPatching(model_path=MODEL,device='cuda:0',dtype='bfloat16',position_alignment='answer_relative')._load_model(TASKS[11,'original','en'])
model.eval()

def margin(logits, answer, wrong):
    v = logits[0,-1].float()
    return float((v[answer]-v[wrong]).item())

def dump(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+chr(10))
    temp.replace(path)

for seed in (11,29):
    for template in ('original','framed'):
        for lang in ('en','zh'):
            task = TASKS[seed,template,lang]
            path = OUT / f'patch_s{seed}_{template}_{lang}.json'
            rows = json.loads(path.read_text())['rows'] if path.exists() else []
            seen = {r['id'] for r in rows}
            for p in task.prompts:
                if p.id in seen: continue
                clean_tokens = model.to_tokens(p.clean)
                corrupt_tokens = model.to_tokens(p.corrupted)
                assert clean_tokens.shape == corrupt_tokens.shape
                pos = clean_tokens.shape[1]-1
                answer = model.to_single_token(p.answer_token)
                wrong = model.to_single_token(p.incorrect_answer_token)
                control_seed = int(hashlib.sha256((p.id+lang).encode()).hexdigest()[:16],16)
                control_pos = random.Random(control_seed).randrange(1,pos)
                with torch.inference_mode():
                    clean_logits = model(clean_tokens,return_type='logits')
                    corrupt_logits, cache = model.run_with_cache(corrupt_tokens,names_filter=lambda name: name in HOOKS.values(),return_type='logits')
                    clean = margin(clean_logits,answer,wrong)
                    corrupt = margin(corrupt_logits,answer,wrong)
                    clean_greedy = int(clean_logits[0,-1].argmax().item())
                    corrupt_greedy = int(corrupt_logits[0,-1].argmax().item())
                    layer_rows = []
                    for layer in LAYERS:
                        hook = HOOKS[layer]
                        source = cache[hook]
                        def run_patch(at):
                            def patch(act, hook):
                                result = act.clone()
                                result[:,at,:] = source[:,at,:]
                                return result
                            return margin(model.run_with_hooks(clean_tokens,return_type='logits',fwd_hooks=[(hook,patch)]),answer,wrong)
                        patched = run_patch(pos)
                        control = run_patch(control_pos)
                        layer_rows.append({'layer':layer,'patched_margin':patched,'control_margin':control,
                                           'signed_effect':clean-patched,'signed_displacement':patched-clean,
                                           'control_signed_effect':clean-control})
                rows.append({'id':p.id,'clean_margin':clean,'corrupted_margin':corrupt,
                             'clean_greedy_id':clean_greedy,'corrupted_greedy_id':corrupt_greedy,
                             'answer_id':answer,'wrong_id':wrong,'control_position':control_pos,'layers':layer_rows})
                dump(path,{'seed':seed,'template':template,'language':lang,'direction':'corrupted MLP out into clean final token',
                           'rows':rows})
                print(seed,template,lang,len(rows),'/',len(task.prompts),flush=True)
            assert len(rows)==len(task.prompts)
print('DONE',flush=True)
