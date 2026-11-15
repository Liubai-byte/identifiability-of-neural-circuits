"""Run frozen bilingual matched and deranged final-token patch interventions."""
import argparse
import json
from glob import glob
from pathlib import Path
import torch
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis/cross_language_direction_validation'
MAN = json.loads((OUT / 'manifest.json').read_text())
MODEL = glob('/ai/B/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/*')[0]
HOOKS = {(layer, component): f'blocks.{layer}.hook_{component}' for layer in MAN['layers'] for component in MAN['components']}

parser = argparse.ArgumentParser()
parser.add_argument('--limit', type=int, default=0)
parser.add_argument('--template', choices=['original', 'framed'])
parser.add_argument('--language', choices=['en', 'zh'])
args = parser.parse_args()
first = TaskSpec.from_json(OUT / 'task_original_en.json')
model = ActivationPatching(model_path=MODEL, device='cuda:0', dtype='bfloat16', position_alignment='answer_relative')._load_model(first)
model.eval()

def margin(logits, answer, wrong):
    v = logits[0, -1].float()
    return float((v[answer] - v[wrong]).item())

def patched(tokens, hook_name, source, answer, wrong):
    def patch(act, hook):
        result = act.clone()
        result[:, -1, :] = source
        return result
    logits = model.run_with_hooks(tokens, return_type='logits', fwd_hooks=[(hook_name, patch)])
    return margin(logits, answer, wrong)

for template in MAN['templates']:
    if args.template and args.template != template:
        continue
    for lang in ('en', 'zh'):
        if args.language and args.language != lang:
            continue
        task = TaskSpec.from_json(OUT / f'task_{template}_{lang}.json')
        prompts = list(task.prompts)
        if args.limit:
            prompts = prompts[:args.limit]
        ids = [p.id.rsplit('_', 1)[0] for p in prompts]
        full_ids = MAN['source_ids']
        controls = MAN['control_partner_ids'][template][lang]
        output = OUT / (f'smoke_{template}_{lang}.json' if args.limit else f'results_{template}_{lang}.json')
        rows = []
        print('START', template, lang, len(prompts), flush=True)
        with torch.inference_mode():
            cached = []
            for p in list(task.prompts):
                answer = model.to_single_token(p.answer_token)
                wrong = model.to_single_token(p.incorrect_answer_token)
                c = model.to_tokens(p.clean)
                r = model.to_tokens(p.corrupted)
                assert c.shape == r.shape, (p.id, lang)
                assert p.answer_position == c.shape[1] - 1, (p.id, lang, p.answer_position, c.shape)
                c_logits, c_cache = model.run_with_cache(c, names_filter=lambda n: n in HOOKS.values(), return_type='logits')
                r_logits, r_cache = model.run_with_cache(r, names_filter=lambda n: n in HOOKS.values(), return_type='logits')
                cached.append({'id': p.id, 'answer': answer, 'wrong': wrong, 'clean_tokens': c, 'corrupted_tokens': r,
                    'clean_margin': margin(c_logits, answer, wrong), 'corrupted_margin': margin(r_logits, answer, wrong),
                    'clean_top_token_id': int(c_logits[0,-1].argmax().item()), 'corrupted_top_token_id': int(r_logits[0,-1].argmax().item()),
                    'clean_answer_logit': float(c_logits[0,-1,answer].float().item()), 'clean_wrong_logit': float(c_logits[0,-1,wrong].float().item()),
                    'corrupted_answer_logit': float(r_logits[0,-1,answer].float().item()), 'corrupted_wrong_logit': float(r_logits[0,-1,wrong].float().item()),
                    'clean_source': {h: c_cache[h][0,-1,:].clone() for h in HOOKS.values()},
                    'corrupted_source': {h: r_cache[h][0,-1,:].clone() for h in HOOKS.values()}})
            for i, p in enumerate(prompts):
                d = cached[i]
                row = {k: d[k] for k in ('id','clean_margin','corrupted_margin','clean_top_token_id','corrupted_top_token_id','clean_answer_logit','clean_wrong_logit','corrupted_answer_logit','corrupted_wrong_logit')}
                row.update({'source_id': ids[i], 'language': lang, 'template': template,
                    'answer_token_id': int(d['answer']), 'incorrect_token_id': int(d['wrong']),
                    'clean_token_length': int(d['clean_tokens'].shape[1]), 'corrupted_token_length': int(d['corrupted_tokens'].shape[1]), 'patches': {}})
                for (layer, component), hook in HOOKS.items():
                    to_clean = patched(d['clean_tokens'], hook, d['corrupted_source'][hook], d['answer'], d['wrong'])
                    to_corrupted = patched(d['corrupted_tokens'], hook, d['clean_source'][hook], d['answer'], d['wrong'])
                    result = {'corrupted_to_clean_margin': to_clean,
                        'corrupted_to_clean_effect': d['clean_margin'] - to_clean,
                        'clean_to_corrupted_margin': to_corrupted,
                        'clean_to_corrupted_effect': to_corrupted - d['corrupted_margin']}
                    if layer == 25:
                        result['shuffled_corrupted_to_clean_effects'] = []
                        result['shuffled_partner_ids'] = []
                        for order in controls:
                            partner_id = order[full_ids.index(ids[i])]
                            j = full_ids.index(partner_id)
                            shuffled = patched(d['clean_tokens'], hook, cached[j]['corrupted_source'][hook], d['answer'], d['wrong'])
                            result['shuffled_corrupted_to_clean_effects'].append(d['clean_margin'] - shuffled)
                            result['shuffled_partner_ids'].append(partner_id)
                    row['patches'][f'{layer}_{component}'] = result
                rows.append(row)
                output.write_text(json.dumps({'template': template, 'language': lang, 'rows': rows}, ensure_ascii=False, indent=2) + chr(10))
                print('DONE', template, lang, i+1, '/', len(prompts), p.id, flush=True)
        print('SAVED', output.name, len(rows), flush=True)
