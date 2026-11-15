import argparse
import json
from glob import glob
from pathlib import Path

import torch
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis' / 'cross_language_mechanism_confirm'
SCREEN = json.loads((OUT / 'screen_summary.json').read_text())
FRAMED = json.loads((OUT / 'framed_control_manifest.json').read_text())
MODEL = glob('/ai/B/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/*')[0]
CONDITIONS = {
    'mlp25_last': ('blocks.25.hook_mlp_out', -1),
    'mlp24_last': ('blocks.24.hook_mlp_out', -1),
    'mlp26_last': ('blocks.26.hook_mlp_out', -1),
    'mlp25_minus2': ('blocks.25.hook_mlp_out', -2),
    'mlp25_minus4': ('blocks.25.hook_mlp_out', -4),
    'attn25_last': ('blocks.25.hook_attn_out', -1),
    'resid25_last': ('blocks.25.hook_resid_post', -1),
}

def run(model, lang, template, names, limit, path):
    task_name = 'test' if template == 'original' else 'framed'
    task = TaskSpec.from_json(OUT / f'task_{lang}_{task_name}.json')
    prompts = {p.id: p for p in task.prompts}
    ids = SCREEN['selected_ids'][:limit]
    donors = ({i: SCREEN['control_donor_ids'][i][lang] for i in ids} if template == 'original' else FRAMED['donors'][lang])
    baselines = ({r['id']: {'clean_margin': r['clean_logit_diff'], 'corrupted_margin': r['corrupted_logit_diff']} for r in json.loads((OUT / f'baseline_{lang}_test.json').read_text())} if template == 'original' else FRAMED['baselines'][lang])
    hooks = {CONDITIONS[name][0] for name in names}
    assert hooks <= set(model.hook_dict), hooks - set(model.hook_dict)
    needed = set(ids)
    for sid in ids:
        needed.update(donors[sid])
    source = {}
    with torch.inference_mode():
        for sid in sorted(needed):
            _, cache = model.run_with_cache(model.to_tokens(prompts[sid].corrupted), names_filter=lambda n: n in hooks, return_type=None)
            source[sid] = {}
            for name in names:
                hook, pos = CONDITIONS[name]
                source[sid][name] = cache[hook][0, pos].detach().clone()
            del cache
    print('cached', lang, template, len(source), 'donors', flush=True)
    with path.open('w') as output, torch.inference_mode():
        for j, sid in enumerate(ids, 1):
            p = prompts[sid]
            toks = model.to_tokens(p.clean)
            answer = model.to_single_token(p.answer_token)
            wrong = model.to_single_token(p.incorrect_answer_token)
            donor_ids = [sid] + list(donors[sid])
            assert len(donor_ids) == 4 and len(set(donor_ids)) == 4
            for name in names:
                hook, pos = CONDITIONS[name]
                vec = torch.stack([source[oid][name] for oid in donor_ids])
                def patch(act, hook, vectors=vec, position=pos):
                    out = act.clone()
                    out[:, position, :] = vectors
                    return out
                logits = model.run_with_hooks(toks.repeat(4, 1), return_type='logits', fwd_hooks=[(hook, patch)])
                margins = (logits[:, -1, answer].float() - logits[:, -1, wrong].float()).tolist()
                baseline = float(baselines[sid]['clean_margin'])
                effects = [baseline - v for v in margins]
                row = {'source_id': sid, 'language': lang, 'template': template, 'condition': name, 'hook': hook, 'token_offset': pos, 'donor_ids': donor_ids, 'clean_margin': baseline, 'corrupted_margin': float(baselines[sid]['corrupted_margin']), 'patched_margins': margins, 'signed_effects': effects, 'target_effect': effects[0], 'matched_control_effect': sum(effects[1:]) / 3, 'target_minus_control': effects[0] - sum(effects[1:]) / 3}
                output.write(json.dumps(row, ensure_ascii=False) + chr(10))
            output.flush()
            if j % 20 == 0 or j == len(ids):
                print('done', lang, template, j, '/', len(ids), flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['primary', 'specificity'], required=True)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    names = ['mlp25_last'] if args.phase == 'primary' else [n for n in CONDITIONS if n != 'mlp25_last']
    model = ActivationPatching(model_path=MODEL, device='cuda:0', dtype='bfloat16', position_alignment='answer_relative')._load_model(TaskSpec.from_json(OUT / 'task_en_test.json'))
    model.eval()
    for template in ('original', 'framed'):
        for lang in ('en', 'zh'):
            suffix = f'_smoke{args.limit}' if args.limit else ''
            path = OUT / f'patch_{args.phase}_{template}_{lang}{suffix}.jsonl'
            run(model, lang, template, names, args.limit or len(SCREEN['selected_ids']), path)
            print('saved', path, flush=True)
