"""Patch layer-25 MLP vectors with a frozen 2x2 content-by-language donor design."""
import argparse
import json
from glob import glob
from pathlib import Path

import torch
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis' / 'cross_language_mechanism_confirm'
MANIFEST = json.loads((OUT / 'content_language_manifest.json').read_text())
HOOK = 'blocks.25.hook_mlp_out'
MODEL = glob('/ai/B/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/*')[0]

def load(lang):
    task = TaskSpec.from_json(OUT / f'task_{lang}_test.json')
    return {p.id: p for p in task.prompts}

def run(limit):
    prompts = {lang: load(lang) for lang in ('en', 'zh')}
    base = {lang: {r['id']: r for r in json.loads((OUT / f'baseline_{lang}_test.json').read_text())} for lang in ('en', 'zh')}
    ids = MANIFEST['selected_ids'][:limit or None]
    needed = set(ids) | {MANIFEST['donors'][sid]['different_id'] for sid in ids}
    model = ActivationPatching(model_path=MODEL, device='cuda:0', dtype='bfloat16', position_alignment='answer_relative')._load_model(TaskSpec.from_json(OUT / 'task_en_test.json'))
    model.eval()
    assert HOOK in model.hook_dict
    sources = {}
    with torch.inference_mode():
        for lang in ('en', 'zh'):
            for j, sid in enumerate(sorted(needed), 1):
                _, cache = model.run_with_cache(model.to_tokens(prompts[lang][sid].corrupted), names_filter=lambda name: name == HOOK, return_type=None)
                sources[(lang, sid)] = cache[HOOK][0, -1].detach().clone()
                del cache
            print('cached', lang, len(needed), flush=True)
        for lang in ('en', 'zh'):
            other = 'zh' if lang == 'en' else 'en'
            suffix = f'_smoke{limit}' if limit else ''
            path = OUT / f'content_language_cross_{lang}{suffix}.jsonl'
            with path.open('w') as output:
                for j, sid in enumerate(ids, 1):
                    p = prompts[lang][sid]
                    did = MANIFEST['donors'][sid]['different_id']
                    keys = [(lang, sid), (lang, did), (other, sid), (other, did)]
                    vectors = torch.stack([sources[key] for key in keys])
                    def patch(act, hook, vec=vectors):
                        out = act.clone()
                        out[:, -1, :] = vec
                        return out
                    toks = model.to_tokens(p.clean)
                    logits = model.run_with_hooks(toks.repeat(4, 1), return_type='logits', fwd_hooks=[(HOOK, patch)])
                    answer = model.to_single_token(p.answer_token)
                    wrong = model.to_single_token(p.incorrect_answer_token)
                    margins = (logits[:, -1, answer].float() - logits[:, -1, wrong].float()).tolist()
                    row = {'source_id': sid, 'recipient_language': lang, 'donor_id_different': did,
                           'lexical_matches': MANIFEST['donors'][sid]['lexical_matches'],
                           'conditions': ['same_content_same_language', 'different_content_same_language',
                                          'same_content_other_language', 'different_content_other_language'],
                           'patched_margins': margins,
                           'clean_margin': float(base[lang][sid]['clean_logit_diff']),
                           'corrupted_margin': float(base[lang][sid]['corrupted_logit_diff']),
                           'donor_vector_norms': torch.linalg.vector_norm(vectors.float(), dim=1).tolist()}
                    output.write(json.dumps(row, ensure_ascii=False) + chr(10))
                    output.flush()
                    if j % 20 == 0 or j == len(ids):
                        print('done', lang, j, '/', len(ids), flush=True)
            print('saved', path, flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    run(ap.parse_args().limit)
