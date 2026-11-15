"""Freeze disjoint seed cohorts and two bilingual templates before patching."""
import hashlib
import json
import random
from pathlib import Path
from glob import glob
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'analysis' / 'cross_language_flip_screen'
OUT = ROOT / 'analysis' / 'cross_language_stability'
OUT.mkdir(exist_ok=True)
source = {lang: json.loads((SRC / f'task_{lang}_greedy_valid.json').read_text()) for lang in ('en', 'zh')}
by_lang = {lang: {p['id']: p for p in source[lang]['prompts']} for lang in ('en', 'zh')}
ids = list(by_lang['en'])
assert set(ids) == set(by_lang['zh']) and len(ids) == 33
cohort_11 = random.Random(11).sample(ids, 16)
remaining = [i for i in ids if i not in cohort_11]
cohort_29 = random.Random(29).sample(remaining, len(remaining))
assert len(set(cohort_11 + cohort_29)) == 33
model_dir = glob('/ai/B/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/*')[0]
tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
manifest = {'source': 'cross_language_flip_screen/task_{lang}_greedy_valid.json',
            'screening': 'only unpatched raw greedy A-to-B in both languages',
            'cohorts': {'11': cohort_11, '29': cohort_29},
            'templates': {'original': 'source prompt unchanged',
                          'framed': {'en': 'In this story, ', 'zh': '在这个故事里，'}},
            'patching_selection': 'none', 'records': []}
for seed, cohort in ((11, cohort_11), (29, cohort_29)):
    for template in ('original', 'framed'):
        for lang in ('en', 'zh'):
            rows = []
            for item_id in cohort:
                p = dict(by_lang[lang][item_id])
                prefix = '' if template == 'original' else ('In this story, ' if lang == 'en' else '在这个故事里，')
                p['clean'] = prefix + p['clean']
                p['corrupted'] = prefix + p['corrupted']
                p['id'] = f'{item_id}__s{seed}__{template}'
                lengths = [len(tok.encode(p[k])) for k in ('clean', 'corrupted')]
                assert lengths[0] == lengths[1], (p['id'], lang, lengths)
                assert len(tok.encode(p['answer_token'], add_special_tokens=False)) == 1
                assert len(tok.encode(p['incorrect_answer_token'], add_special_tokens=False)) == 1
                p['answer_position'] = lengths[0] - 1
                rows.append(p)
                manifest['records'].append({'id': p['id'], 'source_id': item_id, 'seed': seed,
                                            'template': template, 'language': lang, 'token_length': lengths[0]})
            task = dict(source[lang])
            task['prompts'] = rows
            task['component_scope'] = dict(task['component_scope'])
            task['component_scope']['token_positions'] = sorted({p['answer_position'] for p in rows})
            path = OUT / f'task_s{seed}_{template}_{lang}.json'
            path.write_text(json.dumps(task, ensure_ascii=False, indent=2) + chr(10))
            manifest.setdefault('sha256', {})[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
(OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + chr(10))
print('frozen', len(ids), 'pairs,', len(manifest['records']), 'language-specific task rows')
