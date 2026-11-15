"""Freeze patch-unseen bilingual pairs using only source tasks and unpatched logits."""
import hashlib
import json
import random
from glob import glob
from transformers import AutoTokenizer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'analysis' / 'cross_language_flip_screen'
OUT = ROOT / 'analysis' / 'cross_language_direction_validation'
OUT.mkdir(exist_ok=True)
TOK = AutoTokenizer.from_pretrained(glob('/ai/B/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/*')[0], local_files_only=True)

def read(path):
    return json.loads(path.read_text())

tasks = {lang: read(SRC / f'task_{lang}_test.json') for lang in ('en', 'zh')}
base = {lang: {r['id']: r for r in read(SRC / f'baseline_{lang}_test.json')} for lang in ('en', 'zh')}
used = {p['id'] for p in read(SRC / 'task_en_greedy_valid.json')['prompts']}
used |= {p['id'] for p in read(ROOT / 'analysis/cross_language_heldout/task_en_test.json')['prompts']}
by_lang = {lang: {p['id']: p for p in task['prompts']} for lang, task in tasks.items()}
assert set(by_lang['en']) == set(by_lang['zh']) == set(base['en']) == set(base['zh'])
remaining = sorted(set(by_lang['en']) - used)
selected = [i for i in remaining if all(base[lang][i]['clean_logit_diff'] > 0 and base[lang][i]['corrupted_logit_diff'] < 0 for lang in ('en', 'zh'))]
assert len(remaining) == 30 and len(selected) == 29
manifest = {
    'selection': 'all previously unpatched test IDs with clean answer margin > 0 and corrupted answer margin < 0 in both languages; no patch data inspected',
    'candidate_count': len(remaining), 'selected_count': len(selected), 'source_ids': selected,
    'templates': {'original': {'en': '', 'zh': ''}, 'framed': {'en': 'In this story, ', 'zh': '在这个故事里， '}},
    'components': ['mlp_out', 'attn_out'], 'layers': [24, 25],
    'directions': ['corrupted_to_clean', 'clean_to_corrupted'],
    'shuffled_controls': 3, 'shuffle_seed': 20261115,
    'source_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in [SRC / f'task_{lang}_test.json' for lang in ('en','zh')] + [SRC / f'baseline_{lang}_test.json' for lang in ('en','zh')]},
    'rows': []}
for template, prefixes in manifest['templates'].items():
    for lang in ('en', 'zh'):
        prompts = []
        for i in selected:
            p = dict(by_lang[lang][i])
            p['clean'] = prefixes[lang] + p['clean']
            p['corrupted'] = prefixes[lang] + p['corrupted']
            p['id'] = f'{i}_{template}'
            lengths = [len(TOK.encode(p[k])) for k in ('clean', 'corrupted')]
            assert lengths[0] == lengths[1], (p['id'], lang, lengths)
            p['answer_position'] = lengths[0] - 1
            prompts.append(p)
            b = base[lang][i]
            manifest['rows'].append({'id': p['id'], 'source_id': i, 'language': lang, 'template': template,
                'source_clean_margin': b['clean_logit_diff'], 'source_corrupted_margin': b['corrupted_logit_diff'],
                'answer_token_id': b['answer_token_id'], 'incorrect_token_id': b['incorrect_token_id'],
                'source_clean_top_token_id': b['clean_top_token_id'], 'source_corrupted_top_token_id': b['corrupted_top_token_id']})
        task = dict(tasks[lang]); task['prompts'] = prompts
        path = OUT / f'task_{template}_{lang}.json'
        path.write_text(json.dumps(task, ensure_ascii=False, indent=2) + chr(10))
        manifest.setdefault('task_sha256', {})[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for control in range(3):
            rng = random.Random(20261115 + control * 1009 + (template == 'framed') * 101 + (lang == 'zh') * 17)
            order = list(range(len(selected)))
            while True:
                rng.shuffle(order)
                if all(i != j for i, j in enumerate(order)):
                    break
            manifest.setdefault('control_partner_ids', {}).setdefault(template, {}).setdefault(lang, []).append([selected[j] for j in order])
(OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + chr(10))
print('frozen', len(selected), 'pairs, 2 templates, 3 derangements each')
print('ids', selected)
