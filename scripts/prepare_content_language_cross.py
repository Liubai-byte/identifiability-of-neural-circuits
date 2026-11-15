"""Freeze a 2x2 donor-content by donor-language design, before model patching."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis' / 'cross_language_mechanism_confirm'
load = lambda name: json.loads((OUT / name).read_text())
en_task, zh_task = (load(f'task_{lang}_test.json') for lang in ('en', 'zh'))
tasks = {lang: {p['id']: p for p in task['prompts']} for lang, task in (('en', en_task), ('zh', zh_task))}
base = {lang: {p['id']: p for p in load(f'baseline_{lang}_test.json')} for lang in ('en', 'zh')}
selected = load('screen_summary.json')['selected_ids']
assert len(selected) == 79 and len(set(selected)) == 79
pattern = re.compile(r'^(When|Then,|After) ([A-Za-z]+) and ([A-Za-z]+) went to the ([A-Za-z]+)([,.]) ([A-Za-z]+) (handed|passed|gave) (a|the) ([A-Za-z]+) to$')

def features(prompt):
    m = pattern.fullmatch(prompt['clean'])
    assert m is not None, prompt['id']
    start, a, b, place, punct, actor, verb, article, obj = m.groups()
    assert actor == b
    return (start, place, verb, obj)

def pair_disjoint(a, b, lang):
    x = tasks[lang][a]; y = tasks[lang][b]
    return {x['answer_token'].strip(), x['incorrect_answer_token'].strip()}.isdisjoint(
        {y['answer_token'].strip(), y['incorrect_answer_token'].strip()})

f = {sid: features(p) for sid, p in tasks['en'].items()}
donors = {}
for sid in selected:
    candidates = []
    for did in tasks['en']:
        if did == sid or not all(pair_disjoint(sid, did, lang) for lang in ('en', 'zh')):
            continue
        same = tuple(f[sid][i] == f[did][i] for i in range(4))
        lexical = sum(same)
        margin_gap = sum(abs(base[lang][sid]['clean_logit_diff'] - base[lang][did]['clean_logit_diff']) +
                         abs(base[lang][sid]['corrupted_logit_diff'] - base[lang][did]['corrupted_logit_diff'])
                         for lang in ('en', 'zh'))
        length_gap = sum(abs(base[lang][sid]['token_length'] - base[lang][did]['token_length']) for lang in ('en', 'zh'))
        candidates.append((-lexical, length_gap, margin_gap, did, same))
    assert candidates, sid
    chosen = min(candidates)
    donors[sid] = {'different_id': chosen[3], 'same_features': list(chosen[4]),
                   'lexical_matches': -chosen[0], 'length_gap': chosen[1],
                   'margin_gap': chosen[2]}
manifest = {
    'hypothesis': 'For each fixed recipient, patch corrupted donor vectors crossing donor content (same ID vs another ID with disjoint answer pair) and donor language (recipient language vs translation).',
    'selected_ids': selected,
    'donor_selection': 'Among disjoint-answer donors, maximize exact matches in start/place/verb/object, then minimize combined EN+ZH token-length gap, then clean/corrupt baseline margin gap, with ID tie-break. No patch outcome used.',
    'donors': donors,
    'task_sha256': {lang: hashlib.sha256((OUT / f'task_{lang}_test.json').read_bytes()).hexdigest() for lang in ('en', 'zh')},
    'feature_match_counts': dict(Counter(str(x['lexical_matches']) for x in donors.values())),
}
(OUT / 'content_language_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + chr(10))
print('frozen 79 pairs; lexical matches:', manifest['feature_match_counts'])
print('same exact frame:', sum(x['lexical_matches'] == 4 for x in donors.values()))
print('zero length gap:', sum(x['length_gap'] == 0 for x in donors.values()))
