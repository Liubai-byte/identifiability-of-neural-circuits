"""Audit paired signed layer-25 effects and random-position controls."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis' / 'cross_language_stability'
items = {}
prompts = {}
for seed in (11, 29):
    for template in ('original', 'framed'):
        for lang in ('en', 'zh'):
            run = json.loads((OUT / f'patch_s{seed}_{template}_{lang}.json').read_text())
            task = json.loads((OUT / f'task_s{seed}_{template}_{lang}.json').read_text())
            for r, p in zip(run['rows'], task['prompts']):
                assert r['id'] == p['id']
                source = r['id'].split('__')[0]
                key = (source, template)
                z = r['layers'][25]
                items[(key, lang)] = {
                    'seed': seed, 'id': r['id'], 'source_id': source, 'template': template,
                    'language': lang, 'clean_margin': r['clean_margin'],
                    'corrupted_margin': r['corrupted_margin'],
                    'effect': z['signed_effect'], 'control': z['control_signed_effect'],
                    'control_position': r['control_position'],
                    'raw_flip': r['clean_greedy_id'] != r['corrupted_greedy_id'],
                }
                prompts[(key, lang)] = {'clean': p['clean'], 'corrupted': p['corrupted'],
                                        'answer': p['answer_token'], 'wrong': p['incorrect_answer_token']}
keys = sorted({key for key, lang in items})
assert len(keys) == 66 and len(items) == 132
rows = []
for key in keys:
    en, zh = items[(key, 'en')], items[(key, 'zh')]
    assert en['source_id'] == zh['source_id'] and en['template'] == zh['template']
    rows.append({'source_id': key[0], 'template': key[1], 'seed': en['seed'],
                 'en_effect': en['effect'], 'zh_effect': zh['effect'],
                 'en_control': en['control'], 'zh_control': zh['control'],
                 'en_clean_margin': en['clean_margin'], 'zh_clean_margin': zh['clean_margin'],
                 'en_corrupted_margin': en['corrupted_margin'], 'zh_corrupted_margin': zh['corrupted_margin'],
                 'en_raw_flip': en['raw_flip'], 'zh_raw_flip': zh['raw_flip'],
                 'contrast': en['effect'] - zh['effect']})

def avg(records, field):
    return float(np.mean([r[field] for r in records]))

def signs(records, field):
    a = np.array([r[field] for r in records])
    return {'negative': int((a < -1e-6).sum()), 'zero': int((abs(a) <= 1e-6).sum()),
            'positive': int((a > 1e-6).sum()), 'median': float(np.median(a))}

def stats(records):
    return {
        'n': len(records), 'mean_en': avg(records, 'en_effect'), 'mean_zh': avg(records, 'zh_effect'),
        'mean_contrast': avg(records, 'contrast'),
        'en_signs': signs(records, 'en_effect'), 'zh_signs': signs(records, 'zh_effect'),
        'opposite_en_negative_zh_positive': sum(r['en_effect'] < -1e-6 and r['zh_effect'] > 1e-6 for r in records),
        'mean_en_control': avg(records, 'en_control'), 'mean_zh_control': avg(records, 'zh_control'),
        'mean_en_effect_minus_control': avg(records, 'en_effect')-avg(records, 'en_control'),
        'mean_zh_effect_minus_control': avg(records, 'zh_effect')-avg(records, 'zh_control'),
        'mean_en_clean_margin': avg(records, 'en_clean_margin'),
        'mean_zh_clean_margin': avg(records, 'zh_clean_margin'),
        'mean_en_corrupted_margin': avg(records, 'en_corrupted_margin'),
        'mean_zh_corrupted_margin': avg(records, 'zh_corrupted_margin'),
    }

by_source = defaultdict(list)
for r in rows:
    by_source[r['source_id']].append(r)
assert len(by_source) == 33 and all(len(v) == 2 for v in by_source.values())
source_rows = []
for sid, rs in sorted(by_source.items()):
    source_rows.append({'source_id': sid, **{f: avg(rs, f) for f in
        ('en_effect','zh_effect','en_control','zh_control','contrast','en_clean_margin','zh_clean_margin','en_corrupted_margin','zh_corrupted_margin')}})

# Paired cluster bootstrap: both templates of a source ID travel together.
rng = np.random.default_rng(20261115)
ids = sorted(by_source)
metrics = ('mean_en','mean_zh','mean_contrast','mean_en_control','mean_zh_control',
           'mean_en_effect_minus_control','mean_zh_effect_minus_control')
draws = {m: [] for m in metrics}
for _ in range(2000):
    sampled = rng.choice(ids, len(ids), replace=True)
    s = stats([r for sid in sampled for r in by_source[sid]])
    for m in metrics:
        draws[m].append(s[m])
ci = {m: [float(v) for v in np.percentile(draws[m], [2.5, 97.5])] for m in metrics}

summary = {'pooled': stats(rows), 'ci95': ci,
           'original': stats([r for r in rows if r['template']=='original']),
           'framed': stats([r for r in rows if r['template']=='framed']),
           'seed11': stats([r for r in rows if r['seed']==11]),
           'seed29': stats([r for r in rows if r['seed']==29]),
           'source_average': stats(source_rows),
           'leave_one_source_out_contrast_range': [min(avg([r for r in rows if r['source_id']!=sid], 'contrast') for sid in ids),
                                                   max(avg([r for r in rows if r['source_id']!=sid], 'contrast') for sid in ids)],
           'template_sign_agreement': {
               lang: sum(np.sign(next(r[f'{lang}_effect'] for r in rs if r['template']=='original')) ==
                         np.sign(next(r[f'{lang}_effect'] for r in rs if r['template']=='framed'))
                         for rs in by_source.values()) for lang in ('en','zh')},
           'source_ids': len(ids), 'paired_template_rows': len(rows)}

with (OUT / 'direction_cases.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator=chr(10)); w.writeheader(); w.writerows(rows)
(OUT / "direction_diagnostics.json").write_text(json.dumps(summary, indent=2, default=int)+chr(10))
print(json.dumps(summary, indent=2, default=int))
print('MOST NEGATIVE CONTRASTS')
for r in sorted(rows, key=lambda r:r['contrast'])[:5]:
    print(r['source_id'], r['template'], 'EN', round(r['en_effect'],3), 'ZH',round(r['zh_effect'],3),
          'EN_CTRL',round(r['en_control'],3),'ZH_CTRL',round(r['zh_control'],3))
    print(' EN:', prompts[((r['source_id'],r['template']),'en')]['clean'])
    print(' ZH:', prompts[((r['source_id'],r['template']),'zh')]['clean'])
