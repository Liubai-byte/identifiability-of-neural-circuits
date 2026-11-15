#!/usr/bin/env python3
"""Paired summaries for component removal/restoration and full generations."""
import json
from pathlib import Path
import numpy as np

ROOT = Path('analysis/cross_language_mechanism_confirm')
manifest = json.loads((ROOT / 'content_language_manifest.json').read_text())
ids = manifest['selected_ids']
exact_ids = [sid for sid in ids if manifest['donors'][sid]['lexical_matches'] == 4]
rng = np.random.default_rng(20261115)

def load(name):
    return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]

def stat(x):
    x = np.asarray(x, dtype=float)
    assert np.isfinite(x).all()
    draw = rng.integers(len(x), size=(5000, len(x)))
    return {'n': len(x), 'mean': float(x.mean()),
            'ci95': [float(v) for v in np.percentile(x[draw].mean(axis=1), [2.5,97.5])],
            'positive': int((x > 0).sum()), 'negative': int((x < 0).sum())}

score = {lang: load(f'component_score_{lang}.jsonl') for lang in ('en','zh')}
score_map = {lang: {(r['source_id'],r['component'],r['intervention']):r for r in score[lang]} for lang in score}
assert all(len(score[lang]) == 79*6*3 and len(score_map[lang]) == len(score[lang]) for lang in score)
summary = {'definition': 'Positive zero/corrupted_on_clean = clean candidate margin minus patched margin (damage); positive clean_on_corrupted = patched margin minus corrupted margin (restoration). Paired source-ID bootstrap 5000, seed 20261115.', 'score': {}}
for subset_name, subset_ids in [('all',ids),('exact_frame',exact_ids)]:
    summary['score'][subset_name] = {}
    for comp in ('mlp23','mlp24','mlp25','attn23','attn24','attn25'):
        summary['score'][subset_name][comp] = {}
        for intervention in ('zero_on_clean','corrupted_on_clean','clean_on_corrupted'):
            def values(lang):
                rows=[score_map[lang][sid,comp,intervention] for sid in subset_ids]
                if intervention=='clean_on_corrupted':
                    return np.array([r['patched_margin']-r['corrupted_margin'] for r in rows])
                return np.array([r['clean_margin']-r['patched_margin'] for r in rows])
            en, zh = values('en'), values('zh')
            summary['score'][subset_name][comp][intervention] = {'en':stat(en),'zh':stat(zh),'en_minus_zh':stat(en-zh)}

if all((ROOT / f'component_generation_{lang}_exactframe20.jsonl').exists() for lang in ('en','zh')):
    summary['generation'] = {}
    for lang in ('en','zh'):
        rows=load(f'component_generation_{lang}_exactframe20.jsonl')
        assert len(rows)==20*(18+2)
        bykey={(r['source_id'],r['component'],r['intervention'],r['recipient']):r for r in rows}
        baseline={condition:{sid:bykey[sid,'baseline','baseline',condition]['classification'] for sid in exact_ids} for condition in ('clean','corrupted')}
        summary['generation'][lang]={'baseline':{condition:{label:list(baseline[condition].values()).count(label) for label in ('answer','alternative','ambiguous')} for condition in baseline}, 'components':{}}
        for comp in ('mlp23','mlp24','mlp25','attn23','attn24','attn25'):
            summary['generation'][lang]['components'][comp]={}
            for intervention in ('zero_on_clean','corrupted_on_clean','clean_on_corrupted'):
                recipient='corrupted' if intervention=='clean_on_corrupted' else 'clean'
                rr=[bykey[sid,comp,intervention,recipient] for sid in exact_ids]
                summary['generation'][lang]['components'][comp][intervention]={
                    'answer':sum(r['classification']=='answer' for r in rr),
                    'alternative':sum(r['classification']=='alternative' for r in rr),
                    'ambiguous':sum(r['classification']=='ambiguous' for r in rr),
                    'changed_from_baseline':sum(r['classification']!=baseline[recipient][r['source_id']] for r in rr),
                    'changed_first_token':sum(r['generated_token_ids'][0]!=bykey[r['source_id'],'baseline','baseline',recipient]['generated_token_ids'][0] for r in rr)}
                assert all(r['generated_token_ids'][0]==score_map[lang][r['source_id'],comp,intervention]['argmax_token_id'] for r in rr)
(ROOT / 'component_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+chr(10))
print('score rows:', {k:len(v) for k,v in score.items()})
for comp in ('mlp23','mlp24','mlp25','attn23','attn24','attn25'):
 print(comp, {i:{l:round(summary['score']['all'][comp][i][l]['mean'],3) for l in ('en','zh','en_minus_zh')} for i in ('zero_on_clean','corrupted_on_clean','clean_on_corrupted')})
if 'generation' in summary:
 print('generation baseline:',{l:summary['generation'][l]['baseline'] for l in ('en','zh')})
 print('generation mlp25:',{l:summary['generation'][l]['components']['mlp25'] for l in ('en','zh')})
