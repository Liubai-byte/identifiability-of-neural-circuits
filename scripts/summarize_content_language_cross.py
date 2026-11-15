#!/usr/bin/env python3
"""Paired bootstrap contrasts for the frozen content-by-language donor experiment."""
import json
from pathlib import Path
import numpy as np

ROOT = Path('analysis/cross_language_mechanism_confirm')
manifest = json.loads((ROOT / 'content_language_manifest.json').read_text())
ids = manifest['selected_ids']
rows = {lang: {r['source_id']: r for r in map(json.loads, (ROOT / f'content_language_cross_{lang}.jsonl').read_text().splitlines())} for lang in ('en', 'zh')}
assert all(set(v) == set(ids) for v in rows.values())
rng = np.random.default_rng(20261115)

def ci(values):
    values = np.asarray(values, dtype=float)
    assert len(values) and np.isfinite(values).all()
    idx = rng.integers(0, len(values), size=(5000, len(values)))
    lo, hi = np.percentile(values[idx].mean(axis=1), [2.5, 97.5])
    return {'n': len(values), 'mean': float(values.mean()), 'ci95': [float(lo), float(hi)], 'positive': int((values > 0).sum()), 'negative': int((values < 0).sum())}

def contrasts(lang, subids):
    a = np.array([rows[lang][sid]['patched_margins'] for sid in subids], dtype=float)
    # Positive means the same-content corrupted donor reduces clean-answer margin more.
    same_language_content = a[:,1] - a[:,0]
    other_language_content = a[:,3] - a[:,2]
    return {'same_language_content': same_language_content,
            'other_language_content': other_language_content,
            'content_by_donor_language': same_language_content - other_language_content,
            'donor_language_at_same_content': a[:,2] - a[:,0],
            'donor_language_at_different_content': a[:,3] - a[:,1]}

out = {'definitions': {'content_contrast': 'margin(different-content donor) - margin(same-content donor); positive means same-content corrupted donor damages the clean answer more', 'ci': 'paired source-ID bootstrap, 5000 draws, seed 20261115'}, 'subsets': {}}
for name, subids in [('all', ids), ('exact_frame', [sid for sid in ids if manifest['donors'][sid]['lexical_matches'] == 4])]:
    en, zh = (contrasts(lang, subids) for lang in ('en','zh'))
    out['subsets'][name] = {lang: {key: ci(vals) for key, vals in cs.items()} for lang, cs in [('en',en), ('zh',zh)]}
    out['subsets'][name]['en_minus_zh'] = {key: ci(en[key]-zh[key]) for key in en}
(ROOT / 'content_language_summary.json').write_text(json.dumps(out, indent=2, ensure_ascii=False) + chr(10))
for subset in out['subsets']:
    print(subset)
    for lang in ('en','zh','en_minus_zh'):
        print(lang, {k: [round(v['mean'],3), [round(x,3) for x in v['ci95']]] for k,v in out['subsets'][subset][lang].items()})
