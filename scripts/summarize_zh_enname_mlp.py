"""Summarize the matched Method B ZH-EN-name MLP extension."""
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis' / 'cross_language_mechanism_confirm'
MANIFEST = json.loads((OUT / 'content_language_manifest.json').read_text())
IDS = MANIFEST['selected_ids']
LABELS = [f'mlp{layer}' for layer in (23, 24, 25)]
INTERVENTIONS = ('zero_on_clean', 'corrupted_on_clean', 'clean_on_corrupted')


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def effect(row):
    if row['intervention'] == 'clean_on_corrupted':
        return row['patched_margin'] - row['corrupted_margin']
    return row['clean_margin'] - row['patched_margin']


def summarize(values):
    assert len(values) == 79
    rng = random.Random(20261115)
    draws = sorted(sum(values[rng.randrange(79)] for _ in range(79)) / 79 for _ in range(5000))
    return {'n': 79, 'mean': sum(values) / 79,
            'ci95': [draws[124], draws[4874]],
            'positive': sum(x > 0 for x in values), 'negative': sum(x < 0 for x in values)}


def main():
    scores = {}
    for lang in ('en', 'zh', 'zh_enname'):
        path = OUT / f'component_score_{lang}.jsonl'
        rows = [r for r in read_jsonl(path) if r['component'] in LABELS]
        expected = 79 * 3 * 3
        assert len(rows) == expected, (path, len(rows), expected)
        scores[lang] = {(r['source_id'], r['component'], r['intervention']): r for r in rows}
        assert set(scores[lang]) == {(sid, label, intervention) for sid in IDS
                                     for label in LABELS for intervention in INTERVENTIONS}
    summary = {'cohort_source': 'Method B content_language_manifest.json selected_ids',
               'selected_ids': IDS, 'definition': 'Positive zero/corrupted_on_clean = clean candidate margin minus patched margin; positive clean_on_corrupted = patched minus corrupted margin. Paired source-ID bootstrap 5000, seed 20261115.',
               'score': {}, 'generation': {}}
    for label in LABELS:
        summary['score'][label] = {}
        for intervention in INTERVENTIONS:
            vals = {lang: [effect(scores[lang][(sid, label, intervention)]) for sid in IDS]
                    for lang in scores}
            item = {lang: summarize(vals[lang]) for lang in vals}
            item['mixed_minus_zh'] = summarize([a - b for a, b in zip(vals['zh_enname'], vals['zh'])])
            item['mixed_minus_en'] = summarize([a - b for a, b in zip(vals['zh_enname'], vals['en'])])
            summary['score'][label][intervention] = item
    gen_path = OUT / 'component_generation_zh_enname_exactframe20.jsonl'
    if gen_path.exists() and len(read_jsonl(gen_path)) == 20 * (2 + 3 * 3):
        gen_rows = read_jsonl(gen_path)
        assert len(gen_rows) == 20 * (2 + 3 * 3), len(gen_rows)
        fixed_ids = [sid for sid in IDS if MANIFEST['donors'][sid]['lexical_matches'] == 4]
        assert len(fixed_ids) == 20
        assert {r['source_id'] for r in gen_rows} == set(fixed_ids)
        baselines = {(r['source_id'], r['recipient']): r['classification'] for r in gen_rows
                     if r['component'] == 'baseline'}
        summary['generation']['baseline'] = {c: dict(Counter(baselines[(sid, c)] for sid in fixed_ids))
                                             for c in ('clean', 'corrupted')}
        for label in LABELS:
            summary['generation'][label] = {}
            for intervention in INTERVENTIONS:
                rows = [r for r in gen_rows if r['component'] == label and r['intervention'] == intervention]
                assert len(rows) == 20
                transitions = Counter(f"{baselines[(r['source_id'], r['recipient'])]}->{r['classification']}" for r in rows)
                summary['generation'][label][intervention] = {'n': 20, 'transitions': dict(transitions)}
    path = OUT / 'zh_enname_mlp_summary.json'
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print('saved', path)
    for label in LABELS:
        print(label, 'corrupted_on_clean', {k: round(v['mean'], 3) for k, v in summary['score'][label]['corrupted_on_clean'].items()})
    if summary['generation']:
        print('generation', json.dumps(summary['generation'], ensure_ascii=False))


if __name__ == '__main__':
    main()
