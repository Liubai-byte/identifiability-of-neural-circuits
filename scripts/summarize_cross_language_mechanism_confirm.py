"""Paired-source bootstrap summary for the frozen mechanism confirmation run."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'analysis/cross_language_mechanism_confirm'
CONDITIONS = ['mlp25_last', 'mlp24_last', 'mlp23_last', 'mlp25_minus2', 'mlp25_minus4', 'attn25_last', 'resid25_last']
METRICS = ['target_effect', 'matched_control_effect', 'target_minus_control']
N_BOOT = 5000
SEED = 20261115

def read(template, language):
    data = {}
    for phase in ['primary', 'specificity']:
        path = ROOT / f'patch_{phase}_{template}_{language}.jsonl'
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = row['condition'], row['source_id']
            assert key not in data
            assert row['template'] == template and row['language'] == language
            assert row['donor_ids'][0] == row['source_id'] and len(set(row['donor_ids'])) == 4
            assert np.isclose(row['target_effect'] - row['matched_control_effect'], row['target_minus_control'])
            data[key] = row
    return data

def stat(values, indices):
    boot = values[indices].mean(axis=1)
    return {'mean': float(values.mean()), 'ci95': [float(x) for x in np.percentile(boot, [2.5, 97.5])]}

def main():
    rng = np.random.default_rng(SEED)
    summary = {'seed': SEED, 'bootstrap_replicates': N_BOOT, 'unit': 'paired_source_id', 'n_pairs': 79, 'conditions': {}}
    pairs = []
    for template in ['original', 'framed']:
        data = {lang: read(template, lang) for lang in ['en', 'zh']}
        assert set(data['en']) == set(data['zh'])
        ids = sorted({key[1] for key in data['en']})
        assert len(ids) == 79 and {key[0] for key in data['en']} == set(CONDITIONS)
        indices = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
        summary['conditions'][template] = {}
        for condition in CONDITIONS:
            rows = {lang: [data[lang][condition, source_id] for source_id in ids] for lang in ['en', 'zh']}
            values = {lang: {metric: np.array([row[metric] for row in rows[lang]], dtype=float) for metric in METRICS} for lang in rows}
            result = {lang: {metric: stat(values[lang][metric], indices) for metric in METRICS} for lang in rows}
            difference = values['en']['target_minus_control'] - values['zh']['target_minus_control']
            result['language_difference_en_minus_zh'] = stat(difference, indices)
            result['n_pairs'] = len(ids)
            summary['conditions'][template][condition] = result
            for i, source_id in enumerate(ids):
                pairs.append({'template': template, 'condition': condition, 'source_id': source_id,
                              'en_target': values['en']['target_effect'][i], 'en_control': values['en']['matched_control_effect'][i], 'en_extra': values['en']['target_minus_control'][i],
                              'zh_target': values['zh']['target_effect'][i], 'zh_control': values['zh']['matched_control_effect'][i], 'zh_extra': values['zh']['target_minus_control'][i],
                              'difference_en_minus_zh': difference[i]})
    (ROOT / 'confirmation_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + chr(10))
    with (ROOT / 'confirmation_per_pair.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0]), lineterminator=chr(10))
        writer.writeheader()
        writer.writerows(pairs)
    for template in ['original', 'framed']:
        for condition in CONDITIONS:
            r = summary['conditions'][template][condition]
            print(template, condition, 'EN', r['en']['target_minus_control'], 'ZH', r['zh']['target_minus_control'], 'D', r['language_difference_en_minus_zh'])

if __name__ == '__main__':
    main()
