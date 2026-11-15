"""Summarize the frozen bilingual held-out activation-patching run."""
import json
from pathlib import Path
from statistics import mean
from scipy.stats import kendalltau, spearmanr

root = Path(__file__).resolve().parents[1]
out = root / 'analysis' / 'cross_language_heldout'
langs = ('en', 'zh')
raw = {x: json.loads((out / f'signed_diagnostics_{x}_test.json').read_text()) for x in langs}
scores = {x: json.loads((out / f'scores_activation_patching_{x}_test.json').read_text()) for x in langs}
rows = {x: raw[x]['rows'] for x in langs}
vectors = {x: [item['score'] for item in scores[x]['component_scores']] for x in langs}
assert all(len(rows[x]) == 40 and len(vectors[x]) == 26 for x in langs)
assert [r['id'] for r in rows['en']] == [r['id'] for r in rows['zh']]
assert all(raw[x]['max_reproduction_error'] == 0 for x in langs)

def top(x, k):
    return [i for i in sorted(range(26), key=lambda i: (-vectors[x][i], i))[:k]]

def effect(row, layer, key):
    return row['clean_logit_diff'] - row['layers'][layer][key]

def half_top(x, sub):
    values = [mean(abs(effect(r, layer, 'patched_logit_diff')) for r in sub) for layer in range(26)]
    return sorted(range(26), key=lambda i: (-values[i], i))[:5]

result = {'split': 'test', 'sample_count_per_language': 40, 'component_count': 26,
          'metric': 'mean absolute clean minus patched answer-token logit margin change',
          'patch_direction': 'clean MLP output replaced with corrupted MLP output',
          'spearman_26_layers': float(spearmanr(vectors['en'], vectors['zh']).statistic),
          'kendall_26_layers': float(kendalltau(vectors['en'], vectors['zh']).statistic),
          'top_k': {}, 'language': {}}
for k in (3, 5, 10):
    a, b = set(top('en', k)), set(top('zh', k))
    result['top_k'][str(k)] = {'en': top('en', k), 'zh': top('zh', k),
                                'overlap': sorted(a & b), 'jaccard': len(a & b) / len(a | b)}
for x in langs:
    sample = rows[x]
    selected = top(x, 5)
    primary = [abs(effect(r, layer, 'patched_logit_diff')) for r in sample for layer in selected]
    control = [abs(effect(r, layer, 'control_patched_logit_diff')) for r in sample for layer in selected]
    result['language'][x] = {
        'clean_positive': sum(r['clean_logit_diff'] > 0 for r in sample),
        'corrupted_negative': sum(r['corrupted_logit_diff'] < 0 for r in sample),
        'corrupted_zero': sum(r['corrupted_logit_diff'] == 0 for r in sample),
        'clean_margin_mean': mean(r['clean_logit_diff'] for r in sample),
        'corrupted_margin_mean': mean(r['corrupted_logit_diff'] for r in sample),
        'top5_primary_abs_mean': mean(primary),
        'top5_random_position_abs_mean': mean(control),
        'half_top5': [half_top(x, sample[:20]), half_top(x, sample[20:])],
        'top5_layers': [{'layer': layer, 'abs_score': vectors[x][layer],
                         'signed_mean': mean(effect(r, layer, 'patched_logit_diff') for r in sample),
                         'positive_effect_count': sum(effect(r, layer, 'patched_logit_diff') > 0 for r in sample)}
                        for layer in selected],
        'max_reproduction_error': raw[x]['max_reproduction_error'],
    }
result['paired_corrupted_negative'] = sum(a['corrupted_logit_diff'] < 0 and b['corrupted_logit_diff'] < 0 for a, b in zip(rows['en'], rows['zh']))
path = out / 'summary.json'
path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + chr(10))
print(json.dumps(result, ensure_ascii=False, indent=2))
