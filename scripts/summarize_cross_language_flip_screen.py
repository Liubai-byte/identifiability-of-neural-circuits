"""Summarize preregistered unpatched bilingual behavior without patching results."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / 'analysis' / 'cross_language_flip_screen'
tasks = {lang: json.loads((out / f'task_{lang}_test.json').read_text()) for lang in ('en','zh')}
rows = {lang: json.loads((out / f'baseline_{lang}_test.json').read_text()) for lang in ('en','zh')}
ids = [p['id'] for p in tasks['en']['prompts']]
assert len(ids) == 63 and len(set(ids)) == 63
assert ids == [p['id'] for p in tasks['zh']['prompts']]
assert ids == [r['id'] for r in rows['en']] == [r['id'] for r in rows['zh']]
summary = {'candidate_count': len(ids), 'selection_rule': 'clean_logit_diff > 0 and corrupted_logit_diff < 0 in both languages', 'languages': {}}
valid = {}
for lang in ('en','zh'):
    data = rows[lang]
    flip = {r['id'] for r in data if r['clean_logit_diff'] > 0 and r['corrupted_logit_diff'] < 0}
    valid[lang] = flip
    summary['languages'][lang] = {
        'clean_positive': sum(r['clean_logit_diff'] > 0 for r in data),
        'corrupted_negative': sum(r['corrupted_logit_diff'] < 0 for r in data),
        'pairwise_flip_count': len(flip),
        'pairwise_flip_rate': len(flip) / len(ids),
        'greedy_clean_is_A': sum(r['clean_top_token_id'] == r['answer_token_id'] for r in data),
        'greedy_corrupted_is_B': sum(r['corrupted_top_token_id'] == r['incorrect_token_id'] for r in data),
        'greedy_A_to_B_count': sum(r['clean_top_token_id'] == r['answer_token_id'] and r['corrupted_top_token_id'] == r['incorrect_token_id'] for r in data),
        'greedy_token_changed_count': sum(r['clean_top_token_id'] != r['corrupted_top_token_id'] for r in data),
        'baseline_sha256': hashlib.sha256((out / f'baseline_{lang}_test.json').read_bytes()).hexdigest(),
    }
selected = [i for i in ids if i in valid['en'] and i in valid['zh']]
summary['both_languages_pairwise_flip_count'] = len(selected)
summary['both_languages_pairwise_flip_rate'] = len(selected) / len(ids)
summary['selected_ids'] = selected
summary['excluded_ids'] = [i for i in ids if i not in selected]
greedy_valid = {lang: {r['id'] for r in rows[lang] if r['clean_top_token_id'] == r['answer_token_id'] and r['corrupted_top_token_id'] == r['incorrect_token_id']} for lang in ('en','zh')}
greedy_selected = [i for i in ids if i in greedy_valid['en'] and i in greedy_valid['zh']]
summary['both_languages_greedy_A_to_B_count'] = len(greedy_selected)
summary['both_languages_greedy_A_to_B_rate'] = len(greedy_selected) / len(ids)
summary['greedy_selected_ids'] = greedy_selected
for lang in ('en','zh'):
    task = {**tasks[lang], 'prompts': [p for p in tasks[lang]['prompts'] if p['id'] in greedy_selected]}
    (out / f'task_{lang}_greedy_valid.json').write_text(json.dumps(task, ensure_ascii=False, indent=2) + chr(10))
for lang in ('en','zh'):
    task = {**tasks[lang], 'prompts': [p for p in tasks[lang]['prompts'] if p['id'] in selected]}
    (out / f'task_{lang}_behavior_valid.json').write_text(json.dumps(task, ensure_ascii=False, indent=2) + chr(10))
(out / 'screen_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + chr(10))
print(json.dumps({k:v for k,v in summary.items() if k not in ('selected_ids',)}, ensure_ascii=False, indent=2))
