"""Freeze the bilingual cohort using only unpatched outputs and fixed donor rules."""
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis'/'cross_language_mechanism_confirm'
LANGS=('en','zh')
tasks={k:json.loads((OUT/f'task_{k}_test.json').read_text()) for k in LANGS}
base={k:{r['id']:r for r in json.loads((OUT/f'baseline_{k}_test.json').read_text())} for k in LANGS}
gen={k:{(r['id'],r['condition']):r for r in map(json.loads,(OUT/f'generation_{k}.jsonl').read_text().splitlines())} for k in LANGS}
ids=[p['id'] for p in tasks['en']['prompts']]
assert ids==[p['id'] for p in tasks['zh']['prompts']]
assert all(len(gen[k])==2*len(ids) for k in LANGS)

def margin(r):return r['clean_logit_diff']>0 and r['corrupted_logit_diff']<0
def greedy(r):return r['clean_top_token_id']==r['answer_token_id'] and r['corrupted_top_token_id']==r['incorrect_token_id']
def full(k,i):return gen[k][i,'clean']['classification']=='answer' and gen[k][i,'corrupted']['classification']=='alternative'
strict=[i for i in ids if all(greedy(base[k][i]) for k in LANGS)]
controls={}
no_controls=[]
for i in strict:
    controls[i]={}
    for k in LANGS:
        target=base[k][i]
        choices=[r for j,r in base[k].items() if j!=i and r['token_length']==target['token_length']]
        choices.sort(key=lambda r:(abs(r['clean_logit_diff']-target['clean_logit_diff'])+abs(r['corrupted_logit_diff']-target['corrupted_logit_diff']),r['id']))
        controls[i][k]=[r['id'] for r in choices[:3]]
    if any(len(controls[i][k])<3 for k in LANGS):no_controls.append(i)
selected=[i for i in strict if i not in no_controls]
summary={'candidate_pairs':len(ids),'per_language':{},'paired_candidate_margin_flip':sum(all(margin(base[k][i]) for k in LANGS) for i in ids),'paired_strict_greedy_flip':len(strict),'strict_ids_without_three_matched_donors':no_controls,'selected_pairs_for_later_patching':len(selected),'selected_ids':selected,'control_donor_ids':{i:controls[i] for i in selected},'paired_full_answer_flip_in_strict':sum(all(full(k,i) for k in LANGS) for i in strict),'selection_uses_patching_results':False,'full_answer_used_for_selection':False}
for k in LANGS:
    summary['per_language'][k]={'candidate_margin_flip':sum(margin(base[k][i]) for i in ids),'candidate_greedy_flip':sum(greedy(base[k][i]) for i in ids),'strict_full_answer_flip':sum(full(k,i) for i in strict),'strict_full_answer_flip_denominator':len(strict),'strict_clean_classification':dict(Counter(gen[k][i,'clean']['classification'] for i in strict)),'strict_corrupted_classification':dict(Counter(gen[k][i,'corrupted']['classification'] for i in strict))}
    selected_task={**tasks[k],'prompts':[p for p in tasks[k]['prompts'] if p['id'] in selected]}
    (OUT/f'task_{k}_selected.json').write_text(json.dumps(selected_task,ensure_ascii=False,indent=2)+chr(10))
(OUT/'screen_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+chr(10))
print(json.dumps({k:v for k,v in summary.items() if k not in ('selected_ids','control_donor_ids')},ensure_ascii=False,indent=2))
