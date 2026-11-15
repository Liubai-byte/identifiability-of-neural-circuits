"""Source-paired summaries and cluster bootstrap for frozen direction validation."""
import csv
import json
import random
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis/cross_language_direction_validation'
MAN = json.loads((OUT/'manifest.json').read_text())
IDS = MAN['source_ids']
TEMPLATES = tuple(MAN['templates'])
LANGS = ('en','zh')
KEYS = ('24_mlp_out','24_attn_out','25_mlp_out','25_attn_out')
rows = {}
for t in TEMPLATES:
    for lang in LANGS:
        data = json.loads((OUT/f'results_{t}_{lang}.json').read_text())['rows']
        assert len(data) == len(IDS) and [r['source_id'] for r in data] == IDS
        rows[t,lang] = {r['source_id']: r for r in data}

metrics = {}
case_rows = []
for i in IDS:
    for t in TEMPLATES:
        for lang in LANGS:
            r = rows[t,lang][i]
            task = json.loads((OUT/f'task_{t}_{lang}.json').read_text())
            prompt = next(p for p in task['prompts'] if p['id'] == r['id'])
            assert r['clean_margin'] > 0 and r['corrupted_margin'] < 0, (i,t,lang)
            assert r['clean_token_length'] == r['corrupted_token_length']
            m = {'clean_margin':r['clean_margin'], 'corrupted_margin':r['corrupted_margin']}
            out = {'source_id':i,'template':t,'language':lang,'clean_prompt':prompt['clean'],'corrupted_prompt':prompt['corrupted'],
                   'answer_token':prompt['answer_token'],'incorrect_answer_token':prompt['incorrect_answer_token'],
                   'answer_token_id':r['answer_token_id'],'incorrect_token_id':r['incorrect_token_id'],
                   'clean_top_token_id':r['clean_top_token_id'],'corrupted_top_token_id':r['corrupted_top_token_id'],
                   'clean_margin':r['clean_margin'],'corrupted_margin':r['corrupted_margin'],
                   'clean_answer_logit':r['clean_answer_logit'],'clean_wrong_logit':r['clean_wrong_logit'],
                   'corrupted_answer_logit':r['corrupted_answer_logit'],'corrupted_wrong_logit':r['corrupted_wrong_logit']}
            for key in KEYS:
                p = r['patches'][key]
                m[f'{key}_damage'] = p['corrupted_to_clean_effect']
                m[f'{key}_rescue'] = p['clean_to_corrupted_effect']
                out[f'{key}_damage'] = p['corrupted_to_clean_effect']
                out[f'{key}_rescue'] = p['clean_to_corrupted_effect']
                if key.startswith('25_'):
                    assert len(p['shuffled_corrupted_to_clean_effects']) == 3
                    control = st.mean(p['shuffled_corrupted_to_clean_effects'])
                    m[f'{key}_shuffled'] = control
                    m[f'{key}_matched_minus_shuffled'] = p['corrupted_to_clean_effect'] - control
                    out[f'{key}_shuffled_mean'] = control
                    out[f'{key}_matched_minus_shuffled'] = m[f'{key}_matched_minus_shuffled']
            metrics[i,t,lang] = m
            case_rows.append(out)

cols = list(case_rows[0])
with (OUT/'cases.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols, lineterminator=chr(10))
    w.writeheader(); w.writerows(case_rows)

source = {}
for i in IDS:
    for lang in LANGS:
        source[i,lang] = {key:st.mean(metrics[i,t,lang][key] for t in TEMPLATES) for key in metrics[i,TEMPLATES[0],lang]}

def ci(values, seed=319):
    x = list(values)
    rng = random.Random(seed)
    draws = sorted(st.mean(x[rng.randrange(len(x))] for _ in x) for _ in range(5000))
    return [round(draws[124],4),round(draws[4874],4)]

def result(values):
    v=list(values)
    return {'mean':round(st.mean(v),4),'ci95':ci(v),'positive':sum(x>0 for x in v),'negative':sum(x<0 for x in v),'zero':sum(x==0 for x in v),'n_sources':len(v)}

summary={'selection':MAN['selection'],'source_count':len(IDS),'templates':list(TEMPLATES),'source_ids':IDS,
         'raw_flip_count_by_language':{lang:sum(all(rows[t,lang][i]['clean_margin']>0 and rows[t,lang][i]['corrupted_margin']<0 for t in TEMPLATES) for i in IDS) for lang in LANGS},
         'per_language':{},'paired_contrast_en_minus_zh':{},'template_sign_agreement':{},'examples':{}}
for lang in LANGS:
    summary['per_language'][lang]={key:result(source[i,lang][key] for i in IDS) for key in source[IDS[0],lang]}
for key in source[IDS[0],'en']:
    summary['paired_contrast_en_minus_zh'][key]=result(source[i,'en'][key]-source[i,'zh'][key] for i in IDS)
    summary['template_sign_agreement'][key]={lang:sum((metrics[i,'original',lang][key]>0)==(metrics[i,'framed',lang][key]>0) for i in IDS) for lang in LANGS}
for key in ('25_mlp_out_damage','25_mlp_out_matched_minus_shuffled'):
    summary['examples'][key] = sorted([{'source_id':i,'en':source[i,'en'][key],'zh':source[i,'zh'][key],'contrast':source[i,'en'][key]-source[i,'zh'][key]} for i in IDS], key=lambda x:x['contrast'])[:6]
summary['strict_opposite_source_count']=sum(source[i,'en']['25_mlp_out_damage']<0<source[i,'zh']['25_mlp_out_damage'] for i in IDS)
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+chr(10))
print('source count',len(IDS),'strict opposite',summary['strict_opposite_source_count'])
for key in ('25_mlp_out_damage','25_mlp_out_rescue','25_mlp_out_shuffled','25_mlp_out_matched_minus_shuffled','24_mlp_out_damage','25_attn_out_damage'):
    print(key,'EN',summary['per_language']['en'][key],'ZH',summary['per_language']['zh'][key],'EN-ZH',summary['paired_contrast_en_minus_zh'][key])
print('examples',summary['examples']['25_mlp_out_damage'])
