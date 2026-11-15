"""Cluster bootstrap of bilingual layer ranking and signed patch effects."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis'/'cross_language_stability'
manifest=json.loads((OUT/'manifest.json').read_text())
records={}
for seed in (11,29):
    for template in ('original','framed'):
        pair={lang:json.loads((OUT/f'patch_s{seed}_{template}_{lang}.json').read_text())['rows'] for lang in ('en','zh')}
        assert [r['id'] for r in pair['en']]==[r['id'] for r in pair['zh']]
        assert len(pair['en'])==len(manifest['cohorts'][str(seed)])
        for en,zh in zip(pair['en'],pair['zh']):
            key=(en['id'].split('__s')[0],seed,template)
            records[key]={'en':en,'zh':zh}
assert len(records)==66

def calc(keys):
    bylang={lang:[records[k][lang] for k in keys] for lang in ('en','zh')}
    absmeans={lang:np.mean([[abs(x['signed_effect']) for x in r['layers']] for r in rows],axis=0) for lang,rows in bylang.items()}
    signedmeans={lang:np.mean([[x['signed_effect'] for x in r['layers']] for r in rows],axis=0) for lang,rows in bylang.items()}
    controlmeans={lang:np.mean([[x['control_signed_effect'] for x in r['layers']] for r in rows],axis=0) for lang,rows in bylang.items()}
    top={lang:sorted(range(26),key=lambda i:(-absmeans[lang][i],i))[:5] for lang in ('en','zh')}
    overlap=len(set(top['en'])&set(top['zh']))
    behavior={}
    for lang,rows in bylang.items():
        behavior[lang]={'pairwise_flip':float(np.mean([r['clean_margin']>0 and r['corrupted_margin']<0 for r in rows])),
                        'greedy_flip':float(np.mean([r['clean_greedy_id']==r['answer_id'] and r['corrupted_greedy_id']==r['wrong_id'] for r in rows]))}
    return {'spearman':float(spearmanr(absmeans['en'],absmeans['zh']).statistic),
            'top5':top,'top5_overlap':overlap,'top5_jaccard':overlap/(10-overlap),
            'mean_abs_effect':{k:v.tolist() for k,v in absmeans.items()},
            'mean_signed_effect':{k:v.tolist() for k,v in signedmeans.items()},
            'mean_control_signed_effect':{k:v.tolist() for k,v in controlmeans.items()},'behavior':behavior}

def interval(values):
    a=np.asarray(values,dtype=float)
    return [float(np.quantile(a,.025)),float(np.quantile(a,.975))]

specs={'pooled':(None,None),'original':(None,'original'),'framed':(None,'framed')}
for seed in (11,29):
    specs[f's{seed}']=(seed,None)
    for template in ('original','framed'):
        specs[f's{seed}_{template}']=(seed,template)
rng=np.random.default_rng(20261115)
summary={'bootstrap_replicates':2000,'bootstrap_seed':20261115,'ranking_metric':'mean absolute signed clean-minus-patched logit margin','groups':{}}
for name,(seed_filter,template_filter) in specs.items():
    keys=[k for k in records if (seed_filter is None or k[1]==seed_filter) and (template_filter is None or k[2]==template_filter)]
    source_ids=sorted({k[0] for k in keys})
    bysource={i:[k for k in keys if k[0]==i] for i in source_ids}
    point=calc(keys)
    draws=[]
    for _ in range(2000):
        sampled=rng.choice(source_ids,len(source_ids),replace=True)
        sampled_keys=[k for i in sampled for k in bysource[i]]
        draws.append(calc(sampled_keys))
    ci={'spearman':interval([d['spearman'] for d in draws]),
        'top5_overlap':interval([d['top5_overlap'] for d in draws]),
        'top5_jaccard':interval([d['top5_jaccard'] for d in draws]),
        'mean_signed_effect':{lang:[interval([d['mean_signed_effect'][lang][layer] for d in draws]) for layer in range(26)] for lang in ('en','zh')},
        'behavior':{lang:{metric:interval([d['behavior'][lang][metric] for d in draws]) for metric in ('pairwise_flip','greedy_flip')} for lang in ('en','zh')}}
    summary['groups'][name]={'n_source_pairs':len(source_ids),'n_template_pairs':len(keys),'point':point,'ci95':ci}
    print(name,len(source_ids),'rho',round(point['spearman'],3),'overlap',point['top5_overlap'],flush=True)
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+chr(10))
lines=['# Bilingual patching stability: exploratory results','',
       'Gemma 2 2B; 33 source pairs, two disjoint seed cohorts (16/17), two prompt templates. All frozen samples were retained after raw behavior checks. The two templates reuse the same source pairs; bootstrap resamples IDs as clusters. Ranking uses mean absolute clean-minus-patched effect; signed effects are reported separately. 95% percentile intervals use 2,000 paired ID draws.','',
       '| Group | Source pairs | EN/ZH Spearman [95% CI] | Top-5 overlap [95% CI] | EN greedy flip | ZH greedy flip |','|---|---:|---:|---:|---:|---:|']
for name,g in summary['groups'].items():
    p,c=g['point'],g['ci95']
    fmt=lambda x:f'{x:.2f}'
    lines.append(f'| {name} | {g["n_source_pairs"]} | {fmt(p["spearman"])} [{fmt(c["spearman"][0])}, {fmt(c["spearman"][1])}] | {p["top5_overlap"]} [{fmt(c["top5_overlap"][0])}, {fmt(c["top5_overlap"][1])}] | {fmt(p["behavior"]["en"]["greedy_flip"])} | {fmt(p["behavior"]["zh"]["greedy_flip"])} |')
lines+=['','## Signed effects at layer 25','',
        'Positive clean-minus-patched means the corrupted-source patch lowers the clean answer margin. This is damage to the clean run, not restoration.']
for name,g in summary['groups'].items():
    p,c=g['point'],g['ci95']
    lines.append(f'- {name}: EN {p["mean_signed_effect"]["en"][25]:.3f} [{c["mean_signed_effect"]["en"][25][0]:.3f}, {c["mean_signed_effect"]["en"][25][1]:.3f}], ZH {p["mean_signed_effect"]["zh"][25]:.3f} [{c["mean_signed_effect"]["zh"][25][0]:.3f}, {c["mean_signed_effect"]["zh"][25][1]:.3f}].')
lines+=['','Full per-layer signed and control effects and intervals are in summary.json. Source pair selection used one model and raw behavior, so results do not generalize to unselected prompts or other models. Thirty-three source pairs are too few for a strong cross-language mechanism claim.']
(OUT/'report.md').write_text(chr(10).join(lines)+chr(10))
# Paired directional contrast and explicit behavior rates for the pooled report.
pooled=summary['groups']['pooled']
all_ids=sorted({k[0] for k in records})
cluster={i:[k for k in records if k[0]==i] for i in all_ids}
contrast=[]
contrast_rng=np.random.default_rng(20261115)
for _ in range(2000):
    sampled=contrast_rng.choice(all_ids,len(all_ids),replace=True)
    d=calc([k for i in sampled for k in cluster[i]])
    contrast.append(d['mean_signed_effect']['en'][25]-d['mean_signed_effect']['zh'][25])
p=pooled['point']
p['signed_en_minus_zh_layer25']=p['mean_signed_effect']['en'][25]-p['mean_signed_effect']['zh'][25]
pooled['ci95']['signed_en_minus_zh_layer25']=interval(contrast)
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+chr(10))
report=(OUT/'report.md').read_text().replace('Full per-layer signed and control effects and intervals are in summary.json.',
    'Full per-layer signed effects and intervals, and control point estimates, are in summary.json.')
c=pooled['ci95']['signed_en_minus_zh_layer25']
extra=[f'Pooled layer-25 EN minus ZH signed effect: {p["signed_en_minus_zh_layer25"]:.3f} [{c[0]:.3f}, {c[1]:.3f}]. English and Chinese effects have opposite signs here, so rank similarity does not establish a shared directional mechanism.',
       f'Pooled Top-5 layers: EN {p["top5"]["en"]}; ZH {p["top5"]["zh"]}.',
       f'Pooled pairwise behavior flip rates: EN {p["behavior"]["en"]["pairwise_flip"]:.2f}; ZH {p["behavior"]["zh"]["pairwise_flip"]:.2f}.']
(OUT/'report.md').write_text(report+chr(10)+chr(10).join(extra)+chr(10))
