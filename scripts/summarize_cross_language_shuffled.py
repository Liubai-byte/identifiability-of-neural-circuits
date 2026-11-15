"""Compare matched and unrelated-source final-position patches with paired CIs."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis'/'cross_language_stability'
items={}
for seed in (11,29):
    for template in ('original','framed'):
        for lang in ('en','zh'):
            p=OUT/f'shuffled_s{seed}_{template}_{lang}.json'
            d=json.loads(p.read_text())
            for r in d['rows']:
                sid=r['id'].split('__')[0]
                assert r['id']!=r['partner_id']
                items[(sid,template,lang)]={'matched':r['main_signed_effect'],
                                            'shuffled':r['shuffled_signed_effect'],
                                            'specific':r['main_signed_effect']-r['shuffled_signed_effect']}
source=defaultdict(list)
for sid,template,lang in items:
    if lang=='en':
        assert (sid,template,'zh') in items
        source[sid].append({lang:items[(sid,template,lang)] for lang in ('en','zh')})
assert len(source)==33 and all(len(v)==2 for v in source.values())
ids=sorted(source)
def calc(ids_draw):
    pairs=[p for sid in ids_draw for p in source[sid]]
    d={}
    for kind in ('matched','shuffled','specific'):
        for lang in ('en','zh'):
            d[f'{kind}_{lang}']=float(np.mean([p[lang][kind] for p in pairs]))
        d[f'{kind}_contrast']=d[f'{kind}_en']-d[f'{kind}_zh']
    return d
point=calc(ids)
rng=np.random.default_rng(20261115)
boot=[calc(rng.choice(ids,len(ids),replace=True)) for _ in range(2000)]
ci={k:[float(x) for x in np.percentile([b[k] for b in boot],[2.5,97.5])] for k in point}
out={'n_source_pairs':len(source),'n_template_pairs':sum(map(len,source.values())),
     'point':point,'ci95':ci,
     'direction_counts':{f'{kind}_{lang}':{
         'negative':sum(p[lang][kind]<-1e-6 for ps in source.values() for p in ps),
         'positive':sum(p[lang][kind]>1e-6 for ps in source.values() for p in ps)}
         for kind in ('matched','shuffled','specific') for lang in ('en','zh')}}
(OUT/'shuffled_summary.json').write_text(json.dumps(out,indent=2)+chr(10))
print(json.dumps(out,indent=2))
