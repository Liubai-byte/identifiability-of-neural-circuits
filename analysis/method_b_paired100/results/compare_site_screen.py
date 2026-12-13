import json, random, statistics
from pathlib import Path
b=Path('analysis/method_b_paired100/results')
r=[json.loads(x) for n in ('site_screen_100.jsonl','site_screen_extra_100.jsonl') for x in (b/n).open()]
d={(x['condition'],x['site'],x['pair_id']):x['paired_minus_controls_margin'] for x in r}
rng=random.Random(1903)
for a,c in [(('zh_enname','l25_end'),('zh','l25_end')),(('zh_enname','l25_end'),('zh_enname','l24_end')),(('en','l25_end'),('zh','l25_end'))]:
 v=[d[(*a,f'pair_{i:04d}')]-d[(*c,f'pair_{i:04d}')] for i in range(100)]
 z=sorted(statistics.mean(v[rng.randrange(100)] for _ in range(100)) for _ in range(5000))
 print(a,'minus',c,round(statistics.mean(v),4),tuple(round(z[i],4) for i in (124,4874)))
