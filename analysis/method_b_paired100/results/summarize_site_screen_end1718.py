import json, math, random, statistics
from collections import defaultdict
from pathlib import Path
p=Path('analysis/method_b_paired100/results/site_screen_end1718_100.jsonl')
rows=[json.loads(x) for x in p.open()]
assert len(rows)==600
G=defaultdict(list)
for r in rows:
    assert all(math.isfinite(z) for v in r['logits'] for z in v)
    assert len(r['logits'])==5 and len(r['logits'][0])==2
    v=r['logits']; margin=lambda q:q[0]-q[1]
    target=margin(v[1])-margin(v[0])
    control=statistics.mean(margin(x)-margin(v[0]) for x in v[2:])
    G[(r['condition'],r['site'])].append((target,control,target-control,r['paired_minus_controls_correct'],r['paired_minus_controls_other']))
rng=random.Random(1903)
for (condition,site),v in sorted(G.items()):
    assert len(v)==100
    means=[statistics.mean(x[k] for x in v) for k in range(5)]
    boot=sorted(statistics.mean(v[rng.randrange(100)][2] for _ in range(100)) for _ in range(5000))
    print(condition,site,'target',round(means[0],4),'control',round(means[1],4),'extra',round(means[2],4),'CI',tuple(round(boot[k],4) for k in (124,4874)),'correct',round(means[3],4),'other',round(means[4],4))
