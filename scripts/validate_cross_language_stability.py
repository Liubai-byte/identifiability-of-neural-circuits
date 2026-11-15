"""Validate frozen task hashes and complete per-sample patch output."""
import hashlib
import json
import math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'analysis'/'cross_language_stability'
manifest=json.loads((OUT/'manifest.json').read_text())
for filename, expected in manifest['sha256'].items():
    actual=hashlib.sha256((OUT/filename).read_bytes()).hexdigest()
    assert actual==expected,(filename,'hash mismatch')
total=0
for seed in (11,29):
    for template in ('original','framed'):
        data={lang:json.loads((OUT/f'patch_s{seed}_{template}_{lang}.json').read_text()) for lang in ('en','zh')}
        ids={lang:[r['id'] for r in data[lang]['rows']] for lang in ('en','zh')}
        expected=[f'{i}__s{seed}__{template}' for i in manifest['cohorts'][str(seed)]]
        assert ids['en']==ids['zh']==expected,(seed,template,'IDs')
        for lang in ('en','zh'):
            for r in data[lang]['rows']:
                assert [x['layer'] for x in r['layers']]==list(range(26))
                assert r['answer_id']!=r['wrong_id']
                assert all(math.isfinite(r[k]) for k in ('clean_margin','corrupted_margin'))
                for x in r['layers']:
                    assert all(math.isfinite(x[k]) for k in ('patched_margin','control_margin','signed_effect','signed_displacement','control_signed_effect'))
                    assert abs(x['signed_effect']-(r['clean_margin']-x['patched_margin']))<1e-5
                    assert abs(x['control_signed_effect']-(r['clean_margin']-x['control_margin']))<1e-5
                total+=1
print('VALIDATED',total,'language-specific samples;',total*26,'layer records')
