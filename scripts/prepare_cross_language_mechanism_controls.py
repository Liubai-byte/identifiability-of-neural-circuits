import hashlib
import json
from glob import glob
from pathlib import Path

import torch
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis' / 'cross_language_mechanism_confirm'
SCREEN = json.loads((OUT / 'screen_summary.json').read_text())
IDS = SCREEN['selected_ids']
MODEL = glob('/ai/B/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/*')[0]
PREFIX = {'en': 'In this story, ', 'zh': '在这个故事里， '}

model = ActivationPatching(model_path=MODEL, device='cuda:0', dtype='bfloat16', position_alignment='answer_relative')._load_model(TaskSpec.from_json(OUT / 'task_en_test.json'))
model.eval()
manifest = {'selected_ids': IDS, 'template': 'framed', 'matching': 'equal clean/corrupted length; disjoint candidate answer pair; nearest absolute clean/corrupted margin differences; ID tie-break', 'donors': {}, 'baselines': {}, 'task_sha256': {}}
for lang in ('en', 'zh'):
    original = json.loads((OUT / f'task_{lang}_test.json').read_text())
    task = dict(original)
    rows = []
    for old in original['prompts']:
        p = dict(old)
        p['clean'] = PREFIX[lang] + p['clean']
        p['corrupted'] = PREFIX[lang] + p['corrupted']
        c = model.to_tokens(p['clean'])
        r = model.to_tokens(p['corrupted'])
        assert c.shape == r.shape, p['id']
        p['answer_position'] = int(c.shape[1] - 1)
        rows.append(p)
    task['prompts'] = rows
    task['component_scope'] = dict(task['component_scope'])
    task['component_scope']['token_positions'] = sorted({p['answer_position'] for p in rows})
    path = OUT / f'task_{lang}_framed.json'
    path.write_text(json.dumps(task, ensure_ascii=False, indent=2) + chr(10))
    manifest['task_sha256'][lang] = hashlib.sha256(path.read_bytes()).hexdigest()
    baseline = {}
    with torch.inference_mode():
        for p in rows:
            aid = model.to_single_token(p['answer_token'])
            wid = model.to_single_token(p['incorrect_answer_token'])
            c = model.to_tokens(p['clean'])
            r = model.to_tokens(p['corrupted'])
            vc = model(c, return_type='logits')[0, -1].float()
            vr = model(r, return_type='logits')[0, -1].float()
            baseline[p['id']] = {'token_length': int(c.shape[1]), 'clean_margin': float((vc[aid] - vc[wid]).item()), 'corrupted_margin': float((vr[aid] - vr[wid]).item())}
    manifest['baselines'][lang] = baseline
    by_id = {p['id']: p for p in rows}
    matched = {}
    for sid in IDS:
        a = baseline[sid]
        names = {by_id[sid]['answer_token'], by_id[sid]['incorrect_answer_token']}
        candidates = []
        for oid, b in baseline.items():
            if oid == sid or b['token_length'] != a['token_length']:
                continue
            if names & {by_id[oid]['answer_token'], by_id[oid]['incorrect_answer_token']}:
                continue
            distance = abs(a['clean_margin'] - b['clean_margin']) + abs(a['corrupted_margin'] - b['corrupted_margin'])
            candidates.append((distance, oid))
        candidates.sort()
        assert len(candidates) >= 3, (lang, sid, len(candidates))
        matched[sid] = [oid for _, oid in candidates[:3]]
    manifest['donors'][lang] = matched
    print(lang, 'candidate', len(rows), 'selected', len(matched), 'framed flip', sum(baseline[i]['clean_margin'] > 0 > baseline[i]['corrupted_margin'] for i in IDS), flush=True)
(OUT / 'framed_control_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + chr(10))
print('FRAMED CONTROLS FROZEN', flush=True)
