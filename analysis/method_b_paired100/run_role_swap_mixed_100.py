"""Role-swap patching at L25 MLP (last prompt token) on mixed-script names.

Same design as run_role_swap_100.py (primary phase), restricted to the Chinese
sentence frame of the shared 100-pair set, with four name conditions run in ONE
pass so they can be compared without cross-run bf16/batch noise:

  zh         correct name Chinese, wrong (repeated) name Chinese   (rerun)
  zh_enname  correct name English, wrong name English              (rerun)
  zh_io_en   correct name English, wrong name Chinese              (new)
  zh_s_en    correct name Chinese, wrong name English              (new)

The mixed prompts are built from task_zh_paired.json by swapping in the names of
the same pair from task_zh_enname_paired.json (the two files differ only in the
names, checked below for all 100 pairs). Donors and the 3 unrelated control
donors follow run_role_swap_100.py exactly (role_swap_controls_100.json).

Run from the repo root (/ai/B/project/1903_project_paired100):
  python analysis/method_b_paired100/run_role_swap_mixed_100.py
Writes only new files; refuses to overwrite existing results.
"""
import hashlib
import json
import random
import sys
from pathlib import Path
from statistics import mean

import torch
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching

B = Path('analysis/method_b_paired100')
IN = B / 'input'
OUT = B / 'results'
OUT_ROWS = OUT / 'role_swap_mixed_100.jsonl'
OUT_SUMMARY = OUT / 'role_swap_mixed_100_summary.json'
OUT_EXCLUDED = OUT / 'role_swap_mixed_100_excluded.json'
for p in (OUT_ROWS, OUT_SUMMARY, OUT_EXCLUDED):
    assert not p.exists(), f'refusing to overwrite {p}'

# ── frozen inputs: verify hashes exactly as the original script does ──
manifest = json.loads((B / 'input_manifest.json').read_text())
for c in ('zh', 'zh_enname'):
    p = IN / f'task_{c}_paired.json'
    assert hashlib.sha256(p.read_bytes()).hexdigest() == manifest['files'][f'input/{p.name}'], p
zh = json.loads((IN / 'task_zh_paired.json').read_text())
ze = json.loads((IN / 'task_zh_enname_paired.json').read_text())
controls = json.loads((B / 'role_swap_controls_100.json').read_text())
assert len(zh['prompts']) == len(ze['prompts']) == 100


def replace_names(text, mapping):
    """Replace whole name strings simultaneously (no chained replacements)."""
    out, i = [], 0
    keys = sorted(mapping, key=len, reverse=True)
    while i < len(text):
        for k in keys:
            if text.startswith(k, i):
                out.append(mapping[k])
                i += len(k)
                break
        else:
            out.append(text[i])
            i += 1
    return ''.join(out)


def role_swap(clean, right, wrong):
    """Same construction as run_role_swap_100.py: last 'wrong' -> 'right'."""
    assert clean.count(right) == 1 and clean.count(wrong) == 2, clean
    a, sep, b = clean.rpartition(wrong)
    assert sep == wrong
    swap = a + right + b
    assert swap != clean and swap.count(right) == 2 and swap.count(wrong) == 1
    return swap


conds = {c: [] for c in ('zh', 'zh_enname', 'zh_io_en', 'zh_s_en')}
for i, (a, b) in enumerate(zip(zh['prompts'], ze['prompts'])):
    Rz, Wz = a['answer_token'].strip(), a['incorrect_answer_token'].strip()
    Re, We = b['answer_token'].strip(), b['incorrect_answer_token'].strip()
    # the two frozen files must differ only in the names
    assert replace_names(a['clean'], {Rz: Re, Wz: We}) == b['clean'], (i, a['clean'], b['clean'])
    variants = {
        'zh': (a['clean'], Rz, Wz, a['answer_token'], a['incorrect_answer_token']),
        'zh_enname': (b['clean'], Re, We, b['answer_token'], b['incorrect_answer_token']),
        'zh_io_en': (replace_names(a['clean'], {Rz: Re}), Re, Wz, b['answer_token'], a['incorrect_answer_token']),
        'zh_s_en': (replace_names(a['clean'], {Wz: We}), Rz, We, a['answer_token'], b['incorrect_answer_token']),
    }
    for c, (clean, right, wrong, ans_tok, inc_tok) in variants.items():
        conds[c].append({'id': f'{c}_{i:04d}', 'clean': clean, 'corrupted': role_swap(clean, right, wrong),
                         'answer_token': ans_tok, 'incorrect_answer_token': inc_tok})

model = ActivationPatching(model_path='/ai/B/project/1903_project/models/gemma-2-2b', device='cuda:0',
                           dtype='bfloat16', position_alignment='answer_relative'
                           )._load_model(TaskSpec.from_json(B / 'role_swap_task_en_100.json'))
model.eval()

# ── tokenization checks; a pair that fails any check is excluded in ALL conditions ──
excluded = {}
for c, ps in conds.items():
    for i, p in enumerate(ps):
        tc, tr = model.to_tokens(p['clean']), model.to_tokens(p['corrupted'])
        why = None
        if tc.shape != tr.shape:
            why = f'length clean {tc.shape[1]} vs donor {tr.shape[1]}'
        else:
            try:
                ids = (model.to_single_token(p['answer_token']), model.to_single_token(p['incorrect_answer_token']))
                if ids[0] == ids[1]:
                    why = 'candidates map to the same token'
            except Exception as e:  # not a single token
                why = f'candidate not single-token: {e}'
        p['answer_position'] = tc.shape[1] - 1
        if why:
            excluded.setdefault(f'pair_{i:04d}', []).append(f'{c}: {why}')
keep = [i for i in range(100) if f'pair_{i:04d}' not in excluded]
OUT_EXCLUDED.write_text(json.dumps(excluded, ensure_ascii=False, indent=2) + '\n')
print(f'kept {len(keep)}/100 pairs; excluded {sorted(excluded)}', flush=True)

for c, ps in conds.items():
    task = {**zh, 'prompts': ps}
    path = B / f'role_swap_task_{c}_mixed_100.json'
    assert not path.exists(), f'refusing to overwrite {path}'
    path.write_text(json.dumps(task, ensure_ascii=False, indent=2) + '\n')

# ── patching: identical to run_role_swap_100.py, primary site only ──
hook, pos = 'blocks.25.hook_mlp_out', -1
with OUT_ROWS.open('w') as f, torch.inference_mode():
    for c, ps in conds.items():
        cached = {}
        for i, p in enumerate(ps):
            _, ac = model.run_with_cache(model.to_tokens(p['corrupted']), names_filter=lambda n: n == hook,
                                         return_type=None)
            cached[i] = ac[hook][0, pos].clone()
        for i in keep:
            p = ps[i]
            pi = f'pair_{i:04d}'
            ids = [i] + [int(x[-4:]) for x in controls[pi]]
            assert len(set(ids)) == 4
            tokens = model.to_tokens(p['clean'])
            ci = [model.to_single_token(p[k]) for k in ('answer_token', 'incorrect_answer_token')]
            base = model(tokens)[0, -1].float()
            v = torch.stack([cached[j] for j in ids])

            def patch(a, hook, v=v):
                x = a.clone()
                x[:, pos] = v
                return x

            logits = model.run_with_hooks(tokens.repeat(4, 1), fwd_hooks=[(hook, patch)])[:, -1].float()
            both = torch.cat([base[None], logits])
            raw = both[:, ci].tolist()
            logp = both.log_softmax(-1)[:, ci].tolist()
            margins = [r[0] - r[1] for r in raw]
            row = {'pair_id': pi, 'condition': c, 'site': 'l25_mlp_end', 'recipient_id': p['id'],
                   'clean': p['clean'], 'donor_pair_ids': [f'pair_{j:04d}' for j in ids],
                   'candidate_names': [p['answer_token'], p['incorrect_answer_token']],
                   'states': ['baseline', 'matched', 'control1', 'control2', 'control3'],
                   'logits': raw, 'log_probabilities': logp, 'margins': margins,
                   'matched_minus_controls_margin': margins[1] - mean(margins[2:]),
                   'correct_extra': raw[1][0] - mean(r[0] for r in raw[2:]),
                   'other_extra': raw[1][1] - mean(r[1] for r in raw[2:])}
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        f.flush()
        print('done', c, len(keep), flush=True)


# ── summary with pair-resampled 95% bootstrap CIs ──
def boot(xs, n=5000, seed=1903):
    rng = random.Random(seed)
    ms = sorted(mean(rng.choice(xs) for _ in xs) for _ in range(n))
    return [mean(xs), ms[int(0.025 * n)], ms[int(0.975 * n) - 1]]


rows = [json.loads(l) for l in OUT_ROWS.read_text().splitlines()]
by = {c: {r['pair_id']: r for r in rows if r['condition'] == c} for c in conds}
summary = {'n_pairs': len(keep), 'excluded': sorted(excluded), 'conditions': {}}
for c in conds:
    rs = [by[c][f'pair_{i:04d}'] for i in keep]
    summary['conditions'][c] = {k: boot([r[k] for r in rs]) for k in
                                ('matched_minus_controls_margin', 'correct_extra', 'other_extra')}
# paired contrasts on the same pairs
def diff(c1, c2, k='matched_minus_controls_margin'):
    return boot([by[c1][f'pair_{i:04d}'][k] - by[c2][f'pair_{i:04d}'][k] for i in keep])
summary['contrasts'] = {
    'zh_s_en - zh (English name in the WRONG role)': diff('zh_s_en', 'zh'),
    'zh_io_en - zh (English name in the CORRECT role)': diff('zh_io_en', 'zh'),
    'zh_enname - zh (both English)': diff('zh_enname', 'zh'),
    'zh_s_en - zh_io_en (wrong-role vs correct-role English)': diff('zh_s_en', 'zh_io_en'),
}
OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
print('saved', OUT_ROWS, OUT_SUMMARY, flush=True)
