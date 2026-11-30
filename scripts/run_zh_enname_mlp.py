"""Method B matched ZH-EN-name MLP test on the frozen 79 source IDs."""
import argparse
import json
from copy import deepcopy
from glob import glob
from pathlib import Path

import torch
from transformers import AutoTokenizer
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis' / 'cross_language_mechanism_confirm'
MANIFEST = json.loads((OUT / 'content_language_manifest.json').read_text())
IDS = MANIFEST['selected_ids']
HOOKS = {f'mlp{layer}': f'blocks.{layer}.hook_mlp_out' for layer in (23, 24, 25)}
MODEL = '/ai/B/project/1903_project/models/gemma-2-2b'
TASK_PATH = OUT / 'task_zh_enname_test.json'


def prepare():
    zh = json.loads((OUT / 'task_zh_test.json').read_text())
    en = json.loads((OUT / 'task_en_test.json').read_text())
    mapping = json.loads((OUT / 'sample_audit.json').read_text())['name_map']
    inverse = {v: k for k, v in mapping.items()}
    assert len(inverse) == len(mapping)
    en_by_id = {p['id']: p for p in en['prompts']}
    assert {p['id'] for p in zh['prompts']} == set(en_by_id)
    assert set(IDS) <= set(en_by_id) and len(IDS) == 79
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    mixed = deepcopy(zh)
    issues = []
    records = []
    positions = set()
    for p in mixed['prompts']:
        sid = p['id']
        original = next(q for q in zh['prompts'] if q['id'] == sid)
        en_p = en_by_id[sid]
        cn_answer = p['answer_token']
        cn_wrong = p['incorrect_answer_token']
        assert cn_answer in inverse and cn_wrong in inverse and cn_answer != cn_wrong
        answer_name = inverse[cn_answer]
        wrong_name = inverse[cn_wrong]
        assert en_p['answer_token'].strip() == answer_name
        assert en_p['incorrect_answer_token'].strip() == wrong_name
        for condition in ('clean', 'corrupted'):
            text = p[condition]
            if condition == 'clean':
                assert text.count(cn_answer) == 1 and text.count(cn_wrong) == 2, sid
            else:
                assert text.count(cn_answer) == 2 and text.count(cn_wrong) == 1, sid
            p[condition] = text.replace(cn_answer, answer_name).replace(cn_wrong, wrong_name)
        p['answer_token'] = ' ' + answer_name
        p['incorrect_answer_token'] = ' ' + wrong_name
        clean_ids = tokenizer.encode(p['clean'], add_special_tokens=True)
        corrupted_ids = tokenizer.encode(p['corrupted'], add_special_tokens=True)
        answer_ids = tokenizer.encode(p['answer_token'], add_special_tokens=False)
        wrong_ids = tokenizer.encode(p['incorrect_answer_token'], add_special_tokens=False)
        p['answer_position'] = len(clean_ids) - 1
        positions.add(p['answer_position'])
        record = {'source_id': sid, 'selected79': sid in IDS, 'answer': answer_name,
                  'wrong': wrong_name, 'clean_length': len(clean_ids),
                  'corrupted_length': len(corrupted_ids),
                  'answer_token_ids': answer_ids, 'wrong_token_ids': wrong_ids,
                  'clean': p['clean'], 'corrupted': p['corrupted']}
        records.append(record)
        if len(clean_ids) != len(corrupted_ids) or len(answer_ids) != 1 or len(wrong_ids) != 1:
            issues.append(record)
    mixed['component_scope']['token_positions'] = sorted(positions)
    audit = {'source': 'Method B task_zh_test.json + task_en_test.json + sample_audit.json',
             'selected_ids': IDS, 'total_prompts': len(mixed['prompts']),
             'selected_count': sum(r['selected79'] for r in records),
             'issues': issues, 'records': records}
    (OUT / 'zh_enname_preflight.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n')
    if issues:
        raise RuntimeError(f'{len(issues)} tokenization/length issues; see zh_enname_preflight.json')
    TASK_PATH.write_text(json.dumps(mixed, ensure_ascii=False, indent=2) + '\n')
    TaskSpec.from_json(TASK_PATH)
    print('PREPARED', len(mixed['prompts']), 'prompts;', len(IDS), 'selected IDs; no tokenization issues', flush=True)


def classify(text, answer, wrong):
    text = text.lstrip()
    if text.startswith(answer.strip()):
        return 'answer'
    if text.startswith(wrong.strip()):
        return 'alternative'
    return 'ambiguous'


def run(phase, limit, exact_frame_only):
    assert TASK_PATH.exists(), 'Run --phase prepare first'
    task = TaskSpec.from_json(TASK_PATH)
    prompts = {p.id: p for p in task.prompts}
    ids = [sid for sid in IDS if MANIFEST['donors'][sid]['lexical_matches'] == 4] if exact_frame_only else IDS
    ids = ids[:limit or None]
    assert ids and all(sid in prompts for sid in ids)
    model = ActivationPatching(model_path=MODEL, device='cuda:0', dtype='bfloat16',
                               position_alignment='answer_relative')._load_model(task)
    model.eval()
    assert set(HOOKS.values()) <= set(model.hook_dict)
    suffix = f'_exactframe{len(ids)}' if exact_frame_only else (f'_smoke{limit}' if limit else '')
    path = OUT / f'component_{phase}_zh_enname{suffix}.jsonl'
    with torch.inference_mode(), path.open('w') as output:
        for j, sid in enumerate(ids, 1):
            p = prompts[sid]
            toks = {c: model.to_tokens(getattr(p, c)) for c in ('clean', 'corrupted')}
            assert toks['clean'].shape == toks['corrupted'].shape, sid
            cached = {}
            baseline = {}
            for c in ('clean', 'corrupted'):
                logits, cache = model.run_with_cache(toks[c], names_filter=lambda n: n in HOOKS.values(), return_type='logits')
                cached[c] = {n: cache[n][0, -1].detach().clone() for n in HOOKS.values()}
                baseline[c] = logits[0, -1].float()
                del cache
            answer = model.to_single_token(p.answer_token)
            wrong = model.to_single_token(p.incorrect_answer_token)
            margins = {c: float(baseline[c][answer] - baseline[c][wrong]) for c in baseline}
            if phase == 'generation':
                for c in ('clean', 'corrupted'):
                    generated = model.generate(toks[c], max_new_tokens=12, stop_at_eos=True,
                                               do_sample=False, verbose=False)
                    new_ids = generated[0, toks[c].shape[1]:].detach().cpu().tolist()
                    assert new_ids and new_ids[0] == int(baseline[c].argmax())
                    decoded = model.tokenizer.decode(new_ids, skip_special_tokens=True)
                    row = {'source_id': sid, 'language': 'zh_enname', 'component': 'baseline',
                           'hook': None, 'intervention': 'baseline', 'recipient': c,
                           'clean_margin': margins['clean'], 'corrupted_margin': margins['corrupted'],
                           'generated_token_ids': new_ids, 'generated_text': decoded,
                           'classification': classify(decoded, p.answer_token, p.incorrect_answer_token)}
                    output.write(json.dumps(row, ensure_ascii=False) + '\n')
            for label, hook in HOOKS.items():
                for intervention in ('zero_on_clean', 'corrupted_on_clean', 'clean_on_corrupted'):
                    recipient = 'corrupted' if intervention == 'clean_on_corrupted' else 'clean'
                    source = 'clean' if intervention == 'clean_on_corrupted' else 'corrupted'
                    vector = None if intervention == 'zero_on_clean' else cached[source][hook]
                    initial_length = toks[recipient].shape[1]
                    def patch(act, hook, vec=vector, n=initial_length):
                        if act.shape[1] != n:
                            return act
                        out = act.clone()
                        out[:, -1, :] = 0 if vec is None else vec
                        return out
                    with model.hooks(fwd_hooks=[(hook, patch)]):
                        if phase == 'score':
                            patched = model(toks[recipient], return_type='logits')[0, -1].float()
                            result = {'patched_margin': float(patched[answer] - patched[wrong]),
                                      'argmax_token_id': int(patched.argmax())}
                        else:
                            generated = model.generate(toks[recipient], max_new_tokens=12, stop_at_eos=True,
                                                       do_sample=False, verbose=False)
                            new_ids = generated[0, initial_length:].detach().cpu().tolist()
                            decoded = model.tokenizer.decode(new_ids, skip_special_tokens=True)
                            result = {'generated_token_ids': new_ids, 'generated_text': decoded,
                                      'classification': classify(decoded, p.answer_token, p.incorrect_answer_token)}
                    row = {'source_id': sid, 'language': 'zh_enname', 'component': label, 'hook': hook,
                           'intervention': intervention, 'recipient': recipient,
                           'clean_margin': margins['clean'], 'corrupted_margin': margins['corrupted'], **result}
                    output.write(json.dumps(row, ensure_ascii=False) + '\n')
                output.flush()
            if j % 10 == 0 or j == len(ids):
                print('done', phase, j, '/', len(ids), flush=True)
    print('saved', path, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['prepare', 'score', 'generation'], required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--exact-frame-only', action='store_true')
    args = ap.parse_args()
    prepare() if args.phase == 'prepare' else run(args.phase, args.limit, args.exact_frame_only)
