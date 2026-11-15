"""Test necessity and recovery for MLP/attention outputs at layers 23-25."""
import argparse
import json
from glob import glob
from pathlib import Path

import torch
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis' / 'cross_language_mechanism_confirm'
MANIFEST = json.loads((OUT / 'content_language_manifest.json').read_text())
IDS = MANIFEST['selected_ids']
HOOKS = {f'{kind}{layer}': f'blocks.{layer}.hook_{kind}_out'
         for kind in ('mlp', 'attn') for layer in (23, 24, 25)}
MODEL = glob('/ai/B/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/*')[0]

def classify(text, answer, wrong):
    text = text.lstrip()
    if text.startswith(answer.strip()):
        return 'answer'
    if text.startswith(wrong.strip()):
        return 'alternative'
    return 'ambiguous'

def run(phase, limit, exact_frame_only):
    tasks = {lang: TaskSpec.from_json(OUT / f'task_{lang}_test.json') for lang in ('en', 'zh')}
    prompts = {lang: {p.id: p for p in tasks[lang].prompts} for lang in tasks}
    ids = [sid for sid in IDS if MANIFEST['donors'][sid]['lexical_matches'] == 4] if exact_frame_only else IDS
    ids = ids[:limit or None]
    model = ActivationPatching(model_path=MODEL, device='cuda:0', dtype='bfloat16', position_alignment='answer_relative')._load_model(tasks['en'])
    model.eval()
    assert set(HOOKS.values()) <= set(model.hook_dict)
    with torch.inference_mode():
        for lang in ('en', 'zh'):
            suffix = f'_exactframe{len(ids)}' if exact_frame_only else (f'_smoke{limit}' if limit else '')
            path = OUT / f'component_{phase}_{lang}{suffix}.jsonl'
            with path.open('w') as output:
                for j, sid in enumerate(ids, 1):
                    p = prompts[lang][sid]
                    toks = {condition: model.to_tokens(getattr(p, condition)) for condition in ('clean', 'corrupted')}
                    assert toks['clean'].shape == toks['corrupted'].shape
                    cached = {}
                    baseline = {}
                    for condition in ('clean', 'corrupted'):
                        logits, cache = model.run_with_cache(toks[condition], names_filter=lambda name: name in HOOKS.values(), return_type='logits')
                        cached[condition] = {name: cache[name][0, -1].detach().clone() for name in HOOKS.values()}
                        baseline[condition] = logits[0, -1].float()
                        del cache
                    answer = model.to_single_token(p.answer_token)
                    wrong = model.to_single_token(p.incorrect_answer_token)
                    base_margin = {condition: float(logits[answer] - logits[wrong]) for condition, logits in baseline.items()}
                    if phase == 'generation':
                        for condition in ('clean', 'corrupted'):
                            generated = model.generate(toks[condition], max_new_tokens=12, stop_at_eos=True,
                                                       do_sample=False, verbose=False)
                            new_ids = generated[0, toks[condition].shape[1]:].detach().cpu().tolist()
                            assert new_ids and new_ids[0] == int(baseline[condition].argmax())
                            text = model.tokenizer.decode(new_ids, skip_special_tokens=True)
                            row = {'source_id': sid, 'language': lang, 'component': 'baseline',
                                   'hook': None, 'intervention': 'baseline', 'recipient': condition,
                                   'clean_margin': base_margin['clean'], 'corrupted_margin': base_margin['corrupted'],
                                   'generated_token_ids': new_ids, 'generated_text': text,
                                   'classification': classify(text, p.answer_token, p.incorrect_answer_token)}
                            output.write(json.dumps(row, ensure_ascii=False) + chr(10))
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
                                    text = model.tokenizer.decode(new_ids, skip_special_tokens=True)
                                    result = {'generated_token_ids': new_ids, 'generated_text': text,
                                              'classification': classify(text, p.answer_token, p.incorrect_answer_token)}
                            row = {'source_id': sid, 'language': lang, 'component': label, 'hook': hook,
                                   'intervention': intervention, 'recipient': recipient,
                                   'clean_margin': base_margin['clean'], 'corrupted_margin': base_margin['corrupted'],
                                   **result}
                            output.write(json.dumps(row, ensure_ascii=False) + chr(10))
                        output.flush()
                    if j % 10 == 0 or j == len(ids):
                        print('done', phase, lang, j, '/', len(ids), flush=True)
            print('saved', path, flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['score', 'generation'], required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--exact-frame-only', action='store_true')
    args = ap.parse_args()
    run(args.phase, args.limit, args.exact_frame_only)
