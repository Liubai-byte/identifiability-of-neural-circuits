"""Exploratory cross-language head transfer with matched and shuffled donors."""
from __future__ import annotations

import argparse
import json
from glob import glob
from pathlib import Path

import torch

from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'analysis' / 'cross_language_mechanism_confirm'


def run(args: argparse.Namespace) -> None:
    ids = json.loads((DATA / 'content_language_manifest.json').read_text())['selected_ids'][:args.limit or None]
    tasks = {lang: TaskSpec.from_json(DATA / f'task_{lang}_test.json') for lang in ('en', 'zh')}
    prompts = {lang: {p.id: p for p in tasks[lang].prompts} for lang in tasks}
    heads = [tuple(map(int, item.split(':'))) for item in args.heads.split(',')]
    if not heads or len(set(heads)) != len(heads):
        raise ValueError('Heads must be unique layer:head items')
    paths = glob('/ai/B/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/*')
    if len(paths) != 1:
        raise RuntimeError(f'Expected one model snapshot, found {len(paths)}')
    model = ActivationPatching(model_path=paths[0], device='cuda:0', dtype='bfloat16',
                               position_alignment='answer_relative')._load_model(tasks['en'])
    model.eval()
    if any(l < 0 or l >= model.cfg.n_layers or h < 0 or h >= model.cfg.n_heads for l, h in heads):
        raise ValueError('Head outside model range')
    hook_names = {l: f'blocks.{l}.attn.hook_z' for l, _ in heads}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not args.overwrite:
        raise FileExistsError(output)
    output.with_suffix('.meta.json').write_text(json.dumps({
        'source_commit': '1de1921', 'ids': ids, 'heads': heads,
        'hook': 'attn.hook_z', 'position': 'last_prompt_token',
        'conditions': ['cross_matched', 'cross_shuffled', 'cross_same_state', 'identity'],
        'shuffled': 'next selected ID, cyclic',
        'note': 'Names differ between EN and ZH; exploratory, not a semantic transfer proof.'
    }, ensure_ascii=False, indent=2))
    cache = {}
    baseline = {}
    with torch.inference_mode():
        for lang in ('en', 'zh'):
            for i, sid in enumerate(ids, 1):
                p = prompts[lang][sid]
                answer = model.to_single_token(p.answer_token)
                wrong = model.to_single_token(p.incorrect_answer_token)
                for kind in ('clean', 'corrupted'):
                    tokens = model.to_tokens(getattr(p, kind))
                    logits, activations = model.run_with_cache(
                        tokens, names_filter=lambda name: name in hook_names.values(),
                        return_type='logits')
                    last = logits[0, -1]
                    cache[(sid, lang, kind)] = {
                        'tokens': tokens,
                        'z': {l: activations[name][0, -1].detach().clone() for l, name in hook_names.items()},
                    }
                    baseline[(sid, lang, kind)] = {
                        'margin': float(last[answer].float() - last[wrong].float()),
                        'argmax': int(last.argmax()), 'answer': answer, 'wrong': wrong,
                    }
                    del logits, activations
                if i % 20 == 0 or i == len(ids):
                    print(f'cached {lang} {i}/{len(ids)}', flush=True)
        with output.open('w') as fout:
            for target_lang in ('en', 'zh'):
                source_lang = 'zh' if target_lang == 'en' else 'en'
                for i, sid in enumerate(ids):
                    shuffled = ids[(i + 1) % len(ids)]
                    for direction, recipient_kind, donor_kind in (
                        ('damage', 'clean', 'corrupted'),
                        ('recovery', 'corrupted', 'clean'),
                    ):
                        recipient = cache[(sid, target_lang, recipient_kind)]
                        base = baseline[(sid, target_lang, recipient_kind)]
                        donors = [
                            ('cross_matched', sid, source_lang, donor_kind),
                            ('cross_shuffled', shuffled, source_lang, donor_kind),
                            ('cross_same_state', sid, source_lang, recipient_kind),
                            ('identity', sid, target_lang, recipient_kind),
                        ]
                        for layer, head in heads:
                            batch = recipient['tokens'].expand(len(donors), -1).contiguous()
                            donor_z = [cache[(did, dlang, dkind)]['z'][layer][head]
                                       for _, did, dlang, dkind in donors]

                            def patch(act, hook, values=donor_z, target_head=head):
                                out = act.clone()
                                out[:, -1, target_head, :] = torch.stack(values)
                                return out

                            patched = model.run_with_hooks(
                                batch, fwd_hooks=[(hook_names[layer], patch)],
                                return_type='logits')[:, -1]
                            for row, (condition, did, dlang, dkind) in enumerate(donors):
                                value = float(patched[row, base['answer']].float() -
                                              patched[row, base['wrong']].float())
                                effect = base['margin'] - value if direction == 'damage' else value - base['margin']
                                fout.write(json.dumps({
                                    'source_id': sid, 'target_language': target_lang,
                                    'direction': direction, 'recipient': recipient_kind,
                                    'condition': condition, 'donor_id': did,
                                    'donor_language': dlang, 'donor_state': dkind,
                                    'layer': layer, 'head': head,
                                    'baseline_margin': base['margin'], 'patched_margin': value,
                                    'effect': effect, 'baseline_argmax_id': base['argmax'],
                                    'patched_argmax_id': int(patched[row].argmax()),
                                    'answer_token_id': base['answer'], 'wrong_token_id': base['wrong'],
                                }, ensure_ascii=False) + '\n')
                    fout.flush()
                    if (i + 1) % 10 == 0 or i + 1 == len(ids):
                        print(f'transferred to {target_lang} {i+1}/{len(ids)}', flush=True)
    print(f'saved {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--heads', default='22:4,16:2,25:4')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--output', default=str(DATA / 'per_head_transfer.jsonl'))
    parser.add_argument('--overwrite', action='store_true')
    run(parser.parse_args())
