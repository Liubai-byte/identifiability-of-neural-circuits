"""Reverse L25 MLP patch for the same 79 Chinese and mixed-name IOI pairs."""
import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from run_candidate_logit_split import DATA, HOOK, inputs
from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=DATA / 'candidate_logits_reverse_79.jsonl')
    args = parser.parse_args()
    ids, tasks, controls = inputs()
    model = ActivationPatching(model_path=args.model_path, device='cuda:0', dtype='bfloat16', position_alignment='answer_relative')._load_model(TaskSpec.from_json(DATA / 'task_en_test.json'))
    with args.output.open('x') as file, torch.inference_mode():
        for language in ('zh', 'zh_enname'):
            prompts = tasks[language]
            donors_by_id = {sid: [sid, *controls[sid]['zh']] for sid in ids}
            cache = {}
            for donor in sorted({d for donor_ids in donors_by_id.values() for d in donor_ids}):
                _, acts = model.run_with_cache(model.to_tokens(prompts[donor]['clean']), names_filter=[HOOK], return_type=None)
                cache[donor] = acts[HOOK][0, -1].clone()
            for sid in ids:
                prompt = prompts[sid]
                names = [prompt['answer_token'], prompt['incorrect_answer_token']]
                candidate_ids = [model.to_single_token(name) for name in names]
                donor_ids = donors_by_id[sid]
                vectors = torch.stack([cache[donor] for donor in donor_ids])
                tokens = model.to_tokens(prompt['corrupted'])

                def patch(activation, hook):
                    result = activation.clone()
                    result[:, -1] = vectors
                    return result

                baseline = model(tokens)[0, -1].float()
                patched = model.run_with_hooks(tokens.repeat(4, 1), fwd_hooks=[(HOOK, patch)])[:, -1].float()
                logits = torch.cat([baseline[None], patched])
                raw = logits[:, candidate_ids].tolist()
                log_probabilities = logits.log_softmax(dim=-1)[:, candidate_ids].tolist()
                extra = [raw[1][i] - mean(row[i] for row in raw[2:]) for i in range(2)]
                row = dict(language=language, source_id=sid, recipient='corrupted', donor_state='clean', names=names, token_ids=candidate_ids, correct_name_index=1, states=['baseline', 'target', 'control1', 'control2', 'control3'], donor_ids=[None, *donor_ids], logits=raw, log_probabilities=log_probabilities, target_minus_control_name0=extra[0], target_minus_control_name1=extra[1])
                file.write(json.dumps(row, ensure_ascii=False) + '\n')
                file.flush()
            print(language, 'done', flush=True)


if __name__ == '__main__':
    main()
