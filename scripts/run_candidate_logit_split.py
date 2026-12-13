"""Decompose Method B's original L25 contrast using the frozen cohort."""
import argparse
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "analysis/cross_language_mechanism_confirm"
HOOK = "blocks.25.hook_mlp_out"


def read(name):
    return json.loads((DATA / name).read_text())


def inputs():
    manifest = read("screen_summary.json")
    ids = manifest["selected_ids"]
    assert len(set(ids)) == len(ids) == 79
    tasks = {lang: {p["id"]: p for p in read(f"task_{lang}_test.json")["prompts"]}
             for lang in ("en", "zh")}
    mixed = {}
    for sid, zh in tasks["zh"].items():
        en = tasks["en"][sid]
        replacements = {zh[key]: en[key].strip() for key in ("answer_token", "incorrect_answer_token")}
        assert all(len(name) == 1 for name in replacements)
        mapping = str.maketrans(replacements)
        mixed[sid] = {**zh, **{key: zh[key].translate(mapping) for key in ("clean", "corrupted")},
                      **{key: en[key] for key in ("answer_token", "incorrect_answer_token")}}
    tasks["zh_enname"] = mixed
    preserved = json.loads((DATA.parent / "method_b_full_grid_79/task_zh_enname_selected79_absolute.json").read_text())
    assert {p["id"] for p in preserved["prompts"]} == set(ids)
    for p in preserved["prompts"]:
        assert all(p[k] == mixed[p["id"]][k] for k in ("clean", "corrupted", "answer_token", "incorrect_answer_token"))
    for lang in ("en", "zh"):
        prior = [json.loads(s) for s in (DATA / f"patch_primary_original_{lang}.jsonl").read_text().splitlines()]
        assert [p["source_id"] for p in prior] == ids
        for p in prior:
            sid = p["source_id"]
            donors = [sid, *manifest["control_donor_ids"][sid][lang]]
            assert donors == p["donor_ids"] and len(set(donors)) == 4
            assert set(donors) <= tasks[lang].keys()
    return ids, tasks, manifest["control_donor_ids"]


def score(model, tasks, ids, controls, file):
    import torch

    for lang, prompts in tasks.items():
        control_lang = "en" if lang == "en" else "zh"
        sources = {donor for sid in ids for donor in [sid, *controls[sid][control_lang]]}
        cache = {}
        for donor in sorted(sources):
            tokens = model.to_tokens(prompts[donor]["corrupted"])
            _, acts = model.run_with_cache(tokens, names_filter=[HOOK], return_type=None)
            cache[donor] = acts[HOOK][0, -1].clone()
        for sid in ids:
            p = prompts[sid]
            names = [p[k] for k in ("answer_token", "incorrect_answer_token")]
            candidates = [model.to_single_token(n) for n in names]
            tokens = model.to_tokens(p["clean"])
            donors = [sid, *controls[sid][control_lang]]
            vectors = torch.stack([cache[d] for d in donors])

            def patch(act, hook):
                out = act.clone()
                out[:, -1] = vectors
                return out

            clean = model(tokens)[0, -1].float()
            patched = model.run_with_hooks(tokens.repeat(4, 1), fwd_hooks=[(HOOK, patch)])[:, -1].float()
            logits = torch.cat([clean[None], patched])
            raw = logits[:, candidates].tolist()
            logp = logits.log_softmax(dim=-1)[:, candidates].tolist()
            extra = [raw[1][i] - mean(r[i] for r in raw[2:]) for i in range(2)]
            row = dict(language=lang, source_id=sid, names=names, token_ids=candidates,
                       states=["baseline", "target", "control1", "control2", "control3"],
                       donor_ids=[None, *donors], logits=raw, log_probabilities=logp,
                       target_minus_control_correct=extra[0], target_minus_control_other=extra[1],
                       extra_margin=extra[0]-extra[1])
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--output", type=Path, default=DATA / "candidate_logits_79.jsonl")
    args = parser.parse_args()
    ids, tasks, controls = inputs()
    if args.check_inputs:
        print("Verified 79 IDs, original EN/ZH donors and 79 mixed prompts.")
        return
    if not args.model_path or not args.model_path.is_dir():
        parser.error("Supply the original Gemma 2 2B weights with --model-path.")
    import torch
    from identifiability.contract import TaskSpec
    from identifiability.methods.activation_patching import ActivationPatching
    task = TaskSpec.from_json(DATA / "task_en_test.json")
    model = ActivationPatching(model_path=args.model_path, device=args.device, dtype="bfloat16",
                               position_alignment="answer_relative")._load_model(task)
    with args.output.open("x") as file, torch.inference_mode():
        score(model, tasks, ids, controls, file)
    rows = [json.loads(s) for s in args.output.read_text().splitlines()]
    for lang in tasks:
        group = [r for r in rows if r["language"] == lang]
        print(lang, {k: mean(r[k] for r in group) for k in
                     ("target_minus_control_correct", "target_minus_control_other", "extra_margin")})


if __name__ == "__main__":
    main()
