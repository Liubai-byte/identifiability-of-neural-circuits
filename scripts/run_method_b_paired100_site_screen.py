"""Screen fixed Method B sites on paired100 with three unrelated donors.

This is an exploratory follow-up to the completed full-grid scan. It keeps the
same paired100 prompts, model, hook, and clean<-corrupted direction. The
unrelated controls are fixed from pairing_source before any patch output.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "analysis/method_b_paired100"
MODEL = ROOT / "models/gemma-2-2b"
CONDITIONS = ("en", "zh", "zh_enname")
SITES = {
    "l0_io": (0, "io"),
    "l0_s1": (0, "s1"),
    "l16_s1": (16, "s1"),
    "l17_io": (17, "io"),
    "l17_s1": (17, "s1"),
    "l17_end": (17, "end"),
    "l18_s1": (18, "s1"),
    "l18_end": (18, "end"),
    "l24_end": (24, "end"),
    "l25_end": (25, "end"),
}


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare() -> tuple[list[dict], dict, dict]:
    source = BASE / "input/pairing_source.json"
    manifest = read(BASE / "input_manifest.json")
    assert sha(source) == manifest["files"]["input/pairing_source.json"]
    pairs = read(source)["pairs"]
    assert len(pairs) == 100
    tasks = {}
    for condition in CONDITIONS:
        path = BASE / "input" / f"task_{condition}_paired.json"
        assert sha(path) == manifest["files"][f"input/{path.name}"]
        prompts = read(path)["prompts"]
        assert len(prompts) == 100
        assert [p["id"].split("_")[-1] for p in prompts] == [f"{i:04d}" for i in range(100)]
        roles = read(BASE / "input" / f"roles_{condition}_paired.json")
        tasks[condition] = {"prompts": prompts, "roles": roles, "task_sha256": sha(path)}

    # Every condition uses the same pair index for its three control donors.
    # Disjoint name indices prevent an unrelated control from reusing a name
    # from the recipient's clean or paired-corrupted prompt.
    rng = random.Random(1903)
    controls = {}
    for i, pair in enumerate(pairs):
        recipient_names = {pair[k] for k in ("io_i", "s_i", "corrupt_io_i", "corrupt_s_i")}
        candidates = list(range(100))
        rng.shuffle(candidates)
        valid = [
            j for j in candidates
            if j != i and not recipient_names.intersection(
                {pairs[j]["corrupt_io_i"], pairs[j]["corrupt_s_i"]}
            )
        ]
        assert len(valid) >= 3
        controls[f"pair_{i:04d}"] = [f"pair_{j:04d}" for j in valid[:3]]
    return pairs, tasks, {
        "schema_version": "1.0",
        "cohort": "method_b_paired100",
        "pairing_source_sha256": sha(source),
        "control_rule": "seed 1903; shuffled other pair indices; first three with corrupted name indices disjoint from recipient clean and corrupted names",
        "controls": controls,
        "sites": {name: {"layer": layer, "role": role} for name, (layer, role) in SITES.items()},
        "task_sha256": {condition: tasks[condition]["task_sha256"] for condition in CONDITIONS},
    }


def role_positions(tasks: dict, condition: str) -> dict[str, int]:
    roles = tasks[condition]["roles"]
    # roles_* files are keyed by prompt ID; positions are fixed in this template.
    first = next(iter(roles.values()))
    if not all(roles[p["id"]] == first for p in tasks[condition]["prompts"]):
        raise ValueError(f"role positions vary within {condition}")
    return {"io": int(first["io"][0]), "s1": int(first["s1"][0])}


def run(args, pairs: list[dict], tasks: dict, donor_manifest: dict) -> None:
    import torch
    from identifiability.contract import TaskSpec
    from identifiability.methods.activation_patching import ActivationPatching

    assert read(BASE / "tokenizer_preflight.json")["status"] == "pass"
    task = TaskSpec.from_json(BASE / "input/task_en_paired.json")
    model = ActivationPatching(
        model_path=args.model_path, device=args.device, dtype="bfloat16",
        position_alignment="absolute",
    )._load_model(task)
    model.eval()
    selected = tuple(SITES) if args.sites == "all" else tuple(args.sites.split(","))
    if len(set(selected)) != len(selected) or not set(selected) <= set(SITES):
        raise ValueError("invalid --sites")
    conditions = CONDITIONS if args.condition == "all" else (args.condition,)
    if args.limit and not 1 <= args.limit <= 100:
        raise ValueError("--limit must be 1..100")
    limit = args.limit or 100
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output, torch.inference_mode():
        for condition in conditions:
            prompts = tasks[condition]["prompts"]
            pos = role_positions(tasks, condition)
            pos["end"] = int(prompts[0]["answer_position"])
            assert all(p["answer_position"] == pos["end"] for p in prompts)
            needed = {i for i in range(limit)}
            for i in range(limit):
                needed.update(int(x[-4:]) for x in donor_manifest["controls"][f"pair_{i:04d}"])
            hooks = {f"blocks.{SITES[name][0]}.hook_mlp_out" for name in selected}
            cache = {}
            for i in sorted(needed):
                tokens = model.to_tokens(prompts[i]["corrupted"])
                _, acts = model.run_with_cache(tokens, names_filter=lambda n: n in hooks, return_type=None)
                cache[i] = {
                    name: acts[f"blocks.{SITES[name][0]}.hook_mlp_out"][0, pos[SITES[name][1]]].clone()
                    for name in selected
                }
            for i in range(limit):
                p = prompts[i]
                candidate_names = [p["answer_token"], p["incorrect_answer_token"]]
                candidate_ids = [model.to_single_token(n) for n in candidate_names]
                clean_tokens = model.to_tokens(p["clean"])
                baseline_logits = model(clean_tokens)[0, -1].float()
                pair_id = f"pair_{i:04d}"
                donor_indices = [i, *(int(x[-4:]) for x in donor_manifest["controls"][pair_id])]
                for name in selected:
                    layer, role = SITES[name]
                    hook_name = f"blocks.{layer}.hook_mlp_out"
                    vectors = torch.stack([cache[j][name] for j in donor_indices])
                    def patch(activation, hook, vectors=vectors, position=pos[role]):
                        result = activation.clone()
                        result[:, position] = vectors
                        return result
                    logits = model.run_with_hooks(
                        clean_tokens.repeat(4, 1), fwd_hooks=[(hook_name, patch)],
                    )[:, -1].float()
                    all_logits = torch.cat([baseline_logits[None], logits])
                    raw = all_logits[:, candidate_ids].tolist()
                    logp = all_logits.log_softmax(dim=-1)[:, candidate_ids].tolist()
                    target_extra = [raw[1][j] - mean(row[j] for row in raw[2:]) for j in range(2)]
                    row = {
                        "pair_id": pair_id, "condition": condition,
                        "site": name, "layer": layer, "role": role,
                        "position": pos[role], "recipient_id": p["id"],
                        "candidate_names": candidate_names, "candidate_ids": candidate_ids,
                        "states": ["baseline", "paired", "control1", "control2", "control3"],
                        "donor_pair_ids": [None, *[f"pair_{j:04d}" for j in donor_indices]],
                        "logits": raw, "log_probabilities": logp,
                        "paired_minus_controls_correct": target_extra[0],
                        "paired_minus_controls_other": target_extra[1],
                        "paired_minus_controls_margin": target_extra[0] - target_extra[1],
                    }
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
            print(condition, "completed", limit, "pairs", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--model-path", type=Path, default=MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--condition", choices=(*CONDITIONS, "all"), default="all")
    parser.add_argument("--sites", default="all")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, default=BASE / "site_screen_100.jsonl")
    parser.add_argument("--donor-manifest", type=Path, default=BASE / "site_screen_donors.json")
    args = parser.parse_args()
    pairs, tasks, manifest = prepare()
    if args.prepare:
        args.donor_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.donor_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("saved", args.donor_manifest)
        return
    if not args.model_path.is_dir():
        parser.error(f"model directory missing: {args.model_path}")
    assert args.donor_manifest.is_file(), "run --prepare first"
    assert read(args.donor_manifest) == manifest, "donor manifest changed"
    run(args, pairs, tasks, manifest)


if __name__ == "__main__":
    main()
