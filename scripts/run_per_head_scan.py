"""Paired EN/ZH attention-head resample scan at the last prompt token.

Exploratory screen on the existing 79 selected pairs. Each JSONL row preserves
the signed per-sample effect; this is not a confirmatory held-out test.
"""
from __future__ import annotations

import argparse
import json
from glob import glob
from pathlib import Path

import torch

from identifiability.contract import TaskSpec
from identifiability.methods.activation_patching import ActivationPatching


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "analysis" / "cross_language_mechanism_confirm"


def parse_layers(raw: str, n_layers: int) -> list[int]:
    layers = list(range(n_layers)) if raw == "all" else [int(x) for x in raw.split(",")]
    if not layers or len(set(layers)) != len(layers) or any(x < 0 or x >= n_layers for x in layers):
        raise ValueError(f"Invalid layers {raw!r}; model has {n_layers} layers")
    return layers


def margin(logits: torch.Tensor, answer: int, wrong: int) -> torch.Tensor:
    return logits[..., answer].float() - logits[..., wrong].float()


def run(args: argparse.Namespace) -> None:
    manifest = json.loads((DATA / "content_language_manifest.json").read_text())
    ids = manifest["selected_ids"][: args.limit or None]
    tasks = {lang: TaskSpec.from_json(DATA / f"task_{lang}_test.json") for lang in ("en", "zh")}
    prompts = {lang: {p.id: p for p in tasks[lang].prompts} for lang in tasks}
    missing = {lang: sorted(set(ids) - set(prompts[lang])) for lang in tasks}
    if any(missing.values()):
        raise ValueError(f"Missing paired prompts: {missing}")
    model_paths = glob("/ai/B/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/*")
    if len(model_paths) != 1:
        raise RuntimeError(f"Expected one cached model snapshot, found {len(model_paths)}")
    model = ActivationPatching(
        model_path=model_paths[0], device="cuda:0", dtype="bfloat16",
        position_alignment="answer_relative",
    )._load_model(tasks["en"])
    model.eval()
    layers = parse_layers(args.layers, int(model.cfg.n_layers))
    n_heads = int(model.cfg.n_heads)
    hook_names = {layer: f"blocks.{layer}.attn.hook_z" for layer in layers}
    if not set(hook_names.values()) <= set(model.hook_dict):
        raise RuntimeError("Model is missing one or more attention hook_z hooks")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite {output}; use --overwrite deliberately")
    metadata = {
        "source_commit": "1de1921", "model_path": model_paths[0],
        "layers": layers, "n_heads": n_heads, "ids": ids,
        "hook": "attn.hook_z", "position": "last_prompt_token",
        "dtype": "bfloat16", "batch_heads": args.batch_heads,
        "effect": "clean_margin-patched_clean_margin (damage), or patched_corrupt_margin-corrupt_margin (recovery)",
    }
    output.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(f"model={model.cfg.n_layers} layers x {n_heads} heads; pairs={len(ids)}; output={output}", flush=True)

    with torch.inference_mode(), output.open("w") as fout:
        for lang in ("en", "zh"):
            for i, sid in enumerate(ids, 1):
                p = prompts[lang][sid]
                tokens = {kind: model.to_tokens(getattr(p, kind)) for kind in ("clean", "corrupted")}
                if tokens["clean"].shape != tokens["corrupted"].shape:
                    raise ValueError(f"Unequal clean/corrupted lengths: {lang}/{sid}")
                answer = model.to_single_token(p.answer_token)
                wrong = model.to_single_token(p.incorrect_answer_token)
                caches: dict[str, dict[int, torch.Tensor]] = {}
                baselines: dict[str, torch.Tensor] = {}
                argmaxes: dict[str, int] = {}
                for kind in ("clean", "corrupted"):
                    logits, cache = model.run_with_cache(
                        tokens[kind], names_filter=lambda name: name in hook_names.values(),
                        return_type="logits",
                    )
                    baselines[kind] = margin(logits[0, -1], answer, wrong)
                    argmaxes[kind] = int(logits[0, -1].argmax())
                    caches[kind] = {layer: cache[name][0, -1].detach().clone() for layer, name in hook_names.items()}
                    for layer, z in caches[kind].items():
                        if z.shape[0] != n_heads:
                            raise RuntimeError(f"Unexpected hook_z shape at layer {layer}: {tuple(z.shape)}")
                    del logits, cache

                for direction, recipient, donor in (
                    ("damage", "clean", "corrupted"),
                    ("recovery", "corrupted", "clean"),
                ):
                    for layer, hook_name in hook_names.items():
                        source_z = caches[donor][layer]
                        for start in range(0, n_heads, args.batch_heads):
                            heads = list(range(start, min(start + args.batch_heads, n_heads)))
                            batch = tokens[recipient].expand(len(heads), -1).contiguous()

                            def patch(act: torch.Tensor, hook, hs=heads, src=source_z):
                                out = act.clone()
                                rows = torch.arange(len(hs), device=act.device)
                                cols = torch.tensor(hs, device=act.device)
                                out[rows, -1, cols, :] = src[cols, :]
                                return out

                            patched = model.run_with_hooks(batch, fwd_hooks=[(hook_name, patch)], return_type="logits")[:, -1]
                            patched_margins = margin(patched, answer, wrong)
                            for row, head in enumerate(heads):
                                value = float(patched_margins[row])
                                base = float(baselines[recipient])
                                effect = base - value if direction == "damage" else value - base
                                record = {
                                    "source_id": sid, "language": lang, "layer": layer, "head": head,
                                    "direction": direction, "recipient": recipient, "donor": donor,
                                    "answer_token_id": answer, "wrong_token_id": wrong,
                                    "clean_margin": float(baselines["clean"]),
                                    "corrupted_margin": float(baselines["corrupted"]),
                                    "baseline_recipient_argmax_id": argmaxes[recipient],
                                    "patched_margin": value, "patched_argmax_id": int(patched[row].argmax()),
                                    "effect": effect,
                                }
                                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                            del patched, batch
                fout.flush()
                if i % 5 == 0 or i == len(ids):
                    print(f"{lang}: {i}/{len(ids)} pairs done", flush=True)
    print(f"saved {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", default="all", help="all or comma-separated layer numbers")
    parser.add_argument("--limit", type=int, default=0, help="first N pairs for smoke testing")
    parser.add_argument("--batch-heads", type=int, default=4)
    parser.add_argument("--output", default=str(DATA / "per_head_scan.jsonl"))
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args()
    if arguments.batch_heads < 1:
        parser.error("--batch-heads must be positive")
    if arguments.limit < 0:
        parser.error("--limit must be nonnegative")
    run(arguments)
