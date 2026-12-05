#!/usr/bin/env python3
"""Run Method B on the frozen paired100 tasks with resumable layer shards.

For every absolute (layer, token_position), patch:

    clean_mlp_out <- paired_corrupted_mlp_out

and record the per-prompt signed effect:

    clean_margin - patched_clean_margin

The formal CONTRACT score is the prompt mean of the absolute signed effect.
All paired100 prompts have the exact task width, so there is no invalid-tail
position and no zero-padding rule in this runner.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import torch

from identifiability.contract import ComponentScores, TaskSpec
from identifiability.methods.activation_patching import ActivationPatching


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "analysis" / "method_b_paired100"
INPUT = BASE / "input"
DEFAULT_OUTPUT = BASE / "results"
DEFAULT_MODEL = ROOT / "models" / "gemma-2-2b"
CONDITIONS = ("en", "zh", "zh_enname")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ordered_id_hash(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def parse_selection(raw: str, allowed: list[int], label: str) -> list[int]:
    if raw == "all":
        return allowed
    values = [int(value) for value in raw.split(",")]
    if not values or len(values) != len(set(values)) or not set(values) <= set(allowed):
        raise ValueError(f"invalid {label}={raw!r}; allowed={allowed}")
    return values


def chunks(values: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def load_verified_task(condition: str, model: Any, limit: int) -> tuple[TaskSpec, list[Any], Path]:
    manifest = load_json(BASE / "input_manifest.json")
    preflight = load_json(BASE / "tokenizer_preflight.json")
    if preflight.get("status") != "pass" or preflight.get("issues"):
        raise ValueError("strict tokenizer preflight is not a clean pass")

    task_path = INPUT / f"task_{condition}_paired.json"
    relative = f"input/{task_path.name}"
    expected_hash = manifest["files"][relative]
    if sha256(task_path) != expected_hash:
        raise ValueError(f"{condition}: frozen task SHA256 changed")

    task = TaskSpec.from_json(task_path)
    errors = task.validate()
    if errors:
        raise ValueError(f"{condition}: invalid TaskSpec: {errors[:3]}")
    prompts = task.prompts[: limit or None]
    if not prompts:
        raise ValueError("no prompts selected")

    for prompt in prompts:
        clean_length = int(model.to_tokens(prompt.clean, prepend_bos=True).shape[-1])
        corrupted_length = int(
            model.to_tokens(prompt.corrupted, prepend_bos=True).shape[-1]
        )
        if clean_length != len(task.token_positions):
            raise ValueError(
                f"{condition}/{prompt.id}: runtime clean length {clean_length} "
                f"!= task width {len(task.token_positions)}"
            )
        if corrupted_length != clean_length:
            raise ValueError(f"{condition}/{prompt.id}: runtime length mismatch")
        if prompt.answer_position != clean_length - 1:
            raise ValueError(f"{condition}/{prompt.id}: answer_position is not final")
    return task, prompts, task_path


def validate_existing_shard(
    shard: dict[str, Any],
    *,
    condition: str,
    layer: int,
    positions: list[int],
    prompt_count: int,
    task_hash: str,
) -> None:
    expected = {
        "condition": condition,
        "layer": layer,
        "token_positions": positions,
        "prompt_count": prompt_count,
        "task_sha256": task_hash,
    }
    for key, value in expected.items():
        if shard.get(key) != value:
            raise ValueError(f"stale/incompatible shard for {condition}/L{layer}: {key}")
    records = shard.get("component_scores", [])
    if len(records) != len(positions):
        raise ValueError(f"incomplete shard for {condition}/L{layer}")
    seen: set[int] = set()
    for record in records:
        position = int(record["token_position"])
        score = float(record["score"])
        if int(record["layer"]) != layer or position not in positions or position in seen:
            raise ValueError(f"invalid/duplicate shard unit for {condition}/L{layer}")
        if not math.isfinite(score) or score < 0:
            raise ValueError(f"invalid shard score for {condition}/L{layer}/P{position}")
        seen.add(position)


def run_layer(
    *,
    condition: str,
    layer: int,
    positions: list[int],
    prompts: list[Any],
    model: Any,
    batch_size: int,
    task_hash: str,
    shard_path: Path,
    signed_path: Path,
) -> dict[str, Any]:
    if shard_path.exists():
        if not signed_path.exists():
            raise ValueError(f"score shard exists without signed effects: {shard_path}")
        shard = load_json(shard_path)
        validate_existing_shard(
            shard,
            condition=condition,
            layer=layer,
            positions=positions,
            prompt_count=len(prompts),
            task_hash=task_hash,
        )
        print(f"resume: verified {condition} layer {layer}", flush=True)
        return shard

    hook_name = f"blocks.{layer}.hook_mlp_out"
    if hook_name not in model.hook_dict:
        raise ValueError(f"missing model hook {hook_name}")

    totals = {position: 0.0 for position in positions}
    counts = {position: 0 for position in positions}
    temporary_signed = signed_path.with_suffix(signed_path.suffix + ".tmp")
    temporary_signed.parent.mkdir(parents=True, exist_ok=True)

    indexed_prompts = list(enumerate(prompts))
    with temporary_signed.open("w", encoding="utf-8") as details, torch.inference_mode():
        for batch in chunks(indexed_prompts, batch_size):
            ordinals = [item[0] for item in batch]
            batch_prompts = [item[1] for item in batch]
            clean_tokens = model.to_tokens(
                [prompt.clean for prompt in batch_prompts], prepend_bos=True
            )
            corrupted_tokens = model.to_tokens(
                [prompt.corrupted for prompt in batch_prompts], prepend_bos=True
            )
            if clean_tokens.shape != corrupted_tokens.shape:
                raise ValueError(f"{condition}/L{layer}: batched token shapes differ")

            answer_ids = torch.tensor(
                [model.to_single_token(prompt.answer_token) for prompt in batch_prompts],
                device=clean_tokens.device,
            )
            wrong_ids = torch.tensor(
                [
                    model.to_single_token(prompt.incorrect_answer_token)
                    for prompt in batch_prompts
                ],
                device=clean_tokens.device,
            )
            rows = torch.arange(len(batch_prompts), device=clean_tokens.device)
            clean_logits = model(clean_tokens, return_type="logits")[:, -1]
            clean_margins = (
                clean_logits[rows, answer_ids] - clean_logits[rows, wrong_ids]
            ).float()
            del clean_logits

            _, corrupted_cache = model.run_with_cache(
                corrupted_tokens,
                names_filter=lambda name: name == hook_name,
                return_type=None,
            )
            source = corrupted_cache[hook_name]

            for position in positions:
                def patch_mlp_out(
                    activation: torch.Tensor,
                    hook: Any,
                    *,
                    source_activation: torch.Tensor = source,
                    absolute_position: int = position,
                ) -> torch.Tensor:
                    patched = activation.clone()
                    patched[:, absolute_position, :] = source_activation[:, absolute_position, :]
                    return patched

                patched_logits = model.run_with_hooks(
                    clean_tokens,
                    return_type="logits",
                    fwd_hooks=[(hook_name, patch_mlp_out)],
                )[:, -1]
                patched_margins = (
                    patched_logits[rows, answer_ids] - patched_logits[rows, wrong_ids]
                ).float()
                signed = clean_margins - patched_margins

                for row, (ordinal, prompt) in enumerate(zip(ordinals, batch_prompts)):
                    signed_value = float(signed[row].detach().cpu())
                    clean_value = float(clean_margins[row].detach().cpu())
                    patched_value = float(patched_margins[row].detach().cpu())
                    if not all(map(math.isfinite, (signed_value, clean_value, patched_value))):
                        raise ValueError(
                            f"non-finite result: {condition}/{prompt.id}/L{layer}/P{position}"
                        )
                    totals[position] += abs(signed_value)
                    counts[position] += 1
                    details.write(
                        json.dumps(
                            {
                                "source_id": prompt.id,
                                "pair_id": f"pair_{ordinal:04d}",
                                "language_condition": condition,
                                "layer": layer,
                                "token_position": position,
                                "hook": hook_name,
                                "patch_direction": "clean_mlp_out<-paired_corrupted_mlp_out",
                                "clean_margin": clean_value,
                                "patched_clean_margin": patched_value,
                                "signed_effect_clean_minus_patched": signed_value,
                                "absolute_effect": abs(signed_value),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                del patched_logits, patched_margins, signed
            del corrupted_cache, source, clean_tokens, corrupted_tokens

    if any(count != len(prompts) for count in counts.values()):
        raise ValueError(f"incomplete prompt counts for {condition}/L{layer}: {counts}")
    os.replace(temporary_signed, signed_path)

    shard = {
        "schema_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "condition": condition,
        "layer": layer,
        "token_positions": positions,
        "prompt_count": len(prompts),
        "task_sha256": task_hash,
        "signed_effect_file": str(signed_path.relative_to(ROOT)),
        "signed_effect_definition": "clean_margin-patched_clean_margin",
        "aggregation": "mean_prompt(abs(signed_effect))",
        "component_scores": [
            {
                "layer": layer,
                "token_position": position,
                "score": totals[position] / counts[position],
            }
            for position in positions
        ],
    }
    atomic_json(shard_path, shard)
    print(f"completed {condition} layer {layer}", flush=True)
    return shard


def merge_condition(
    *,
    condition: str,
    task: TaskSpec,
    task_path: Path,
    prompts: list[Any],
    layers: list[int],
    positions: list[int],
    shards: list[dict[str, Any]],
    output_dir: Path,
    model_path: Path,
    is_full: bool,
) -> Path:
    records = [record for shard in shards for record in shard["component_scores"]]
    expected_units = {(layer, position) for layer in layers for position in positions}
    actual_units = {(int(r["layer"]), int(r["token_position"])) for r in records}
    if len(records) != len(expected_units) or actual_units != expected_units:
        raise ValueError(f"{condition}: merged grid has duplicate or missing units")

    result = ComponentScores.from_records(
        method="activation_patching",
        task=task.task,
        model_name=task.model_name,
        records=records,
        method_params={
            "patching_type": "paired_resample_ablation",
            "patch_direction": "clean_mlp_out<-paired_corrupted_mlp_out",
            "hook": "blocks.{layer}.hook_mlp_out",
            "signed_effect_definition": "clean_margin-patched_clean_margin",
            "aggregation": "mean_prompt(abs(signed_effect))",
            "signed_effect_storage": str(
                (output_dir / "signed_effects" / condition).relative_to(ROOT)
            ),
            "dtype": "bfloat16",
            "device": "cuda:0",
            "prepend_bos": True,
            "position_alignment": "absolute_zero_based_prompt_index",
            "invalid_position_rule": "none; every prompt exactly matches the task grid width",
            "num_prompts": len(prompts),
            "language_condition": condition,
            "ordered_id_sha256_newline_joined": ordered_id_hash(
                [prompt.id for prompt in prompts]
            ),
            "task_file": str(task_path.relative_to(ROOT)),
            "task_sha256": sha256(task_path),
            "input_manifest": str((BASE / "input_manifest.json").relative_to(ROOT)),
            "tokenizer_preflight": str(
                (BASE / "tokenizer_preflight.json").relative_to(ROOT)
            ),
            "model_path": str(model_path),
            "code_commit": git_commit(),
            "run_type": "full" if is_full else "smoke",
        },
    )
    result.ensure_valid(task)
    if is_full and len(result.component_scores) != len(task.layers) * len(task.token_positions):
        raise ValueError(f"{condition}: full result is not the complete task grid")

    suffix = "" if is_full else "_smoke"
    scores_path = output_dir / f"scores_activation_patching_{condition}{suffix}.json"
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_json(scores_path)
    return scores_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=(*CONDITIONS, "all"), default="all")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--layers", default="all")
    parser.add_argument("--positions", default="all")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.limit < 0 or args.batch_size <= 0:
        parser.error("--limit must be >= 0 and --batch-size must be > 0")
    if not args.model_path.is_dir():
        parser.error(f"model path not found: {args.model_path}")

    conditions = CONDITIONS if args.condition == "all" else (args.condition,)
    first_task = TaskSpec.from_json(INPUT / f"task_{conditions[0]}_paired.json")
    patcher = ActivationPatching(
        model_path=args.model_path,
        device="cuda:0",
        dtype="bfloat16",
        position_alignment="absolute",
    )
    model = patcher._load_model(first_task)
    model.eval()

    for condition in conditions:
        task, prompts, task_path = load_verified_task(condition, model, args.limit)
        layers = parse_selection(args.layers, task.layers, "layers")
        positions = parse_selection(args.positions, task.token_positions, "positions")
        is_full = (
            args.limit == 0
            and layers == task.layers
            and positions == task.token_positions
        )
        run_root = args.output_dir if is_full else args.output_dir / "smoke"
        task_hash = sha256(task_path)
        shards: list[dict[str, Any]] = []
        for layer in layers:
            shard_path = run_root / "checkpoints" / condition / f"layer_{layer:02d}.json"
            signed_path = run_root / "signed_effects" / condition / f"layer_{layer:02d}.jsonl"
            shards.append(
                run_layer(
                    condition=condition,
                    layer=layer,
                    positions=positions,
                    prompts=prompts,
                    model=model,
                    batch_size=args.batch_size,
                    task_hash=task_hash,
                    shard_path=shard_path,
                    signed_path=signed_path,
                )
            )
        scores_path = merge_condition(
            condition=condition,
            task=task,
            task_path=task_path,
            prompts=prompts,
            layers=layers,
            positions=positions,
            shards=shards,
            output_dir=run_root,
            model_path=args.model_path,
            is_full=is_full,
        )
        print(f"saved {scores_path}", flush=True)


if __name__ == "__main__":
    main()
