#!/usr/bin/env python3
"""Run Method B's full layer x absolute-token-position scan on the frozen 79 IDs.

The script first materializes three matched conditions (EN, ZH, and Chinese
sentences with the original English names).  For each condition, the formal
grid uses absolute zero-based prompt token positions from 0 through that
condition's maximum prompt length minus one, as required by CONTRACT.md.
Positions beyond a shorter prompt's length are explicit invalid cells with
zero per-prompt effect, so every formal score retains the frozen denominator.

Formal ComponentScores use Method B's established definition:

    mean_prompt(abs(clean_margin - patched_clean_margin))

Signed per-prompt effects are written separately as JSONL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import torch
from transformers import AutoTokenizer

from identifiability.contract import ComponentScores, TaskSpec
from identifiability.methods.activation_patching import ActivationPatching


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "analysis" / "cross_language_mechanism_confirm"
DEFAULT_OUTPUT_DIR = ROOT / "analysis" / "method_b_full_grid_79"
DEFAULT_MODEL = ROOT / "models" / "gemma-2-2b"
CONDITIONS = ("en", "zh", "zh_enname")


def sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ordered_id_sha256(ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def make_mixed_prompt(
    zh_prompt: dict[str, Any],
    en_prompt: dict[str, Any],
    inverse_name_map: dict[str, str],
) -> dict[str, Any]:
    """Replace only the two Chinese names with their matched English names."""
    mixed = deepcopy(zh_prompt)
    cn_answer = mixed["answer_token"]
    cn_wrong = mixed["incorrect_answer_token"]
    if cn_answer not in inverse_name_map or cn_wrong not in inverse_name_map:
        raise ValueError(f"{mixed['id']}: missing Chinese-to-English name mapping")
    answer_name = inverse_name_map[cn_answer]
    wrong_name = inverse_name_map[cn_wrong]
    if en_prompt["answer_token"].strip() != answer_name:
        raise ValueError(f"{mixed['id']}: answer-name mapping disagrees with EN task")
    if en_prompt["incorrect_answer_token"].strip() != wrong_name:
        raise ValueError(f"{mixed['id']}: incorrect-name mapping disagrees with EN task")

    for field, answer_count, wrong_count in (
        ("clean", 1, 2),
        ("corrupted", 2, 1),
    ):
        text = mixed[field]
        if text.count(cn_answer) != answer_count or text.count(cn_wrong) != wrong_count:
            raise ValueError(f"{mixed['id']}: unexpected {field} name counts")
        mixed[field] = text.replace(cn_answer, answer_name).replace(cn_wrong, wrong_name)
    mixed["answer_token"] = " " + answer_name
    mixed["incorrect_answer_token"] = " " + wrong_name
    return mixed


def prepare(output_dir: Path, model_path: Path) -> dict[str, Any]:
    manifest_path = SOURCE_DIR / "content_language_manifest.json"
    en_path = SOURCE_DIR / "task_en_test.json"
    zh_path = SOURCE_DIR / "task_zh_test.json"
    audit_path = SOURCE_DIR / "sample_audit.json"
    manifest = load_json(manifest_path)
    ids = list(manifest["selected_ids"])
    if len(ids) != 79 or len(set(ids)) != 79:
        raise ValueError("content_language_manifest.json must contain 79 unique IDs")

    source_tasks = {"en": load_json(en_path), "zh": load_json(zh_path)}
    by_condition = {
        condition: {p["id"]: p for p in source_tasks[condition]["prompts"]}
        for condition in ("en", "zh")
    }
    for condition in ("en", "zh"):
        missing = [sid for sid in ids if sid not in by_condition[condition]]
        if missing:
            raise ValueError(f"{condition}: missing selected IDs {missing[:5]}")

    name_map = load_json(audit_path)["name_map"]
    inverse_name_map = {chinese: english for english, chinese in name_map.items()}
    if len(inverse_name_map) != len(name_map):
        raise ValueError("sample_audit.json name_map is not one-to-one")

    prompts: dict[str, list[dict[str, Any]]] = {
        "en": [deepcopy(by_condition["en"][sid]) for sid in ids],
        "zh": [deepcopy(by_condition["zh"][sid]) for sid in ids],
        "zh_enname": [
            make_mixed_prompt(
                by_condition["zh"][sid], by_condition["en"][sid], inverse_name_map
            )
            for sid in ids
        ],
    }

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    records: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        for prompt in prompts[condition]:
            clean_ids = tokenizer.encode(prompt["clean"], add_special_tokens=True)
            corrupted_ids = tokenizer.encode(prompt["corrupted"], add_special_tokens=True)
            answer_ids = tokenizer.encode(
                prompt["answer_token"], add_special_tokens=False
            )
            wrong_ids = tokenizer.encode(
                prompt["incorrect_answer_token"], add_special_tokens=False
            )
            record = {
                "id": prompt["id"],
                "condition": condition,
                "clean_length": len(clean_ids),
                "corrupted_length": len(corrupted_ids),
                "answer_token_ids": answer_ids,
                "incorrect_answer_token_ids": wrong_ids,
            }
            records.append(record)
            if (
                len(clean_ids) != len(corrupted_ids)
                or len(answer_ids) != 1
                or len(wrong_ids) != 1
            ):
                issues.append(record)
    if issues:
        dump_json(output_dir / "preflight_failed.json", {"issues": issues})
        raise ValueError(f"preflight found {len(issues)} tokenization issues")

    output_dir.mkdir(parents=True, exist_ok=True)
    task_hashes: dict[str, str] = {}
    absolute_positions_by_condition: dict[str, list[int]] = {}
    for condition in CONDITIONS:
        condition_records = [
            record for record in records if record["condition"] == condition
        ]
        max_length = max(record["clean_length"] for record in condition_records)
        absolute_positions = list(range(max_length))
        absolute_positions_by_condition[condition] = absolute_positions
        base = source_tasks["en" if condition == "en" else "zh"]
        task = {
            **{k: deepcopy(v) for k, v in base.items() if k != "prompts"},
            "component_scope": {
                "unit": "mlp_layer_token",
                "layers": list(range(26)),
                "token_positions": absolute_positions,
            },
            "prompts": [],
        }
        lengths_by_id = {
            record["id"]: record["clean_length"] for record in condition_records
        }
        for prompt in prompts[condition]:
            derived = deepcopy(prompt)
            derived["answer_position"] = lengths_by_id[prompt["id"]] - 1
            task["prompts"].append(derived)
        task_path = output_dir / f"task_{condition}_selected79_absolute.json"
        dump_json(task_path, task)
        parsed = TaskSpec.from_json(task_path)
        errors = parsed.validate()
        if errors:
            raise ValueError(f"derived {condition} TaskSpec invalid: {errors[:3]}")
        task_hashes[condition] = sha256_bytes(task_path)

    length_distributions = {
        condition: dict(
            sorted(
                Counter(
                    record["clean_length"]
                    for record in records
                    if record["condition"] == condition
                ).items()
            )
        )
        for condition in CONDITIONS
    }
    preflight = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cohort_source": str(manifest_path.relative_to(ROOT)),
        "selected_ids": ids,
        "selected_id_sha256_newline_joined": ordered_id_sha256(ids),
        "selected_count": len(ids),
        "source_sha256": {
            "manifest": sha256_bytes(manifest_path),
            "task_en_test": sha256_bytes(en_path),
            "task_zh_test": sha256_bytes(zh_path),
            "sample_audit": sha256_bytes(audit_path),
        },
        "derived_task_sha256": task_hashes,
        "conditions": list(CONDITIONS),
        "model_path": str(model_path),
        "tokenizer_class": type(tokenizer).__name__,
        "prepend_bos": True,
        "length_distributions": length_distributions,
        "grid_rule": "per-condition union of absolute zero-based prompt positions",
        "absolute_token_positions_by_condition": absolute_positions_by_condition,
        "invalid_position_rule": (
            "if token_position >= prompt sequence_length, per-prompt effect is "
            "explicitly zero and remains in the frozen-79 aggregation denominator"
        ),
        "expected_component_scores_by_condition": {
            condition: 26 * len(positions)
            for condition, positions in absolute_positions_by_condition.items()
        },
        "issues": issues,
        "records": records,
    }
    dump_json(output_dir / "preflight.json", preflight)
    return preflight


def parse_int_selection(raw: str, full: list[int], name: str) -> list[int]:
    if raw == "all":
        return full
    values = [int(value) for value in raw.split(",")]
    if not values or len(set(values)) != len(values) or not set(values) <= set(full):
        raise ValueError(f"invalid {name}: {raw!r}; allowed={full}")
    return values


def chunks(values: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def run_condition(
    condition: str,
    output_dir: Path,
    model: Any,
    model_path: Path,
    layers: list[int],
    absolute_positions: list[int],
    limit: int,
    batch_size: int,
) -> tuple[Path, Path]:
    task_path = output_dir / f"task_{condition}_selected79_absolute.json"
    task = TaskSpec.from_json(task_path)
    prompts = task.prompts[: limit or None]
    if not prompts:
        raise ValueError("no prompts selected")
    hook_names = {layer: f"blocks.{layer}.hook_mlp_out" for layer in layers}
    missing_hooks = set(hook_names.values()) - set(model.hook_dict)
    if missing_hooks:
        raise ValueError(f"model is missing hooks: {sorted(missing_hooks)}")

    positions_by_length: dict[int, list[Any]] = defaultdict(list)
    for prompt in prompts:
        seq_len = int(model.to_tokens(prompt.clean, prepend_bos=True).shape[-1])
        corrupted_len = int(
            model.to_tokens(prompt.corrupted, prepend_bos=True).shape[-1]
        )
        if seq_len != corrupted_len:
            raise ValueError(f"{prompt.id}: clean/corrupted length mismatch at runtime")
        positions_by_length[seq_len].append(prompt)

    is_full = (
        not limit
        and layers == task.layers
        and absolute_positions == task.token_positions
    )
    tag = "full" if is_full else (
        f"smoke_n{len(prompts)}_l{'-'.join(map(str, layers))}"
        f"_p{'-'.join(map(str, absolute_positions))}"
    )
    scores_path = output_dir / f"scores_activation_patching_{condition}_{tag}.json"
    details_path = output_dir / f"signed_effects_activation_patching_{condition}_{tag}.jsonl"

    totals = {(layer, position): 0.0 for layer in layers for position in absolute_positions}
    counts = {(layer, position): 0 for layer in layers for position in absolute_positions}
    with details_path.open("w", encoding="utf-8") as details, torch.inference_mode():
        for seq_len in sorted(positions_by_length):
            group = positions_by_length[seq_len]
            for batch_prompts in chunks(group, batch_size):
                clean_tokens = model.to_tokens(
                    [prompt.clean for prompt in batch_prompts], prepend_bos=True
                )
                corrupted_tokens = model.to_tokens(
                    [prompt.corrupted for prompt in batch_prompts], prepend_bos=True
                )
                if clean_tokens.shape != corrupted_tokens.shape:
                    raise ValueError("batched clean/corrupted token shapes differ")
                if int(clean_tokens.shape[-1]) != seq_len:
                    raise ValueError("unexpected padding or sequence length in batch")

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
                row_index = torch.arange(len(batch_prompts), device=clean_tokens.device)
                clean_logits = model(clean_tokens, return_type="logits")[:, -1]
                clean_margins = (
                    clean_logits[row_index, answer_ids] - clean_logits[row_index, wrong_ids]
                ).float()
                del clean_logits
                _, corrupted_cache = model.run_with_cache(
                    corrupted_tokens,
                    names_filter=lambda name: name in set(hook_names.values()),
                    return_type=None,
                )

                for layer in layers:
                    hook_name = hook_names[layer]
                    source = corrupted_cache[hook_name]
                    for token_position in absolute_positions:
                        key = (layer, token_position)
                        if token_position >= seq_len:
                            for row, prompt in enumerate(batch_prompts):
                                counts[key] += 1
                                details.write(
                                    json.dumps(
                                        {
                                            "source_id": prompt.id,
                                            "language_condition": condition,
                                            "layer": layer,
                                            "token_position": token_position,
                                            "actual_position": None,
                                            "valid_position": False,
                                            "sequence_length": seq_len,
                                            "hook": hook_name,
                                            "patch_direction": "clean_mlp_out<-paired_corrupted_mlp_out",
                                            "clean_margin": float(clean_margins[row].cpu()),
                                            "patched_clean_margin": float(clean_margins[row].cpu()),
                                            "signed_effect_clean_minus_patched": 0.0,
                                            "absolute_effect": 0.0,
                                        },
                                        ensure_ascii=False,
                                    )
                                    + "\n"
                                )
                            continue

                        def patch_mlp_out(
                            activation: torch.Tensor,
                            hook: Any,
                            *,
                            source_activation: torch.Tensor = source,
                            position: int = token_position,
                        ) -> torch.Tensor:
                            patched = activation.clone()
                            patched[:, position, :] = source_activation[:, position, :]
                            return patched

                        patched_logits = model.run_with_hooks(
                            clean_tokens,
                            return_type="logits",
                            fwd_hooks=[(hook_name, patch_mlp_out)],
                        )[:, -1]
                        patched_margins = (
                            patched_logits[row_index, answer_ids]
                            - patched_logits[row_index, wrong_ids]
                        ).float()
                        signed = clean_margins - patched_margins
                        for row, prompt in enumerate(batch_prompts):
                            value = float(signed[row].detach().cpu())
                            if not math.isfinite(value):
                                raise ValueError(
                                    f"non-finite effect for {condition}/{prompt.id}/"
                                    f"L{layer}/P{token_position}"
                                )
                            totals[key] += abs(value)
                            counts[key] += 1
                            details.write(
                                json.dumps(
                                    {
                                        "source_id": prompt.id,
                                        "language_condition": condition,
                                        "layer": layer,
                                        "token_position": token_position,
                                        "actual_position": token_position,
                                        "valid_position": True,
                                        "sequence_length": seq_len,
                                        "hook": hook_name,
                                        "patch_direction": "clean_mlp_out<-paired_corrupted_mlp_out",
                                        "clean_margin": float(clean_margins[row].cpu()),
                                        "patched_clean_margin": float(
                                            patched_margins[row].detach().cpu()
                                        ),
                                        "signed_effect_clean_minus_patched": value,
                                        "absolute_effect": abs(value),
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                        del patched_logits, patched_margins, signed
                del corrupted_cache, clean_tokens, corrupted_tokens

    expected_count = len(prompts)
    if any(count != expected_count for count in counts.values()):
        raise ValueError("incomplete per-component prompt counts")
    component_scores = {
        key: totals[key] / counts[key]
        for key in sorted(totals)
    }
    result = ComponentScores(
        method="activation_patching",
        task=task.task,
        model_name=task.model_name,
        component_scores=component_scores,
        method_params={
            "patching_type": "paired_resample_ablation",
            "patch_direction": "clean_mlp_out<-paired_corrupted_mlp_out",
            "hook": "blocks.{layer}.hook_mlp_out",
            "aggregation": "mean_prompt(abs(clean_margin-patched_clean_margin))",
            "signed_effect_file": str(details_path.relative_to(ROOT)),
            "signed_effect_definition": "clean_margin-patched_clean_margin",
            "dtype": "bfloat16",
            "device": str(next(model.parameters()).device),
            "prepend_bos": True,
            "position_alignment": "absolute_zero_based_prompt_index",
            "absolute_token_positions": absolute_positions,
            "invalid_position_rule": (
                "token_position >= prompt sequence_length contributes explicit "
                "zero with valid_position=false; denominator remains num_prompts"
            ),
            "num_prompts": len(prompts),
            "language_condition": condition,
            "selected_id_sha256": ordered_id_sha256([p.id for p in prompts]),
            "task_file": str(task_path.relative_to(ROOT)),
            "task_sha256": sha256_bytes(task_path),
            "cohort_manifest": str(
                (SOURCE_DIR / "content_language_manifest.json").relative_to(ROOT)
            ),
            "model_path": str(model_path),
            "code_commit": git_commit(),
            "run_tag": tag,
        },
    )
    result.ensure_valid(task)
    if len(result.component_scores) != len(layers) * len(absolute_positions):
        raise ValueError("score grid has missing or duplicate units")
    result.to_json(scores_path)
    return scores_path, details_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "run", "all"), default="all")
    parser.add_argument("--condition", choices=(*CONDITIONS, "all"), default="all")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--layers", default="all", help="all or comma-separated layers")
    parser.add_argument(
        "--positions", default="all", help="all or comma-separated absolute positions"
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.limit < 0 or args.batch_size <= 0:
        parser.error("--limit must be >= 0 and --batch-size must be > 0")
    if not args.model_path.is_dir():
        parser.error(f"model path not found: {args.model_path}")

    if args.phase in ("prepare", "all"):
        preflight = prepare(args.output_dir, args.model_path)
        print(
            "prepared",
            preflight["selected_count"],
            "IDs; absolute positions=",
            preflight["absolute_token_positions_by_condition"],
            "; expected scores=",
            preflight["expected_component_scores_by_condition"],
            flush=True,
        )
    if args.phase == "prepare":
        return

    preflight_path = args.output_dir / "preflight.json"
    if not preflight_path.exists():
        parser.error("preflight.json missing; run --phase prepare first")
    preflight = load_json(preflight_path)
    full_layers = list(range(26))
    layers = parse_int_selection(args.layers, full_layers, "layers")

    first_task = TaskSpec.from_json(
        args.output_dir / "task_en_selected79_absolute.json"
    )
    patcher = ActivationPatching(
        model_path=args.model_path,
        device="cuda:0",
        dtype="bfloat16",
        position_alignment="absolute",
    )
    model = patcher._load_model(first_task)
    model.eval()
    conditions = CONDITIONS if args.condition == "all" else (args.condition,)
    for condition in conditions:
        full_positions = list(
            preflight["absolute_token_positions_by_condition"][condition]
        )
        positions = parse_int_selection(args.positions, full_positions, "positions")
        scores_path, details_path = run_condition(
            condition,
            args.output_dir,
            model,
            args.model_path,
            layers,
            positions,
            args.limit,
            args.batch_size,
        )
        print("saved", scores_path, "and", details_path, flush=True)


if __name__ == "__main__":
    main()
