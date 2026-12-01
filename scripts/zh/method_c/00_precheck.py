#!/usr/bin/env python3
"""Method C 跨语言任务结构预检，不运行 IG。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import (
    DEFAULT_CONFIG,
    build_pair_manifest,
    conditions_from_config,
    load_config,
    load_roles,
    output_root,
    pair_id,
    prompt_ids_sha256,
    sha256_file,
    write_json,
)

from identifiability.contract import TaskSpec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="检查 Method C 中英文任务和角色映射")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--check-tokenizer",
        action="store_true",
        help="加载本地 tokenizer，额外检查长度和答案单 token 约束",
    )
    return parser.parse_args()


def _tokenizer_checks(task: TaskSpec, model_path: Path) -> list[str]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    errors: list[str] = []
    for prompt in task.prompts:
        clean = tokenizer(prompt.clean, add_special_tokens=True).input_ids
        corrupted = tokenizer(prompt.corrupted, add_special_tokens=True).input_ids
        if len(clean) != len(corrupted):
            errors.append(
                f"{prompt.id}: clean/corrupted 长度不同：{len(clean)} != {len(corrupted)}"
            )
        if prompt.answer_position != len(clean) - 1:
            errors.append(
                f"{prompt.id}: answer_position={prompt.answer_position}，"
                f"但末位位置={len(clean) - 1}"
            )
        for field, text in (
            ("answer_token", prompt.answer_token),
            ("incorrect_answer_token", prompt.incorrect_answer_token),
        ):
            ids = tokenizer(text, add_special_tokens=False).input_ids
            if len(ids) != 1:
                errors.append(f"{prompt.id}: {field}={text!r} 不是单 token：{ids}")
    return errors


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    conditions = conditions_from_config(config)
    role_names = list(config.get("semantic", {}).get("roles", []))
    if not role_names:
        raise ValueError("配置 semantic.roles 为空")

    tasks: dict[str, TaskSpec] = {}
    summaries: dict[str, dict] = {}
    all_errors: list[str] = []
    model_names: set[str] = set()

    for name, condition in conditions.items():
        task = TaskSpec.from_json(condition.task_path)
        tasks[name] = task
        model_names.add(task.model_name)
        errors = task.validate()
        roles = load_roles(condition.roles_path)
        prompt_ids = {prompt.id for prompt in task.prompts}
        role_ids = set(roles)
        if prompt_ids != role_ids:
            errors.append(
                f"task/roles ID 不一致：task_only={sorted(prompt_ids-role_ids)[:5]}, "
                f"roles_only={sorted(role_ids-prompt_ids)[:5]}"
            )

        prompt_by_id = {prompt.id: prompt for prompt in task.prompts}
        for prompt_id in sorted(prompt_ids & role_ids):
            prompt = prompt_by_id[prompt_id]
            try:
                pair_id(prompt.id)
            except ValueError as exc:
                errors.append(str(exc))
            mapping = roles[prompt_id]
            for role in role_names:
                positions = (
                    [prompt.answer_position]
                    if role == "end"
                    else [int(p) for p in mapping.get(role, [])]
                )
                if not positions:
                    errors.append(f"{prompt_id}: 角色 {role} 没有位置")
                invalid = [p for p in positions if p not in task.token_positions]
                if invalid:
                    errors.append(f"{prompt_id}: 角色 {role} 位置越界：{invalid}")

        if args.check_tokenizer:
            model_path = Path(config.get("model_path", "models/gemma-2-2b"))
            if not model_path.is_absolute():
                model_path = Path(__file__).resolve().parents[3] / model_path
            errors.extend(_tokenizer_checks(task, model_path))

        summaries[name] = {
            "task_file": str(condition.task_path),
            "roles_file": str(condition.roles_path),
            "task_sha256": sha256_file(condition.task_path),
            "roles_sha256": sha256_file(condition.roles_path),
            "prompt_ids_sha256": prompt_ids_sha256(task.prompts),
            "n_prompts": len(task.prompts),
            "n_layers": len(task.layers),
            "n_token_positions": len(task.token_positions),
            "token_position_range": [min(task.token_positions), max(task.token_positions)],
            "errors": errors,
        }
        all_errors.extend(f"{name}: {error}" for error in errors)

    if len(model_names) != 1:
        all_errors.append(f"三个条件的 model_name 不一致：{sorted(model_names)}")
    configured_model = config.get("model_name")
    if configured_model and model_names != {configured_model}:
        all_errors.append(
            f"task model_name={sorted(model_names)} 与配置 {configured_model!r} 不一致"
        )

    try:
        pairs = build_pair_manifest(tasks)
    except ValueError as exc:
        pairs = []
        all_errors.append(str(exc))

    manifest = {
        "schema_version": "1.0",
        "config": str(config["_config_path"]),
        "model_name": next(iter(model_names), None),
        "semantic_roles": role_names,
        "conditions": summaries,
        "n_pairs": len(pairs),
        "pairs": pairs,
        "status": "ok" if not all_errors else "failed",
        "errors": all_errors,
    }
    destination = output_root(config) / "manifest.json"
    write_json(destination, manifest)

    print(json.dumps({"status": manifest["status"], "n_pairs": len(pairs)}, ensure_ascii=False))
    print(f"已写入 {destination}")
    if all_errors:
        raise SystemExit("预检失败：\n  - " + "\n  - ".join(all_errors[:30]))


if __name__ == "__main__":
    main()
