#!/usr/bin/env python3
"""把 Method C 的 token-position 归因映射到统一语义角色。"""
from __future__ import annotations

import argparse

from common import (
    DEFAULT_CONFIG,
    aggregate_semantic_rows,
    conditions_from_config,
    load_config,
    load_prompt_records,
    load_roles,
    output_root,
    semantic_prompt_rows,
    sha256_file,
    write_csv,
    write_json,
)

from identifiability.contract import TaskSpec


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Method C token 位置到语义角色对齐")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--condition", default="all")
    parser.add_argument("--tag", default="full")
    return parser.parse_args()


def align_condition(name: str, config: dict, tag: str) -> None:
    condition = conditions_from_config(config)[name]
    task = TaskSpec.from_json(condition.task_path)
    roles = load_roles(condition.roles_path)
    role_names = list(config["semantic"]["roles"])
    run_dir = output_root(config) / "runs" / name / tag
    records = load_prompt_records(run_dir)
    if not records:
        raise FileNotFoundError(f"{run_dir} 没有逐样本 IG 结果")
    task_ids = {prompt.id for prompt in task.prompts}
    unknown = sorted(set(records) - task_ids)
    if unknown:
        raise ValueError(f"{run_dir} 含不属于当前任务的逐样本结果：{unknown[:5]}")

    rows = semantic_prompt_rows(name, task, roles, records, role_names)
    aggregate = aggregate_semantic_rows(rows)
    expected = len(records) * len(task.layers) * len(role_names)
    if len(rows) != expected:
        raise RuntimeError(f"语义行数异常：{len(rows)} != {expected}")

    write_csv(
        run_dir / "prompt_semantic_attributions.csv",
        rows,
        ["condition", "pair_id", "prompt_id", "layer", "role", "signed_attribution"],
    )
    write_json(
        run_dir / "semantic_scores.json",
        {
            "schema_version": "1.0",
            "method": "integrated_gradients",
            "condition": name,
            "task_file": str(condition.task_path),
            "task_sha256": sha256_file(condition.task_path),
            "roles_file": str(condition.roles_path),
            "roles_sha256": sha256_file(condition.roles_path),
            "unit": "mlp_layer_semantic_role",
            "semantic_roles": role_names,
            "token_aggregation": config["semantic"].get("token_aggregation", "mean"),
            "prompt_aggregation": "abs(mean_signed_attribution_over_prompts)",
            "n_prompts": len(records),
            "component_scores": aggregate,
        },
    )
    print(f"[{name}] 已生成 {len(aggregate)} 个 (layer, role) 分数：{run_dir}")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    available = conditions_from_config(config)
    selected = list(available) if args.condition == "all" else [args.condition]
    for name in selected:
        if name not in available:
            raise ValueError(f"未知 condition={name!r}")
        align_condition(name, config, args.tag)


if __name__ == "__main__":
    main()
