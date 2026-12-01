#!/usr/bin/env python3
"""逐 prompt 运行 Method C Internal IG，支持断点续跑。"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from common import (
    DEFAULT_CONFIG,
    attribution_records,
    conditions_from_config,
    load_config,
    load_prompt_records,
    output_root,
    pair_id,
    prompt_sha256,
    prompt_ids_sha256,
    sha256_file,
    write_json,
)

from identifiability.contract import TaskSpec
from identifiability.methods.integrated_gradients import IntegratedGradients


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 Method C 跨语言 Internal IG")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--condition", default="all", help="en / zh / zh_enname / all"
    )
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条")
    parser.add_argument("--tag", default="full", help="输出标签，如 smoke/full")
    parser.add_argument("--n-steps", type=int, default=None, help="覆盖配置的积分步数")
    parser.add_argument("--device", default=None, help="覆盖配置设备")
    parser.add_argument("--no-resume", action="store_true", help="发现已有结果时停止")
    return parser.parse_args()


def _selected_task(task: TaskSpec, limit: int | None) -> TaskSpec:
    prompts = task.prompts if limit is None else task.prompts[:limit]
    return TaskSpec(
        task=task.task,
        model_name=task.model_name,
        layers=task.layers,
        token_positions=task.token_positions,
        prompts=list(prompts),
        transcoders=task.transcoders,
        metric=task.metric,
        schema_version=task.schema_version,
    )


def _git_state() -> dict[str, object]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=Path(__file__).resolve().parents[3],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"code_commit": commit, "code_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"code_commit": None, "code_dirty": None}


def run_condition(name: str, config: dict, args: argparse.Namespace) -> None:
    condition = conditions_from_config(config)[name]
    full_task = TaskSpec.from_json(condition.task_path)
    task = _selected_task(full_task, args.limit)
    task_hash = sha256_file(condition.task_path)
    git_state = _git_state()
    errors = task.validate()
    if errors:
        raise ValueError("TaskSpec 校验失败：\n  - " + "\n  - ".join(errors))

    ig_config = dict(config.get("ig", {}))
    n_steps = args.n_steps or int(ig_config.get("n_steps", 30))
    device = args.device if args.device is not None else ig_config.get("device")
    model_path = Path(config.get("model_path", "models/gemma-2-2b"))
    if not model_path.is_absolute():
        model_path = Path(__file__).resolve().parents[3] / model_path

    run_dir = output_root(config) / "runs" / name / args.tag
    prompt_dir = run_dir / "prompt_attributions"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    existing = load_prompt_records(run_dir)
    selected_by_id = {prompt.id: prompt for prompt in task.prompts}
    selected_existing = set(existing) & set(selected_by_id)
    if selected_existing and args.no_resume:
        raise FileExistsError(f"{run_dir} 已有 {len(existing)} 条结果")

    for prompt_id in sorted(selected_existing):
        record = existing[prompt_id]
        expected = {
            "task_sha256": task_hash,
            "prompt_sha256": prompt_sha256(selected_by_id[prompt_id]),
            "n_steps": n_steps,
            "baseline": str(ig_config.get("baseline", "corrupted")),
            "dtype": str(ig_config.get("dtype", "bfloat16")),
            "position_alignment": str(
                ig_config.get("position_alignment", "absolute")
            ),
        }
        mismatches = {
            key: (record.get(key), value)
            for key, value in expected.items()
            if record.get(key) != value
        }
        if mismatches:
            raise ValueError(
                f"{prompt_id} 的断点结果与本次配置不兼容：{mismatches}；"
                "请换一个 --tag，或确认后移走旧结果"
            )

    method = IntegratedGradients(
        n_steps=n_steps,
        baseline=str(ig_config.get("baseline", "corrupted")),
        device=device,
        dtype=str(ig_config.get("dtype", "bfloat16")),
        position_alignment=str(ig_config.get("position_alignment", "absolute")),
        model_path=str(model_path),
    )

    run_started = time.time()
    for index, prompt in enumerate(task.prompts, start=1):
        destination = prompt_dir / f"{prompt.id}.json"
        if prompt.id in existing:
            print(f"[{name}] {index}/{len(task.prompts)} 跳过已完成 {prompt.id}")
            continue
        started = time.time()
        scores = method.attribution_for_prompt(task, prompt)
        record = attribution_records(prompt.id, pair_id(prompt.id), scores)
        record.update(
            {
                "condition": name,
                "task_sha256": task_hash,
                "prompt_sha256": prompt_sha256(prompt),
                "n_steps": n_steps,
                "baseline": method.baseline,
                "dtype": method.dtype,
                "position_alignment": method.position_alignment,
                "wall_seconds": round(time.time() - started, 3),
            }
        )
        write_json(destination, record)
        print(
            f"[{name}] {index}/{len(task.prompts)} 完成 {prompt.id} "
            f"({record['wall_seconds']:.1f}s)"
        )

    records = load_prompt_records(run_dir)
    selected_ids = {prompt.id for prompt in task.prompts}
    records = {prompt_id: record for prompt_id, record in records.items() if prompt_id in selected_ids}
    missing = sorted(selected_ids - set(records))
    if missing:
        raise RuntimeError(f"{name} 仍缺少逐样本结果：{missing[:10]}")

    prompt_attributions = {
        prompt_id: {
            (int(item["layer"]), int(item["token_position"])): float(
                item["signed_attribution"]
            )
            for item in record["component_scores"]
        }
        for prompt_id, record in records.items()
    }
    result = method.aggregate_prompt_attributions(
        task,
        prompt_attributions,
        extra_method_params={
            "language_condition": name,
            "split": args.tag,
            "split_seed": int(config.get("task_generation", {}).get("seed", 0)),
            "task_file": str(condition.task_path),
            "task_sha256": task_hash,
            "prompt_ids_sha256": prompt_ids_sha256(task.prompts),
            "model_path": str(model_path),
            "hook": "mlp_output",
            "run_tag": args.tag,
            **git_state,
        },
    )
    result.ensure_valid(task)
    result.to_json(run_dir / "scores_integrated_gradients.json")

    with (run_dir / "prompt_attributions.jsonl").open("w", encoding="utf-8") as stream:
        for prompt in task.prompts:
            stream.write(json.dumps(records[prompt.id], ensure_ascii=False) + "\n")

    run_meta = {
        "condition": name,
        "status": "complete",
        "task": str(condition.task_path),
        "task_sha256": task_hash,
        "n_prompts": len(task.prompts),
        "n_steps": n_steps,
        "baseline": method.baseline,
        "dtype": method.dtype,
        "device": device,
        "position_alignment": method.position_alignment,
        "hook": "mlp_output",
        **git_state,
        "wall_seconds_this_invocation": round(time.time() - run_started, 3),
        "python": sys.version,
    }
    write_json(run_dir / "run_meta.json", run_meta)
    print(f"[{name}] 正式分数已写入 {run_dir / 'scores_integrated_gradients.json'}")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    available = conditions_from_config(config)
    selected = list(available) if args.condition == "all" else [args.condition]
    unknown = sorted(set(selected) - set(available))
    if unknown:
        raise ValueError(f"未知 condition：{unknown}；可选 {sorted(available)}")
    for name in selected:
        run_condition(name, config, args)


if __name__ == "__main__":
    main()
