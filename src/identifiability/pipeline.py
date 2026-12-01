"""编排：读三个方法的 scores.json -> 校验 -> 对齐 -> 评估 -> 写结果。"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from identifiability.alignment.granularity import align_scores
from identifiability.contract import ComponentScores, TaskSpec
from identifiability.config import load_yaml
from identifiability.eval.disagreement import (
    consensus_rows,
    disagreement_rows,
    top_k_summary,
)
from identifiability.eval.overlap import (
    pairwise_jaccard,
    pairwise_kendall,
    pairwise_spearman,
)


def run_evaluation(
    task_path: str | Path,
    scores_paths: dict[str, str | Path],
    k: int = 10,
    out_dir: str | Path = "results",
) -> dict[str, Any]:
    """读入 task.json 与三份 scores.json，输出一致性矩阵。

    scores_paths: {"attribution_graph": ..., "activation_patching": ...,
                   "integrated_gradients": ...}
    """
    spec = TaskSpec.from_json(task_path)
    errs = spec.validate()
    if errs:
        raise ValueError("TaskSpec 校验失败：\n  - " + "\n  - ".join(errs))

    named: dict[str, dict[tuple[int, int], float]] = {}
    for name, p in scores_paths.items():
        cs = ComponentScores.from_json(p)
        cs.ensure_valid(spec)
        if cs.model_name != spec.model_name:
            raise ValueError(f"{name}: model_name 不匹配（{cs.model_name} != {spec.model_name}）")
        if cs.task != spec.task:
            raise ValueError(f"{name}: task 不匹配（{cs.task} != {spec.task}）")
        # 对齐到完整 (layer, token) 网格，缺失补 0，保证三者 key 空间一致
        named[name] = align_scores(cs.component_scores, spec.layers, spec.token_positions)

    jacc = pairwise_jaccard(named, k=k)
    spear = pairwise_spearman(named)
    kend = pairwise_kendall(named)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jacc.to_json(out / "jaccard_topk.json", orient="index", indent=2, force_ascii=False)
    spear.to_json(out / "spearman.json", orient="index", indent=2, force_ascii=False)
    kend.to_json(out / "kendall.json", orient="index", indent=2, force_ascii=False)

    return {"jaccard_topk": jacc, "spearman": spear, "kendall": kend}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _project_path(value: str | Path, project_root: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (project_root / path).resolve()


def run_evaluation_config(
    config_path: str | Path,
    *,
    task_path: str | Path | None = None,
    scores_overrides: dict[str, str | Path] | None = None,
    top_k_override: int | None = None,
    out_dir_override: str | Path | None = None,
) -> dict[str, Any]:
    """Load method score paths from YAML and write multi-k evaluation outputs.

    Config paths are interpreted relative to the repository root. The YAML
    ``methods`` mapping associates method names with small per-method YAML files.
    """
    config_file = Path(config_path).expanduser().resolve()
    cfg = load_yaml(config_file)
    project_root = Path(__file__).resolve().parents[2]

    task_value = task_path or cfg.get("task_file")
    if not task_value:
        raise ValueError("配置缺少 task_file")
    task_file = _project_path(task_value, project_root)
    if not task_file.is_file():
        raise FileNotFoundError(f"Task 文件不存在：{task_file}")

    methods_cfg = cfg.get("methods")
    if not isinstance(methods_cfg, dict) or len(methods_cfg) < 2:
        raise ValueError("methods 必须是至少包含两种方法配置路径的 mapping")

    evaluation_cfg = cfg.get("evaluation", {})
    if not isinstance(evaluation_cfg, dict):
        raise ValueError("evaluation 必须是 mapping")
    missing_score_policy = evaluation_cfg.get("missing_score", "zero")
    if missing_score_policy != "zero":
        raise ValueError("目前只支持 evaluation.missing_score: zero")
    k_values = top_k_override
    if k_values is None:
        k_values = evaluation_cfg.get("top_k", [10])
    if isinstance(k_values, int):
        k_values = [k_values]
    if not isinstance(k_values, list) or not k_values:
        raise ValueError("evaluation.top_k 必须是正整数或非空正整数列表")
    try:
        k_values = [int(k) for k in k_values]
    except (TypeError, ValueError) as exc:
        raise ValueError("evaluation.top_k 只能包含整数") from exc
    if any(k <= 0 for k in k_values) or len(set(k_values)) != len(k_values):
        raise ValueError("evaluation.top_k 中的值必须为唯一正整数")

    task_spec = TaskSpec.from_json(task_file)
    task_errors = task_spec.validate()
    if task_errors:
        raise ValueError("TaskSpec 校验失败：\n  - " + "\n  - ".join(task_errors))
    grid_size = len(task_spec.layers) * len(task_spec.token_positions)
    if any(k > grid_size for k in k_values):
        raise ValueError(f"top-k 不能大于组件网格大小 {grid_size}")

    prompt_ids = [prompt.id for prompt in task_spec.prompts]
    expected_prompt_hash = hashlib.sha256("\n".join(prompt_ids).encode()).hexdigest()
    strict_prompt_hash = bool(cfg.get("strict_prompt_hash", True))
    overrides = scores_overrides or {}

    named: dict[str, dict[tuple[int, int], float]] = {}
    method_manifest: dict[str, dict[str, Any]] = {}
    method_config_files: dict[str, Path] = {}
    for name, method_config_value in methods_cfg.items():
        method_config_file = _project_path(method_config_value, project_root)
        if not method_config_file.is_file():
            raise FileNotFoundError(f"{name} 的方法配置不存在：{method_config_file}")
        method_cfg = load_yaml(method_config_file)
        configured_method = str(method_cfg.get("method", ""))
        if configured_method != name:
            raise ValueError(
                f"{method_config_file}: method={configured_method!r} 与方法名 {name!r} 不一致"
            )

        score_value = overrides.get(name, method_cfg.get("scores_file"))
        if not score_value:
            raise ValueError(f"{name} 的配置缺少 scores_file")
        score_file = _project_path(score_value, project_root)
        if not score_file.is_file():
            raise FileNotFoundError(f"{name} 的 scores 文件不存在：{score_file}")

        component_scores = ComponentScores.from_json(score_file)
        component_scores.ensure_valid(task_spec)
        if component_scores.method != name:
            raise ValueError(
                f"{name}: scores.json method={component_scores.method!r} 不匹配"
            )
        if component_scores.task != task_spec.task:
            raise ValueError(f"{name}: task 不匹配")
        if component_scores.model_name != task_spec.model_name:
            raise ValueError(f"{name}: model_name 不匹配")

        params = component_scores.method_params
        expected_metadata = method_cfg.get("expected", {})
        if not isinstance(expected_metadata, dict):
            raise ValueError(f"{method_config_file}: expected 必须是 mapping")
        for key, expected_value in expected_metadata.items():
            actual_value = params.get(key)
            if actual_value != expected_value:
                raise ValueError(
                    f"{name}: method_params.{key}={actual_value!r}，"
                    f"预期 {expected_value!r}"
                )

        actual_prompt_hash = params.get("prompt_ids_sha256")
        if strict_prompt_hash and not actual_prompt_hash:
            raise ValueError(f"{name}: 缺少 method_params.prompt_ids_sha256")
        if actual_prompt_hash and actual_prompt_hash != expected_prompt_hash:
            raise ValueError(f"{name}: prompt ID 哈希与 task_file 不匹配")

        aligned = align_scores(
            component_scores.component_scores,
            task_spec.layers,
            task_spec.token_positions,
        )
        named[name] = aligned
        method_config_files[name] = method_config_file
        method_manifest[name] = {
            "method_config": str(method_config_file),
            "scores_file": str(score_file),
            "scores_sha256": _sha256(score_file),
            "method": component_scores.method,
            "task": component_scores.task,
            "model_name": component_scores.model_name,
            "unit": component_scores.unit,
            "metric": component_scores.metric,
            "score_count": len(component_scores.component_scores),
            "missing_component_count": grid_size - len(component_scores.component_scores),
            "prompt_ids_sha256": actual_prompt_hash,
            "method_params": params,
        }

    if out_dir_override is not None:
        out_dir_value = out_dir_override
    else:
        out_dir_value = cfg.get("output_dir", "results")
    output_dir = _project_path(out_dir_value, project_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    spearman_df = pairwise_spearman(named)
    kendall_df = pairwise_kendall(named)
    spearman_df.to_json(output_dir / "spearman.json", orient="index", indent=2)
    kendall_df.to_json(output_dir / "kendall.json", orient="index", indent=2)

    jaccard_frames = {}
    disagreement_frames = []
    consensus_frames = []
    summary_frames = []
    for k in k_values:
        jaccard_df = pairwise_jaccard(named, k=k)
        jaccard_df.to_json(
            output_dir / f"jaccard_top_{k}.json", orient="index", indent=2
        )
        disagreement = disagreement_rows(named, k)
        consensus = consensus_rows(named, k)
        summary = top_k_summary(named, k)
        disagreement.to_csv(output_dir / f"disagreement_top_{k}.csv", index=False)
        consensus.to_csv(output_dir / f"consensus_top_{k}.csv", index=False)
        jaccard_frames[k] = jaccard_df
        disagreement_frames.append(disagreement)
        consensus_frames.append(consensus)
        summary_frames.append(summary)

    pd.concat(summary_frames, ignore_index=True).to_csv(
        output_dir / "top_k_summary.csv", index=False
    )

    shutil.copy2(config_file, output_dir / "config_used.yaml")
    config_snapshot_dir = output_dir / "method_configs"
    config_snapshot_dir.mkdir(exist_ok=True)
    for name, source in method_config_files.items():
        shutil.copy2(source, config_snapshot_dir / f"{name}.yaml")

    manifest = {
        "config_file": str(config_file),
        "task_file": str(task_file),
        "task_sha256": _sha256(task_file),
        "task": task_spec.task,
        "model_name": task_spec.model_name,
        "metric": task_spec.metric,
        "layers": task_spec.layers,
        "token_positions": task_spec.token_positions,
        "num_prompts": len(task_spec.prompts),
        "prompt_ids_sha256": expected_prompt_hash,
        "top_k": k_values,
        "missing_score_policy": missing_score_policy,
        "methods": method_manifest,
        "cli_overrides": {
            "task_file": str(task_path) if task_path else None,
            "scores_files": {k: str(v) for k, v in overrides.items()},
            "top_k": top_k_override,
            "output_dir": str(out_dir_override) if out_dir_override else None,
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    return {
        "jaccard_topk": jaccard_frames,
        "spearman": spearman_df,
        "kendall": kendall_df,
        "output_dir": output_dir,
        "disagreement": disagreement_frames,
        "consensus": consensus_frames,
    }
