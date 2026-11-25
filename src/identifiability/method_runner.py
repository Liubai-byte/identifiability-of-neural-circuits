"""Run one supported discovery method from a YAML configuration."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from identifiability.config import load_yaml
from identifiability.contract import ComponentScores, TaskSpec


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_METHODS = {"activation_patching", "integrated_gradients"}


def _resolve_path(value: str | Path, *, base: Path = PROJECT_ROOT) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prompt_ids_sha256(task: TaskSpec) -> str:
    ids = "\n".join(prompt.id for prompt in task.prompts)
    return hashlib.sha256(ids.encode()).hexdigest()


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip()).strip("_-")
    return (slug or "run")[:60]


def _method_instance(method: str, params: dict[str, Any]):
    if method == "activation_patching":
        from identifiability.methods.activation_patching import ActivationPatching

        return ActivationPatching(**params)
    if method == "integrated_gradients":
        from identifiability.methods.integrated_gradients import IntegratedGradients

        return IntegratedGradients(**params)
    raise ValueError(
        f"单方法 runner 暂不支持 {method!r}；支持：{sorted(SUPPORTED_METHODS)}"
    )


def _reserve_run_dir(output_root: Path, run_name: str, method: str, started: datetime) -> tuple[Path, str]:
    stamp = started.astimezone(timezone.utc).strftime("%Y%m%dT%H%MZ")
    stem = f"{_slug(run_name)}_{method}_{stamp}"
    output_root.mkdir(parents=True, exist_ok=True)
    suffix = 1
    while True:
        run_id = stem if suffix == 1 else f"{stem}_{suffix:02d}"
        run_dir = output_root / run_id
        try:
            run_dir.mkdir()
            return run_dir, run_id
        except FileExistsError:
            suffix += 1


def run_method_config(config_path: str | Path) -> dict[str, Any]:
    """Run a method on one TaskSpec and save unique scores/manifest outputs.

    All relative paths in the run YAML are resolved from the repository root.
    The output directory name uses a UTC minute timestamp. If the same method
    and run name already exist for that minute, an incrementing suffix is used.
    """
    config_file = Path(config_path).expanduser().resolve()
    cfg = load_yaml(config_file)

    method = str(cfg.get("method", ""))
    if method not in SUPPORTED_METHODS:
        raise ValueError(
            f"method 必须是 {sorted(SUPPORTED_METHODS)} 之一；收到 {method!r}"
        )
    run_name = str(cfg.get("run_name", "")).strip()
    if not run_name:
        raise ValueError("配置缺少 run_name")
    task_value = cfg.get("task_file")
    if not task_value:
        raise ValueError("配置缺少 task_file")
    task_file = _resolve_path(task_value)
    if not task_file.is_file():
        raise FileNotFoundError(f"Task 文件不存在：{task_file}")

    params = cfg.get("params", {})
    if not isinstance(params, dict):
        raise ValueError("params 必须是 mapping")
    params = dict(params)
    if params.get("model_path") is not None:
        params["model_path"] = str(_resolve_path(params["model_path"]))

    output_root_value = cfg.get("output_root", "results/method_runs")
    output_root = _resolve_path(output_root_value)
    task = TaskSpec.from_json(task_file)
    errors = task.validate()
    if errors:
        raise ValueError("TaskSpec 校验失败：\n  - " + "\n  - ".join(errors))

    started = datetime.now(timezone.utc)
    start_monotonic = time.monotonic()
    method_impl = _method_instance(method, params)
    result = method_impl.score(task)
    result.ensure_valid(task)
    if result.method != method:
        raise ValueError(f"方法返回 method={result.method!r}，配置要求 {method!r}")
    if result.task != task.task or result.model_name != task.model_name:
        raise ValueError("方法结果中的 task/model_name 与输入 TaskSpec 不一致")

    finished = datetime.now(timezone.utc)
    duration_seconds = time.monotonic() - start_monotonic
    run_dir, run_id = _reserve_run_dir(output_root, run_name, method, started)
    task_hash = _sha256(task_file)
    config_hash = _sha256(config_file)
    prompt_hash = _prompt_ids_sha256(task)

    result.method_params.update({
        "run_name": run_name,
        "run_id": run_id,
        "task_file": str(task_file),
        "task_sha256": task_hash,
        "prompt_ids_sha256": prompt_hash,
        "config_sha256": config_hash,
    })
    scores_path = run_dir / f"scores_{run_id}.json"
    result.to_json(scores_path)
    shutil.copy2(config_file, run_dir / "config_used.yaml")

    manifest = {
        "run_id": run_id,
        "method": method,
        "run_name": run_name,
        "started_at": started.isoformat(),
        "finished_at": finished.isoformat(),
        "duration_seconds": duration_seconds,
        "config_file": str(config_file),
        "config_sha256": config_hash,
        "task_file": str(task_file),
        "task_sha256": task_hash,
        "task": task.task,
        "model_name": task.model_name,
        "metric": task.metric,
        "num_prompts": len(task.prompts),
        "prompt_ids_sha256": prompt_hash,
        "component_count": len(result.component_scores),
        "method_params": result.method_params,
        "scores_file": str(scores_path),
        "scores_sha256": _sha256(scores_path),
    }
    manifest_path = run_dir / f"run_manifest_{run_id}.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "run_id": run_id,
        "run_dir": run_dir,
        "scores_file": scores_path,
        "manifest_file": manifest_path,
        "component_count": len(result.component_scores),
    }
