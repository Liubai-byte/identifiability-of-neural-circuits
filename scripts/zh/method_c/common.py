"""Method C 跨语言实验的路径、配对、序列化与语义对齐公共函数。"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from identifiability.contract import PromptPair, TaskSpec  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "crosslingual_ig.yaml"
PAIR_RE = re.compile(r"(\d+)$")


@dataclass(frozen=True)
class ConditionSpec:
    name: str
    task_path: Path
    roles_path: Path


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config_path = _resolve(path)
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"配置顶层必须是 mapping：{config_path}")
    data["_config_path"] = str(config_path)
    return data


def conditions_from_config(config: Mapping[str, Any]) -> dict[str, ConditionSpec]:
    raw = config.get("conditions", {})
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("配置缺少 conditions")
    return {
        str(name): ConditionSpec(
            name=str(name),
            task_path=_resolve(values["task"]),
            roles_path=_resolve(values["roles"]),
        )
        for name, values in raw.items()
    }


def output_root(config: Mapping[str, Any]) -> Path:
    return _resolve(config.get("output_root", "artifacts/crosslingual/method_c"))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prompt_ids_sha256(prompts: Sequence[PromptPair]) -> str:
    return hashlib.sha256(
        "\n".join(prompt.id for prompt in prompts).encode("utf-8")
    ).hexdigest()


def prompt_sha256(prompt: PromptPair) -> str:
    payload = json.dumps(
        prompt.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pair_id(prompt_id: str) -> str:
    match = PAIR_RE.search(prompt_id)
    if not match:
        raise ValueError(f"prompt id 没有数字后缀，无法跨语言配对：{prompt_id!r}")
    return f"pair_{int(match.group(1)):04d}"


def build_pair_manifest(
    tasks: Mapping[str, TaskSpec],
) -> list[dict[str, str]]:
    """按数字后缀建立显式跨语言配对，并要求三组 pair 集合完全一致。"""
    by_condition: dict[str, dict[str, str]] = {}
    for condition, task in tasks.items():
        mapping: dict[str, str] = {}
        for prompt in task.prompts:
            pid = pair_id(prompt.id)
            if pid in mapping:
                raise ValueError(f"{condition} 中存在重复 pair id：{pid}")
            mapping[pid] = prompt.id
        by_condition[condition] = mapping

    condition_names = sorted(by_condition)
    reference = set(by_condition[condition_names[0]])
    for condition in condition_names[1:]:
        current = set(by_condition[condition])
        if current != reference:
            missing = sorted(reference - current)[:5]
            extra = sorted(current - reference)[:5]
            raise ValueError(
                f"{condition} 的配对集合不一致；missing={missing}, extra={extra}"
            )
    return [
        {"pair_id": pid, **{c: by_condition[c][pid] for c in condition_names}}
        for pid in sorted(reference)
    ]


def load_roles(path: str | Path) -> dict[str, dict[str, list[int]]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        str(prompt_id): {
            str(role): [int(position) for position in positions]
            for role, positions in role_map.items()
        }
        for prompt_id, role_map in raw.items()
    }


def role_positions_for_prompt(
    prompt: PromptPair,
    role_map: Mapping[str, Sequence[int]],
    role_names: Sequence[str],
) -> dict[str, list[int]]:
    positions = {
        role: [int(p) for p in role_map.get(role, [])]
        for role in role_names
        if role != "end"
    }
    if "end" in role_names:
        positions["end"] = [int(prompt.answer_position)]
    return positions


def attribution_records(
    prompt_id: str,
    pair: str,
    scores: Mapping[tuple[int, int], float],
) -> dict[str, Any]:
    return {
        "prompt_id": prompt_id,
        "pair_id": pair,
        "component_scores": [
            {
                "layer": layer,
                "token_position": position,
                "signed_attribution": float(value),
            }
            for (layer, position), value in sorted(scores.items())
        ],
    }


def parse_attribution_record(record: Mapping[str, Any]) -> dict[tuple[int, int], float]:
    scores: dict[tuple[int, int], float] = {}
    for item in record["component_scores"]:
        key = (int(item["layer"]), int(item["token_position"]))
        if key in scores:
            raise ValueError(f"逐样本归因含重复组件：{key}")
        value = float(item["signed_attribution"])
        if not math.isfinite(value):
            raise ValueError(f"逐样本归因不是有限值：{key} -> {value}")
        scores[key] = value
    return scores


def load_prompt_records(run_dir: str | Path) -> dict[str, dict[str, Any]]:
    prompt_dir = Path(run_dir) / "prompt_attributions"
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(prompt_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        prompt_id = str(record["prompt_id"])
        if prompt_id in records:
            raise ValueError(f"重复逐样本结果：{prompt_id}")
        records[prompt_id] = record
    return records


def write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def write_csv(path: str | Path, rows: Iterable[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def semantic_prompt_rows(
    condition: str,
    task: TaskSpec,
    roles: Mapping[str, Mapping[str, Sequence[int]]],
    prompt_records: Mapping[str, Mapping[str, Any]],
    role_names: Sequence[str],
) -> list[dict[str, Any]]:
    """逐样本把 (layer, token position) 带符号归因映射到语义角色。"""
    rows: list[dict[str, Any]] = []
    for prompt in task.prompts:
        if prompt.id not in prompt_records:
            continue
        if prompt.id not in roles:
            raise ValueError(f"{condition} 缺少角色映射：{prompt.id}")
        scores = parse_attribution_record(prompt_records[prompt.id])
        role_positions = role_positions_for_prompt(prompt, roles[prompt.id], role_names)
        for layer in task.layers:
            for role in role_names:
                positions = role_positions.get(role, [])
                if not positions:
                    raise ValueError(f"{condition}/{prompt.id} 的角色 {role} 没有 token 位置")
                missing = [
                    position
                    for position in positions
                    if (layer, position) not in scores
                ]
                if missing:
                    raise ValueError(
                        f"{condition}/{prompt.id} 在 layer={layer} 缺少角色 {role} "
                        f"对应的归因位置：{missing}"
                    )
                values = [scores[(layer, position)] for position in positions]
                rows.append(
                    {
                        "condition": condition,
                        "pair_id": pair_id(prompt.id),
                        "prompt_id": prompt.id,
                        "layer": layer,
                        "role": role,
                        "signed_attribution": mean(values),
                    }
                )
    return rows


def aggregate_semantic_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str], list[float]] = {}
    for row in rows:
        key = (int(row["layer"]), str(row["role"]))
        grouped.setdefault(key, []).append(float(row["signed_attribution"]))
    return [
        {
            "layer": layer,
            "role": role,
            "signed_mean": mean(values),
            "score": abs(mean(values)),
            "n_prompts": len(values),
        }
        for (layer, role), values in sorted(grouped.items())
    ]


def semantic_score_map(data: Mapping[str, Any]) -> dict[tuple[int, str], float]:
    return {
        (int(row["layer"]), str(row["role"])): float(row["score"])
        for row in data["component_scores"]
    }


def semantic_signed_map(data: Mapping[str, Any]) -> dict[tuple[int, str], float]:
    return {
        (int(row["layer"]), str(row["role"])): float(row["signed_mean"])
        for row in data["component_scores"]
    }
