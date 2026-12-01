"""协作接口契约 —— 方法实现者(A/B/C) 与 评估者(D) 之间的唯一数据交换格式。

这里是单一事实来源（single source of truth）：
- ``TaskSpec`` / ``PromptPair`` ：D 生成、发给 A/B/C 的 **输入**（task.json）。
- ``ComponentScores``        ：A/B/C 生成、交回给 D 的 **输出**（scores.json）。

所有 JSON 读写与字段校验都集中在此。四人只需安装本包后：

    from identifiability.contract import TaskSpec, PromptPair, ComponentScores

详细字段说明见仓库根目录 ``CONTRACT.md``。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0"
UNIT = "mlp_layer_token"  # 统一单位：MLP 层 × token 位置
DEFAULT_METRIC = "logit_diff"

VALID_METHODS = {
    "attribution_graph",
    "activation_patching",
    "integrated_gradients",
}
VALID_TASKS = {"ioi", "fact_recall"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --------------------------------------------------------------------------- #
# 输入：PromptPair / TaskSpec
# --------------------------------------------------------------------------- #
@dataclass
class PromptPair:
    """一对 clean / corrupted prompt。三种方法各自内部计算，格式必须一致。"""

    id: str
    clean: str
    corrupted: str
    answer_token: str            # 正确下一个 token（含前导空格，如 " Mary"）
    incorrect_answer_token: str  # 用于 logit_diff 的「错误答案」token
    answer_position: int         # 读 logit 的 token 位置（0 基，通常 = clean 的末位）

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "clean": self.clean,
            "corrupted": self.corrupted,
            "answer_token": self.answer_token,
            "incorrect_answer_token": self.incorrect_answer_token,
            "answer_position": self.answer_position,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PromptPair":
        return cls(
            id=str(d["id"]),
            clean=str(d["clean"]),
            corrupted=str(d["corrupted"]),
            answer_token=str(d["answer_token"]),
            incorrect_answer_token=str(d["incorrect_answer_token"]),
            answer_position=int(d["answer_position"]),
        )


@dataclass
class TaskSpec:
    """D 生成、发给 A/B/C 的任务输入文件（task.json）。"""

    task: str
    model_name: str
    layers: list[int]
    token_positions: list[int]
    prompts: list[PromptPair]
    transcoders: str | None = None
    metric: str = DEFAULT_METRIC
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task": self.task,
            "model_name": self.model_name,
            "transcoders": self.transcoders,
            "metric": self.metric,
            "component_scope": {
                "unit": UNIT,
                "layers": list(self.layers),
                "token_positions": list(self.token_positions),
            },
            "prompts": [p.to_dict() for p in self.prompts],
        }

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TaskSpec":
        scope = d.get("component_scope", {})
        if scope.get("unit", UNIT) != UNIT:
            raise ValueError(
                f"component_scope.unit 必须是 {UNIT!r}，收到 {scope.get('unit')!r}"
            )
        return cls(
            task=str(d["task"]),
            model_name=str(d["model_name"]),
            layers=[int(x) for x in scope["layers"]],
            token_positions=[int(x) for x in scope["token_positions"]],
            prompts=[PromptPair.from_dict(p) for p in d["prompts"]],
            transcoders=d.get("transcoders"),
            metric=str(d.get("metric", DEFAULT_METRIC)),
            schema_version=str(d.get("schema_version", SCHEMA_VERSION)),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "TaskSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def validate(self) -> list[str]:
        errs: list[str] = []
        if self.task not in VALID_TASKS:
            errs.append(f"task {self.task!r} 不在 {sorted(VALID_TASKS)} 中")
        if not self.layers:
            errs.append("component_scope.layers 为空")
        if not self.token_positions:
            errs.append("component_scope.token_positions 为空")
        if not self.prompts:
            errs.append("prompts 为空")
        for p in self.prompts:
            if p.answer_position not in self.token_positions:
                errs.append(
                    f"prompt {p.id} 的 answer_position={p.answer_position} 不在 token_positions 中"
                )
        return errs


# --------------------------------------------------------------------------- #
# 输出：ComponentScores
# --------------------------------------------------------------------------- #
@dataclass
class ComponentScores:
    """A/B/C 交回给 D 的评分结果（scores.json）。

    ``component_scores`` 的 key 是 ``(layer, token_position)``，
    value 是 **重要性分数**（>= 0，越大越重要）。三种方法统一用这个单位。
    缺失的 ``(layer, token_position)`` 视为重要性 0（评估层会自动补 0）。
    """

    method: str
    task: str
    model_name: str
    component_scores: dict[tuple[int, int], float]
    method_params: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_now)
    unit: str = UNIT
    metric: str = DEFAULT_METRIC
    schema_version: str = SCHEMA_VERSION

    # ---- 序列化 ---- #
    def to_records(self) -> list[dict[str, Any]]:
        return [
            {"layer": layer, "token_position": token_position, "score": score}
            for (layer, token_position), score in sorted(self.component_scores.items())
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "method": self.method,
            "task": self.task,
            "model_name": self.model_name,
            "unit": self.unit,
            "metric": self.metric,
            "created_at": self.created_at,
            "method_params": self.method_params,
            "component_scores": self.to_records(),
        }

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def from_records(
        cls,
        method: str,
        task: str,
        model_name: str,
        records: list[dict[str, Any]],
        **kw: Any,
    ) -> "ComponentScores":
        scores: dict[tuple[int, int], float] = {}
        for r in records:
            key = (int(r["layer"]), int(r["token_position"]))
            if key in scores:
                raise ValueError(f"重复的 (layer, token_position) = {key}")
            scores[key] = float(r["score"])
        return cls(
            method=method, task=task, model_name=model_name,
            component_scores=scores, **kw,
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ComponentScores":
        return cls.from_records(
            method=str(d["method"]),
            task=str(d["task"]),
            model_name=str(d["model_name"]),
            records=d["component_scores"],
            method_params=dict(d.get("method_params", {})),
            created_at=str(d.get("created_at", _now())),
            unit=str(d.get("unit", UNIT)),
            metric=str(d.get("metric", DEFAULT_METRIC)),
            schema_version=str(d.get("schema_version", SCHEMA_VERSION)),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "ComponentScores":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ---- 计算 / 校验 ---- #
    def top_k(self, k: int) -> set[tuple[int, int]]:
        ordered = sorted(
            self.component_scores.items(),
            key=lambda kv: (-kv[1], kv[0][0], kv[0][1]),
        )
        return {key for key, _ in ordered[:k]}

    def validate(self, spec: TaskSpec | None = None) -> list[str]:
        errs: list[str] = []
        if self.method not in VALID_METHODS:
            errs.append(f"method {self.method!r} 不在 {sorted(VALID_METHODS)} 中")
        if self.unit != UNIT:
            errs.append(f"unit 必须是 {UNIT!r}，收到 {self.unit!r}")
        if self.metric != DEFAULT_METRIC:
            errs.append(f"metric 必须是 {DEFAULT_METRIC!r}，收到 {self.metric!r}")
        if not self.component_scores:
            errs.append("component_scores 为空")
        position_alignment = self.method_params.get("position_alignment")
        if position_alignment is not None and "absolute" not in str(
            position_alignment
        ).lower():
            errs.append(
                "CONTRACT.md 规定 token_position 是 prompt 中从零开始的绝对位置；"
                f"收到 position_alignment={position_alignment!r}"
            )
        for (layer, token_position), score in self.component_scores.items():
            if not math.isfinite(score):
                errs.append(f"score 非有限值：({layer},{token_position}) -> {score}")
            if score < 0:
                errs.append(f"score 必须 >= 0：({layer},{token_position}) -> {score}")
            if spec is not None:
                if layer not in spec.layers:
                    errs.append(f"layer {layer} 不在 task 的 component_scope.layers 中")
                if token_position not in spec.token_positions:
                    errs.append(
                        f"token_position {token_position} 不在 task 的 component_scope.token_positions 中"
                    )
        return errs

    def ensure_valid(self, spec: TaskSpec | None = None) -> None:
        errs = self.validate(spec)
        if errs:
            raise ValueError("ComponentScores 校验失败：\n  - " + "\n  - ".join(errs))
