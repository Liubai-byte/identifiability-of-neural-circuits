"""因果有效性：消融 top-k 回路，量化行为变化（D 的评估器部分）。

消融需要模型访问权限。本项目约定：D 用统一的消融流程跑；方法实现者
A/B/C 只负责产出 scores，不必自行消融（也可配合做 differing-circuit on/off）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Key = tuple[int, int]


@dataclass
class AblationResult:
    method: str
    k: int
    components: list[Key]
    baseline_accuracy: float
    ablated_accuracy: float

    @property
    def drop(self) -> float:
        """行为变化量 = 消融前准确率 - 消融后准确率（越大越关键）。"""
        return self.baseline_accuracy - self.ablated_accuracy


def accuracy_drop(baseline_accuracy: float, ablated_accuracy: float) -> float:
    return baseline_accuracy - ablated_accuracy


def load_ablation_results(path: str | Path) -> list[AblationResult]:
    """读取消融结果 JSON：{"baseline_accuracy": ..., "ablated": [{...}, ...]}。"""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    baseline = float(d["baseline_accuracy"])
    return [
        AblationResult(
            method=str(r["method"]),
            k=int(r["k"]),
            components=[(int(c[0]), int(c[1])) for c in r["components"]],
            baseline_accuracy=baseline,
            ablated_accuracy=float(r["ablated_accuracy"]),
        )
        for r in d["ablated"]
    ]


def drops_by_method(results: list[AblationResult]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for r in sorted(results, key=lambda r: (r.method, r.k)):
        out.setdefault(r.method, []).append(r.drop)
    return out


def run_ablation(model: Any, prompts: Any, components: list[Key], metric: str = "logit_diff") -> float:
    """对给定组件集合做消融，返回消融后准确率。需模型访问权限，由 D 实现。"""
    raise NotImplementedError("消融需要模型访问，由 D 在具备 torch 的环境下实现")
