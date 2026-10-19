"""方法基类：三种方法统一实现这个接口。"""
from __future__ import annotations

from abc import ABC, abstractmethod

from identifiability.contract import ComponentScores, TaskSpec


class CircuitMethod(ABC):
    """所有「找回路」方法的统一接口。

    每个实现者的唯一任务：给定 ``task``，跑自己的方法，返回填好
    ``ComponentScores`` 的结果，再调用 ``result.to_json(路径)`` 交给 D。
    """

    name: str = "base"

    @abstractmethod
    def score(self, task: TaskSpec) -> ComponentScores:
        """对 task 里的所有 prompt 跑方法，聚合出重要性评分。

        返回的 ComponentScores 必须满足：
        - ``component_scores`` 的 key 是 ``(layer, token_position)``，
          取值于 ``task.component_scope`` 的范围；
        - ``score >= 0``，越大越重要（若方法天然产出带符号的值，取绝对值上报）。
        """
        raise NotImplementedError
