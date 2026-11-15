"""方法一：归因图（Attribution graphs），实现者 A。

用 circuit-tracer + 预训练 transcoder 生成归因图，
把 CLT feature 的贡献聚合/映射回「写入它的 MLP 层 × token 位置」。
"""
from __future__ import annotations

from identifiability.contract import ComponentScores, TaskSpec
from identifiability.methods.base import CircuitMethod


class AttributionGraph(CircuitMethod):
    name = "attribution_graph"

    def score(self, task: TaskSpec) -> ComponentScores:
        # TODO(A)：在此实现。大致步骤：
        # 1) 加载模型与 transcoder（identifiability/model/loader.py、transcoders.py）
        # 2) 对 task.prompts 里每个 (clean, corrupted) 对，用 circuit-tracer 生成归因图
        # 3) 把每个 CLT feature 的贡献，映射回它「写入」的 MLP 层，并按 token 位置聚合
        # 4) 对所有 prompt 取平均，得到 (layer, token_position) -> importance
        #
        # 完成后：
        #   result = ComponentScores(
        #       method=self.name, task=task.task, model_name=task.model_name,
        #       component_scores=scores,
        #       method_params={"replacement_model_error": ..., "transcoders": task.transcoders},
        #   )
        #   result.ensure_valid(task)
        #   return result
        raise NotImplementedError("方法一（归因图）由 A 实现")
