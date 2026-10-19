"""方法三：内部积分梯度（EAP-IG @ node 级），实现者 C。

在 (MLP 层, token 位置) 这个 node 粒度上，对内部激活做积分梯度 / EAP，
把归因幅度作为重要性分数。
"""
from __future__ import annotations

from identifiability.contract import ComponentScores, TaskSpec
from identifiability.methods.base import CircuitMethod


class IntegratedGradients(CircuitMethod):
    name = "integrated_gradients"

    def score(self, task: TaskSpec) -> ComponentScores:
        # TODO(C)：在此实现。大致步骤：
        # 1) 加载模型，对目标 logit_diff 在内部 MLP 输出上做 EAP-IG（或等价积分梯度）
        # 2) 沿基线->真输入累加梯度，聚合到 (layer, token_position) 的 node 级
        # 3) 对所有 prompt 平均，取绝对值作为 importance
        #
        # 完成后：
        #   result = ComponentScores(
        #       method=self.name, task=task.task, model_name=task.model_name,
        #       component_scores=scores,
        #       method_params={"baseline": "zero"},
        #   )
        #   result.ensure_valid(task)
        #   return result
        raise NotImplementedError("方法三（内部积分梯度）由 C 实现")
