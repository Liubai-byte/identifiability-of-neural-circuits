"""方法二：激活修补（Activation patching），实现者 B。

用 TransformerLens 对 (MLP 层, token 位置) 做组件干预，
把实测干预效应（logit_diff 变化量）作为重要性分数。
"""
from __future__ import annotations

from identifiability.contract import ComponentScores, TaskSpec
from identifiability.methods.base import CircuitMethod


class ActivationPatching(CircuitMethod):
    name = "activation_patching"

    def score(self, task: TaskSpec) -> ComponentScores:
        # TODO(B)：在此实现。大致步骤：
        # 1) 用 TransformerLens 加载模型，跑 clean 与 corrupted，缓存激活
        # 2) 逐 (layer, token_position) 把该处 MLP 输出换成 corrupted 的，测 logit_diff 变化
        # 3) 对所有 prompt 平均，变化量（取绝对值）即为 importance
        #
        # 完成后：
        #   result = ComponentScores(
        #       method=self.name, task=task.task, model_name=task.model_name,
        #       component_scores=scores,
        #       method_params={"patching_type": "resample_ablation"},
        #   )
        #   result.ensure_valid(task)
        #   return result
        raise NotImplementedError("方法二（激活修补）由 B 实现")
