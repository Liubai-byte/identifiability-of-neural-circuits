"""节点粒度对齐。

本项目的统一单位已由契约固定为 (MLP 层, token 位置)，所以三种方法在
「产出」阶段就已对齐，D 的评估层无需再做 feature→layer 映射。此模块保留：

1) 显式声明统一单位（从 contract import UNIT）；
2) feature → (layer, token) 的映射 helper，供方法一（归因图）内部使用；
3) 把分数对齐到完整网格、缺失补 0 的工具函数。
"""
from __future__ import annotations

from identifiability.contract import UNIT

__all__ = ["UNIT", "feature_to_writing_layer", "align_scores"]


def feature_to_writing_layer(
    feature_id: int, layer_of_feature: dict[int, int]
) -> int:
    """把一个 CLT feature 映射回它「写入」的 MLP 层。

    layer_of_feature: {feature_id: mlp_layer}，来自 transcoder 元数据。
    """
    if feature_id not in layer_of_feature:
        raise ValueError(f"feature {feature_id} 缺少写入层映射")
    return layer_of_feature[feature_id]


def align_scores(
    scores: dict[tuple[int, int], float],
    task_layers: list[int],
    task_tokens: list[int],
) -> dict[tuple[int, int], float]:
    """把分数对齐到完整 (layer, token) 网格，缺失补 0。

    这是评估前必须做的一步，保证三种方法的 key 空间完全一致
    （Jaccard / Spearman 都在同一套 key 上算）。
    """
    return {
        (layer, token): float(scores.get((layer, token), 0.0))
        for layer in task_layers
        for token in task_tokens
    }
