"""GemmaScope transcoder 字典加载（方法一「归因图」的地基）。"""
from __future__ import annotations

from typing import Any


def load_transcoders(repo: str, layer: int | None = None) -> Any:
    """加载 transcoder 字典（sae_lens）。"""
    # TODO: 真正实现。示例（需安装 sae-lens）：
    #   from sae_lens import SAE
    #   return SAE.from_pretrained(repo, device=device)
    raise NotImplementedError("需安装 sae-lens 后实现")


def feature_to_writing_layer_map(repo: str) -> dict[int, int]:
    """返回 {feature_id: mlp_layer} 的映射，供归因图把特征聚合回写入层。"""
    # TODO: 从 transcoder 元数据里读出每个 feature 归属/写入的 MLP 层。
    raise NotImplementedError("需从 transcoder 元数据构建映射")
