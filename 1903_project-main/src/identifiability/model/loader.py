"""模型加载（供三种方法复用）。

注意：这里**运行时才 import torch / transformer_lens**，
避免评估者 D 没装重依赖时无法 import 本包。
"""
from __future__ import annotations

from typing import Any


def load_gemma2_2b(device: str | None = None) -> Any:
    """加载 Gemma 2 2B（TransformerLens 或 HF）。返回模型句柄。"""
    # TODO: 真正实现。示例（需安装 transformer-lens）：
    #   import transformer_lens
    #   return transformer_lens.HookedTransformer.from_pretrained(
    #       "gemma-2-2b", device=device, dtype="bfloat16",
    #   )
    raise NotImplementedError("需安装 torch + transformer-lens 后实现")


def load_model_by_name(model_name: str, device: str | None = None) -> Any:
    """按 task.json 里的 model_name 分发到具体加载函数。"""
    if model_name == "google/gemma-2-2b":
        return load_gemma2_2b(device=device)
    raise ValueError(f"不支持的 model_name: {model_name!r}")
