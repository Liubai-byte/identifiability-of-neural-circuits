"""模型加载（供三种方法复用）。

注意：这里**运行时才 import torch / transformers**，
避免没装重依赖时无法 import 本包（例如 D 只跑 make-task 时不需要 torch）。
"""
from __future__ import annotations

from typing import Any


def load_gemma2_2b(device: str | None = None, dtype: str = "bfloat16") -> tuple[Any, Any]:
    """加载 Gemma 2 2B 底模 + 分词器，返回 ``(model, tokenizer)``。

    - ``device``：不传则自动选 ``mps``（Apple Silicon）否则 ``cpu``。
    - ``dtype``：``"bfloat16"`` / ``"float16"`` / ``"float32"``；mps 上 bfloat16 报错改 ``float32``。
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

    name = "google/gemma-2-2b"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch_dtype).to(device)
    model.eval()
    return model, tokenizer


def load_model_by_name(
    model_name: str, device: str | None = None, dtype: str = "bfloat16"
) -> tuple[Any, Any]:
    """按 task.json 里的 model_name 分发到具体加载函数。"""
    if model_name == "google/gemma-2-2b":
        return load_gemma2_2b(device=device, dtype=dtype)
    raise ValueError(f"不支持的 model_name: {model_name!r}")
