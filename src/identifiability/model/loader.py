"""模型加载（供三种方法复用）。

注意：这里**运行时才 import torch / transformers**，
避免没装重依赖时无法 import 本包（例如 D 只跑 make-task 时不需要 torch）。
"""

from __future__ import annotations

from typing import Any


def load_gemma2_2b(
    device: str | None = None,
    dtype: str = "bfloat16",
    model_path: str | None = None,
) -> tuple[Any, Any]:
    """加载 Gemma 2 2B 底模 + 分词器，返回 ``(model, tokenizer)``。

    - ``device``：不传则自动选 ``cuda`` > ``mps`` > ``cpu``。
    - ``dtype``：``"bfloat16"`` / ``"float16"`` / ``"float32"``。
    - ``model_path``：本地模型目录（如 ``models/gemma-2-2b``）；传了则离线加载，否则从 HF 下载。
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

    # 传了本地目录就离线加载，避免云端网络连不上 HF 时下载失败
    name = model_path if model_path else "google/gemma-2-2b"
    local_files_only = model_path is not None

    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=local_files_only)
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch_dtype, local_files_only=local_files_only
    ).to(device)
    model.eval()
    return model, tokenizer


def load_model_by_name(
    model_name: str,
    device: str | None = None,
    dtype: str = "bfloat16",
    model_path: str | None = None,
) -> tuple[Any, Any]:
    """按 task.json 里的 model_name 分发到具体加载函数。"""
    if model_name == "google/gemma-2-2b":
        return load_gemma2_2b(device=device, dtype=dtype, model_path=model_path)
    raise ValueError(f"不支持的 model_name: {model_name!r}")
