"""极简 YAML 配置读取（供 CLI 与脚本复用）。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """读取一个 YAML 配置，返回 dict。空文件 / 空内容返回 {}。"""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"配置 {path} 顶层必须是 mapping，收到 {type(data)}")
    return data
