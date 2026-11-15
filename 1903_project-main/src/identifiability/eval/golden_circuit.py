"""黄金回路召回（可选）：针对 IOI 已报道的黄金回路算 precision / recall。"""
from __future__ import annotations

from typing import Any


def precision_recall(
    predicted: set[Any] | frozenset[Any],
    golden: set[Any] | frozenset[Any],
) -> tuple[float, float]:
    """precision = |P∩G|/|P|，recall = |P∩G|/|G|。"""
    predicted, golden = set(predicted), set(golden)
    if not predicted:
        return 0.0, 0.0
    tp = len(predicted & golden)
    precision = tp / len(predicted)
    recall = tp / len(golden) if golden else 0.0
    return precision, recall
