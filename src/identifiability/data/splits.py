"""把 prompt 切分为 discovery / validation / test 三段。"""
from __future__ import annotations

import random
from typing import Sequence

from identifiability.contract import PromptPair


def split_prompts(
    prompts: Sequence[PromptPair],
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 0,
) -> tuple[list[PromptPair], list[PromptPair], list[PromptPair]]:
    """按比例随机切分（洗牌用固定 seed，保证可复现）。"""
    assert abs(sum(ratios) - 1.0) < 1e-6, "ratios 之和必须为 1"
    items = list(prompts)
    rng = random.Random(seed)
    rng.shuffle(items)
    n = len(items)
    n1 = int(round(n * ratios[0]))
    n2 = int(round(n * ratios[1]))
    return items[:n1], items[n1 : n1 + n2], items[n1 + n2 :]
