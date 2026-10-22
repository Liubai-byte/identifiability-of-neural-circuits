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


def split_prompts_by_count(
    prompts: Sequence[PromptPair],
    discovery: int,
    test: int,
    validation: int = 0,
    seed: int = 0,
) -> tuple[list[PromptPair], list[PromptPair], list[PromptPair]]:
    """按**绝对条数**切分，返回 ``(discovery, validation, test)``。

    洗牌同样用固定 ``seed``（与 :func:`split_prompts` 同一套），保证可复现，
    且三段互不重叠。三段条数之和必须 ≤ 总条数；未选中的余量直接丢弃。
    """
    total = discovery + validation + test
    if total > len(prompts):
        raise ValueError(
            f"切分条数之和 {total} 超过总 prompt 数 {len(prompts)}"
        )
    items = list(prompts)
    rng = random.Random(seed)
    rng.shuffle(items)
    d = items[:discovery]
    v = items[discovery : discovery + validation]
    t = items[discovery + validation : total]
    return d, v, t
