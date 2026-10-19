"""一致性度量：Jaccard 重叠 + Spearman/Kendall 秩相关。"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
from scipy.stats import kendalltau, spearmanr

Key = tuple[int, int]


def jaccard(a: set[Any] | frozenset[Any], b: set[Any] | frozenset[Any]) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def top_k(scores: Mapping[Key, float], k: int) -> set[Key]:
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return {key for key, _ in ordered[:k]}


def _aligned(
    a: Mapping[Key, float], b: Mapping[Key, float]
) -> tuple[list[float], list[float]]:
    """在两者 key 的并集上对齐，缺失补 0（=「该方法认为该组件不重要」）。"""
    keys = sorted(set(a) | set(b))
    return [a.get(k, 0.0) for k in keys], [b.get(k, 0.0) for k in keys]


def spearman(a: Mapping[Key, float], b: Mapping[Key, float]) -> float:
    x, y = _aligned(a, b)
    if len(x) < 2:
        return float("nan")
    rho, _ = spearmanr(x, y)
    return float(rho)


def kendall(a: Mapping[Key, float], b: Mapping[Key, float]) -> float:
    x, y = _aligned(a, b)
    if len(x) < 2:
        return float("nan")
    tau, _ = kendalltau(x, y)
    return float(tau)


def pairwise_jaccard(
    named: Mapping[str, Mapping[Key, float]], k: int
) -> pd.DataFrame:
    names = sorted(named)
    top_sets = {n: top_k(named[n], k) for n in names}
    df = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            df.loc[a, b] = jaccard(top_sets[a], top_sets[b])
    return df


def pairwise_spearman(named: Mapping[str, Mapping[Key, float]]) -> pd.DataFrame:
    names = sorted(named)
    df = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            df.loc[a, b] = spearman(named[a], named[b])
    return df


def pairwise_kendall(named: Mapping[str, Mapping[Key, float]]) -> pd.DataFrame:
    names = sorted(named)
    df = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            df.loc[a, b] = kendall(named[a], named[b])
    return df
