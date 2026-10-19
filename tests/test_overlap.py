"""一致性度量的冒烟测试。"""
from __future__ import annotations

from identifiability.eval.overlap import jaccard, pairwise_jaccard, spearman


def test_jaccard():
    assert jaccard({1, 2}, {2, 3}) == 1 / 3
    assert jaccard(set(), set()) == 1.0
    assert jaccard({1}, {2}) == 0.0


def test_spearman_perfect_agreement():
    a = {(0, 0): 1.0, (1, 0): 2.0, (2, 0): 3.0}
    b = {(0, 0): 10.0, (1, 0): 20.0, (2, 0): 30.0}
    assert spearman(a, b) == 1.0


def test_pairwise_jaccard_shape():
    named = {
        "a": {(0, 0): 1.0, (1, 0): 0.5},
        "b": {(0, 0): 1.0, (1, 0): 0.0},
        "c": {(0, 0): 0.0, (1, 0): 1.0},
    }
    df = pairwise_jaccard(named, k=1)
    assert list(df.index) == ["a", "b", "c"]
    assert df.loc["a", "a"] == 1.0
