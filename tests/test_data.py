"""IOI 数据生成器的冒烟测试。"""
from __future__ import annotations

from identifiability.data.ioi import generate_ioi_prompt_pairs, make_task


def test_generate_pairs():
    pairs = generate_ioi_prompt_pairs(n=20, seed=0)
    assert len(pairs) == 20
    for p in pairs:
        assert p.clean != p.corrupted
        assert p.answer_token != p.incorrect_answer_token
        assert p.answer_position >= 0
        # IOI 末位是 "to"，答案在其后读出
        assert p.clean.rstrip().endswith("to")


def test_make_task_consistent():
    spec = make_task(n=5, seed=0)
    assert spec.task == "ioi"
    assert spec.validate() == []
    for p in spec.prompts:
        assert p.answer_position in spec.token_positions
