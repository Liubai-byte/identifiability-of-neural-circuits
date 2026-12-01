"""契约 round-trip 与校验的冒烟测试（内联构造，不依赖外部示例文件）。"""
from __future__ import annotations

from identifiability.contract import ComponentScores, PromptPair, TaskSpec


def _make_spec() -> TaskSpec:
    return TaskSpec(
        task="ioi",
        model_name="google/gemma-2-2b",
        layers=[0, 1, 2],
        token_positions=[12, 13],
        prompts=[
            PromptPair(
                id="ioi_0001",
                clean="When Mary and John went to the store, John gave a drink to",
                corrupted="When Alice and Bob went to the store, Bob gave a drink to",
                answer_token=" Mary",
                incorrect_answer_token=" John",
                answer_position=13,
            )
        ],
    )


def test_task_spec_roundtrip():
    spec = _make_spec()
    assert spec.task == "ioi"
    assert spec.validate() == []


def test_component_scores_roundtrip():
    cs = ComponentScores(
        method="activation_patching",
        task="ioi",
        model_name="google/gemma-2-2b",
        component_scores={(1, 13): 0.83, (2, 13): 0.41, (0, 12): 0.05},
    )
    cs2 = ComponentScores.from_dict(cs.to_dict())
    assert cs2.method == "activation_patching"
    assert cs2.unit == "mlp_layer_token"
    assert cs2.top_k(1) == {(1, 13)}


def test_validate_against_scope():
    spec = _make_spec()
    cs = ComponentScores(
        method="activation_patching",
        task="ioi",
        model_name="google/gemma-2-2b",
        component_scores={(1, 13): 0.83, (0, 12): 0.05},
    )
    assert cs.validate(spec) == []


def test_negative_score_fails():
    cs = ComponentScores(
        method="activation_patching",
        task="ioi",
        model_name="google/gemma-2-2b",
        component_scores={(0, 12): -1.0},
    )
    assert any(">= 0" in e for e in cs.validate())


def test_answer_relative_position_alignment_fails():
    cs = ComponentScores(
        method="activation_patching",
        task="ioi",
        model_name="google/gemma-2-2b",
        component_scores={(0, 13): 0.1},
        method_params={"position_alignment": "answer_relative_common_suffix"},
    )
    assert any("绝对位置" in e for e in cs.validate())
