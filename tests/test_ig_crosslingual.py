"""Method C 跨语言配对、语义对齐与比较逻辑测试。"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from identifiability.contract import PromptPair, TaskSpec
from identifiability.methods.integrated_gradients import IntegratedGradients

ROOT = Path(__file__).resolve().parents[1]
METHOD_C = ROOT / "scripts" / "zh" / "method_c"
sys.path.insert(0, str(METHOD_C))

import common  # noqa: E402


def _load_compare():
    spec = importlib.util.spec_from_file_location(
        "test_method_c_compare", METHOD_C / "03_compare_languages.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


compare = _load_compare()


def make_task(prefix: str) -> TaskSpec:
    return TaskSpec(
        task="ioi",
        model_name="google/gemma-2-2b",
        layers=[0, 1],
        token_positions=[0, 1, 2],
        prompts=[
            PromptPair(
                id=f"{prefix}_0000",
                clean="clean",
                corrupted="corrupted",
                answer_token=" A",
                incorrect_answer_token=" B",
                answer_position=2,
            ),
            PromptPair(
                id=f"{prefix}_0001",
                clean="clean",
                corrupted="corrupted",
                answer_token=" A",
                incorrect_answer_token=" B",
                answer_position=2,
            ),
        ],
    )


def test_pair_manifest_uses_numeric_suffix():
    manifest = common.build_pair_manifest(
        {"en": make_task("en"), "zh": make_task("zh"), "zh_enname": make_task("zh_enname")}
    )
    assert manifest[0] == {
        "pair_id": "pair_0000",
        "en": "en_0000",
        "zh": "zh_0000",
        "zh_enname": "zh_enname_0000",
    }
    assert len(manifest) == 2


def test_semantic_alignment_maps_different_positions_to_same_role():
    task = make_task("en")
    roles = {
        "en_0000": {"io": [1]},
        "en_0001": {"io": [1]},
    }
    prompt_records = {}
    for index, prompt in enumerate(task.prompts, start=1):
        scores = {
            (0, 1): float(index),
            (1, 1): float(index * 2),
            (0, 2): -float(index),
            (1, 2): -float(index * 2),
        }
        prompt_records[prompt.id] = common.attribution_records(
            prompt.id, common.pair_id(prompt.id), scores
        )

    rows = common.semantic_prompt_rows(
        "en", task, roles, prompt_records, ["io", "end"]
    )
    aggregate = common.aggregate_semantic_rows(rows)
    by_unit = {(r["layer"], r["role"]): r for r in aggregate}
    assert by_unit[(0, "io")]["signed_mean"] == 1.5
    assert by_unit[(0, "end")]["signed_mean"] == -1.5
    assert by_unit[(0, "end")]["score"] == 1.5


def test_layer_controlled_zscore_removes_layer_scale():
    roles = ["io", "end"]
    a = {(0, "io"): 1.0, (0, "end"): 3.0, (1, "io"): 10.0, (1, "end"): 30.0}
    b = {(0, "io"): 2.0, (0, "end"): 6.0, (1, "io"): 5.0, (1, "end"): 15.0}
    za = compare.zscore_by_layer(a, roles)
    zb = compare.zscore_by_layer(b, roles)
    assert za == zb
    assert compare.correlation(list(za.values()), list(zb.values()), "spearman") == 1.0


def test_topk_jaccard():
    a = {(0, "io"): 3.0, (1, "io"): 2.0, (2, "io"): 1.0}
    b = {(0, "io"): 4.0, (2, "io"): 3.0, (1, "io"): 1.0}
    assert compare.jaccard_topk(a, b, 2) == 1 / 3


def test_compare_pair_reports_topk_permutation_test():
    roles = ["io", "end"]
    a = {
        (0, "io"): 4.0,
        (0, "end"): 1.0,
        (1, "io"): 3.0,
        (1, "end"): 2.0,
    }
    b = {
        (0, "io"): 5.0,
        (0, "end"): 1.0,
        (1, "io"): 4.0,
        (1, "end"): 2.0,
    }
    result = compare.compare_pair(
        "en",
        "zh",
        a,
        b,
        a,
        b,
        roles,
        [2],
        {"all": [0, 1]},
        20,
        0,
    )
    assert result["top_k"]["2"]["jaccard"] == 1.0
    assert 0.0 < result["top_k"]["2"]["permutation_p"] <= 1.0


def test_ig_aggregate_keeps_signed_mean_then_absolute():
    task = make_task("en")
    method = IntegratedGradients(n_steps=2)
    result = method.aggregate_prompt_attributions(
        task,
        {
            "en_0000": {(0, 0): 3.0, (1, 1): -4.0},
            "en_0001": {(0, 0): -1.0, (1, 1): 2.0},
        },
    )
    assert result.component_scores[(0, 0)] == 1.0
    assert result.component_scores[(1, 1)] == 1.0
    assert result.component_scores[(0, 1)] == 0.0


def test_ig_per_prompt_interface_with_tiny_model():
    class TinyTokenizer:
        table = {
            "clean": [1, 2],
            "corrupted": [2, 1],
            " A": [3],
            " B": [4],
        }

        def __call__(self, text, return_tensors=None, add_special_tokens=True):
            ids = self.table[text]
            if return_tensors == "pt":
                return SimpleNamespace(input_ids=torch.tensor([ids]))
            return SimpleNamespace(input_ids=ids)

    class TinyMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 3, bias=False)

        def forward(self, hidden):
            return torch.tanh(self.linear(hidden))

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(5, 3)
            self.mlp = TinyMLP()
            self.output = torch.nn.Linear(3, 5, bias=False)

        def forward(self, input_ids):
            hidden = self.embedding(input_ids)
            hidden = hidden + self.mlp(hidden)
            return SimpleNamespace(logits=self.output(hidden))

    torch.manual_seed(0)
    task = TaskSpec(
        task="ioi",
        model_name="google/gemma-2-2b",
        layers=[0],
        token_positions=[0, 1],
        prompts=[
            PromptPair(
                id="en_0000",
                clean="clean",
                corrupted="corrupted",
                answer_token=" A",
                incorrect_answer_token=" B",
                answer_position=1,
            )
        ],
    )
    method = IntegratedGradients(
        n_steps=3,
        position_alignment="absolute",
        model=TinyModel(),
        tokenizer=TinyTokenizer(),
    )
    attribution = method.attribution_for_prompt(task, task.prompts[0])
    assert set(attribution) == {(0, 0), (0, 1)}
    assert all(math.isfinite(value) for value in attribution.values())
