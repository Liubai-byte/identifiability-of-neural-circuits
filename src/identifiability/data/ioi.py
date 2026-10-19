"""IOI 数据模块：生成 D 发给 A/B/C 的 task.json。

数据来源（默认用内置生成器，无需下载）：
1. ``generate_ioi_prompt_pairs()`` —— 按标准 IOI 的「名字 × 模板 × (地点, 物品)」
   确定性生成 clean↔corrupted prompt 对（Wang et al. 2022 的 IOI 格式）。
2. ``load_full_ioi(path)`` —— 若你有官方 IOI 数据集的 JSON，直接读入。

fact recall 补充任务不做（按项目定稿版只保留 IOI）。

关于 token 位置：所有 IOI prompt 都以 ``"to"`` 结尾，答案在该末位 token 之后读出，
因此 ``answer_position = 末位 token 索引``。若不传 tokenizer，这里按空格切分近似
（对含 ``"Then,"``/``"After"`` 的模板会差 1 个 token）；**精确做法**是调用方传入
真正的 tokenizer（TransformerLens 的 ``model.to_tokens`` 或 HF 的 ``tokenizer.encode``）。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from identifiability.contract import PromptPair, TaskSpec

# Gemma 2 2B 共 26 层（0..25）
GEMMA2_2B_N_LAYERS = 26

# ---- 标准 IOI 的组成件（均为单 token） ---- #
NAMES = [
    "Mary", "John", "Sarah", "Tom", "Alice", "Bob", "Anna", "David",
    "Emma", "Jack", "Lucy", "Mark", "Kate", "Paul", "Jane", "Mike",
    "Lily", "Ben", "Grace", "Sam", "Hannah", "Peter", "Rose", "Chris",
    "Amy", "Dan", "Beth", "Nick", "Claire", "Rob", "Jen", "Tim",
    "Laura", "Matt", "Diana", "Jake", "Eva", "Oscar", "Ruth", "Max",
    "Wendy", "Adam", "Nina", "Carl", "Fiona", "George", "Helen", "Ian",
    "Julia", "Kevin", "Leo", "Mia", "Rachel", "Steve", "Tara", "Victor",
    "Will", "Zoe", "Henry", "Lena",
]

PLACES = [
    "store", "park", "office", "school", "market", "station",
    "bank", "library", "museum", "cafe",
]

OBJECTS = [
    "drink", "ball", "letter", "book", "gift", "ticket",
    "bag", "note", "key", "phone",
]

# 所有模板都以 "to" 结尾，答案 = {IO}（间接宾语），且 {IO} 不出现在末尾。
# {IO} 与 {S} 是两个不同的人名，{S}（主语）在句中重复出现。
IOI_TEMPLATES = [
    "When {IO} and {S} went to the {PLACE}, {S} gave a {OBJECT} to",
    "When {IO} and {S} went to the {PLACE}, {S} gave the {OBJECT} to",
    "Then, {IO} and {S} went to the {PLACE}. {S} gave a {OBJECT} to",
    "Then, {IO} and {S} went to the {PLACE}. {S} gave the {OBJECT} to",
    "After {IO} and {S} went to the {PLACE}, {S} gave a {OBJECT} to",
    "After {IO} and {S} went to the {PLACE}, {S} gave the {OBJECT} to",
    "When {IO} and {S} went to the {PLACE}, {S} handed a {OBJECT} to",
    "Then, {IO} and {S} went to the {PLACE}. {S} passed the {OBJECT} to",
]


def _count_tokens(text: str, tokenizer: Any = None) -> int:
    """返回 text 的 token 数。无 tokenizer 时按空格切分近似。"""
    if tokenizer is None:
        return len(text.split())
    if hasattr(tokenizer, "to_tokens"):       # TransformerLens HookedTransformer
        return int(tokenizer.to_tokens(text).shape[0])
    if hasattr(tokenizer, "encode"):          # HuggingFace tokenizer
        return len(tokenizer.encode(text))
    raise TypeError("tokenizer 需提供 to_tokens(text) 或 encode(text) 方法")


def generate_ioi_prompt_pairs(
    n: int = 100, seed: int = 0, tokenizer: Any = None
) -> list[PromptPair]:
    """确定性生成 n 个 IOI clean↔corrupted prompt 对。

    保证：
    - clean 里 {IO} != {S}，答案 = IO；
    - corrupted 用另一对人名，使答案翻转（corrupted 的答案 = 新 IO）；
    - ``answer_token``/``incorrect_answer_token`` 带前导空格（GPT 风格）；
    - ``answer_position`` = clean 末位 token 索引。
    """
    import random

    rng = random.Random(seed)
    pairs: list[PromptPair] = []
    used: set[tuple[str, str, str, str, str]] = set()
    attempts = 0
    while len(pairs) < n and attempts < n * 1000:
        attempts += 1
        tmpl = rng.choice(IOI_TEMPLATES)
        io, s = rng.sample(NAMES, 2)
        pool = [nm for nm in NAMES if nm not in (io, s)]
        c_io, c_s = rng.sample(pool, 2)
        place = rng.choice(PLACES)
        obj = rng.choice(OBJECTS)
        key = (tmpl, io, s, place, obj)
        if key in used:
            continue
        used.add(key)
        clean = tmpl.format(IO=io, S=s, PLACE=place, OBJECT=obj)
        corrupted = tmpl.format(IO=c_io, S=c_s, PLACE=place, OBJECT=obj)
        pairs.append(
            PromptPair(
                id=f"ioi_{len(pairs):04d}",
                clean=clean,
                corrupted=corrupted,
                answer_token=" " + io,
                incorrect_answer_token=" " + s,
                answer_position=_count_tokens(clean, tokenizer) - 1,
            )
        )
    return pairs


def load_full_ioi(path: str | Path) -> list[PromptPair]:
    """读入一份「已归一化到本契约格式」的 IOI 数据集 JSON，转成 PromptPair 列表。

    支持两种顶层结构：``[...]`` 或 ``{"prompts": [...]}``。
    每条记录字段与 task.json 的 prompt 一致：id/clean/corrupted/
    answer_token/incorrect_answer_token/answer_position。
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("prompts", [])
    return [
        PromptPair(
            id=str(d.get("id", f"ioi_{i:04d}")),
            clean=str(d["clean"]),
            corrupted=str(d["corrupted"]),
            answer_token=str(d["answer_token"]),
            incorrect_answer_token=str(d["incorrect_answer_token"]),
            answer_position=int(d["answer_position"]),
        )
        for i, d in enumerate(data)
    ]


def make_task(
    model_name: str = "google/gemma-2-2b",
    transcoders: str | None = "google/gemma-scope-2b-pt-res",
    prompts: Sequence[PromptPair] | None = None,
    n: int = 100,
    seed: int = 0,
    tokenizer: Any = None,
    out_path: str | None = None,
) -> TaskSpec:
    """构建 IOI 任务输入文件（task.json）。

    - ``prompts``：不传则用生成器生成 ``n`` 条；传了则用你提供的（如 load_full_ioi 结果）。
    - ``tokenizer``：传入真实 tokenizer 可得到精确的 token_positions / answer_position。
    """
    prompts = list(prompts) if prompts is not None else generate_ioi_prompt_pairs(n, seed, tokenizer)

    max_tokens = max(_count_tokens(p.clean, tokenizer) for p in prompts)
    max_answer = max(p.answer_position for p in prompts)
    token_positions = list(range(max(max_tokens, max_answer + 1)))

    spec = TaskSpec(
        task="ioi",
        model_name=model_name,
        transcoders=transcoders,
        layers=list(range(GEMMA2_2B_N_LAYERS)),
        token_positions=token_positions,
        prompts=prompts,
    )
    errs = spec.validate()
    if errs:
        raise ValueError("TaskSpec 校验失败：\n  - " + "\n  - ".join(errs))
    if out_path:
        spec.to_json(out_path)
    return spec
