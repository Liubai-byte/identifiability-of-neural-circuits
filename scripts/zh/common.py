"""中英文 IOI 跨语言实验公共工具。

三条硬约束（决定了下面的检查）：
1. 语言内只用一条模板 —— 同一语言里 prompt 结构一致，(layer, position) 才能稳定映射到角色；
2. 名字/地点/物品必须单 token —— 替换名字不改变 token 数，clean/corrupted 等长；
3. 答案 token 必须单 token —— 沿用 ActivationPatching._single_token_id 的假设。
"""
from __future__ import annotations

import random
from pathlib import Path

import os
import torch
_DTYPE = getattr(torch, os.environ.get("EXP_DTYPE", "bfloat16"))

MODEL_NAME = "google/gemma-2-2b"
MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "gemma-2-2b"

EN_TEMPLATE = "When {IO} and {S} went to the {PLACE}, {S} gave a {OBJECT} to"
ZH_TEMPLATE = "当{IO}和{S}去了{PLACE}，{S}把一本{OBJECT}给了"

# 中英名字按索引一一对应，便于逐条对照
EN_NAMES = ["Mary", "John", "Sarah", "Tom", "Alice", "Bob", "Anna", "David",
            "Emma", "Jack", "Lucy", "Mark", "Kate", "Paul", "Jane", "Mike",
            "Lily", "Ben", "Grace", "Sam"]
ZH_NAMES = ["伟", "芳", "军", "静", "强", "敏", "磊", "娟", "勇", "艳",
            "涛", "婷", "明", "丽", "刚", "雪", "峰", "琳", "波", "燕"]

EN_PLACES = ["store", "park", "office", "school", "market", "station",
             "bank", "library", "museum", "cafe"]
ZH_PLACES = ["公园"]

EN_OBJECTS = ["drink", "ball", "letter", "book", "gift", "ticket",
              "bag", "note", "key", "phone"]
ZH_OBJECTS = ["书"]

ROLES = ["io", "s1", "s2", "place", "object"]

LANG = {
    "en": dict(template=EN_TEMPLATE, names=EN_NAMES, places=EN_PLACES,
               objects=EN_OBJECTS, answer_prefix=" "),
    "zh": dict(template=ZH_TEMPLATE, names=ZH_NAMES, places=ZH_PLACES,
               objects=ZH_OBJECTS, answer_prefix=""),
}


def load_model(device: str | None = None):
    """与 ActivationPatching._load_model 同一套加载方式。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformer_lens import HookedTransformer

    if not MODEL_PATH.is_dir():
        raise FileNotFoundError(f"本地模型目录不存在：{MODEL_PATH}")
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True)
    hf = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH), local_files_only=True,
        torch_dtype=_DTYPE, low_cpu_mem_usage=True,
    )
    model = HookedTransformer.from_pretrained_no_processing(
        MODEL_NAME, hf_model=hf, tokenizer=tok, device=device,
        dtype=_DTYPE, default_prepend_bos=True,
    )
    model.eval()
    del hf
    return model, tok


def single_id(tok, text: str) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{text!r} 不是单 token，实际 {len(ids)} 个：{ids}")
    return int(ids[0])


def n_tokens(tok, text: str) -> int:
    """含 BOS 的 token 数，与 model.to_tokens(prepend_bos=True) 一致。"""
    return len(tok.encode(text, add_special_tokens=True))


def build_pairs(lang: str, n: int = 100, seed: int = 0) -> list[dict]:
    """确定性抽取 n 组 (io, s, corrupted_io, corrupted_s, place, object) 下标。"""
    cfg = LANG[lang]
    names = cfg["names"]
    rng = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        i, j = rng.sample(range(len(names)), 2)
        k, l = rng.sample([x for x in range(len(names)) if x not in (i, j)], 2)
        p = rng.randrange(len(cfg["places"]))
        o = rng.randrange(len(cfg["objects"]))
        key = (i, j, k, l, p, o)
        if key in seen:
            continue
        # 名字互为子串会让 find() 定位角色出错，直接跳过
        if names[i] in names[j] or names[j] in names[i]:
            continue
        seen.add(key)
        out.append(dict(id=f"{lang}_{len(out):04d}", io_i=i, s_i=j,
                        cio_i=k, cs_i=l, place=p, obj=o))
    return out


def render(lang: str, rec: dict, corrupted: bool = False) -> str:
    cfg = LANG[lang]
    io = cfg["names"][rec["cio_i"] if corrupted else rec["io_i"]]
    s = cfg["names"][rec["cs_i"] if corrupted else rec["s_i"]]
    return cfg["template"].format(
        IO=io, S=s,
        PLACE=cfg["places"][rec["place"]],
        OBJECT=cfg["objects"][rec["obj"]],
    )


def answer_tokens(lang: str, rec: dict) -> tuple[str, str]:
    """(正确答案, 错误答案)，按模型预测下一个 token 的写法。"""
    cfg = LANG[lang]
    pre = cfg["answer_prefix"]
    return (pre + cfg["names"][rec["io_i"]],
            pre + cfg["names"][rec["s_i"]])


def _all_spans(prompt: str, sub: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    while True:
        i = prompt.find(sub, start)
        if i < 0:
            break
        spans.append((i, i + len(sub)))
        start = i + 1
    return spans


def role_char_spans(lang: str, rec: dict, clean: str) -> dict[str, list[tuple[int, int]]]:
    """把每个角色的字符区间找出来（s 出现两次 → s1 / s2）。"""
    cfg = LANG[lang]
    io = cfg["names"][rec["io_i"]]
    s = cfg["names"][rec["s_i"]]
    s_spans = _all_spans(clean, s)
    if len(s_spans) < 2:
        raise ValueError(f"{rec['id']}: 主语 {s!r} 出现次数不足 2：{clean!r}")
    return {
        "io": _all_spans(clean, io)[:1],
        "s1": s_spans[:1],
        "s2": s_spans[1:2],
        "place": _all_spans(clean, cfg["places"][rec["place"]])[:1],
        "object": _all_spans(clean, cfg["objects"][rec["obj"]])[:1],
    }


def spans_to_positions(tok, prompt: str, spans: dict) -> dict[str, list[int]]:
    """字符区间 → token 位置（含 BOS 的绝对索引）。"""
    enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=True)
    offs = enc["offset_mapping"]
    out = {}
    for role, ss in spans.items():
        idx = []
        for cs, ce in ss:
            for i, (ts, te) in enumerate(offs):
                if te > ts and ts < ce and te > cs:
                    idx.append(i)
        out[role] = sorted(set(idx))
    return out


def logit_diff(logits, pos: int, good_id: int, bad_id: int) -> float:
    v = logits[0, pos, good_id] - logits[0, pos, bad_id]
    return float(v.detach().float().cpu().item())

"""中英文 IOI 跨语言实验公共工具。

三条硬约束（决定了下面的检查）：
1. 语言内只用一条模板 —— 同一语言里 prompt 结构一致，(layer, position) 才能稳定映射到角色；
2. 名字/地点/物品必须单 token —— 替换名字不改变 token 数，clean/corrupted 等长；
3. 答案 token 必须单 token —— 沿用 ActivationPatching._single_token_id 的假设。
"""
# 在 common.py 的 LANG 字典定义之后，追加这一段
LANG["zh_enname"] = dict(
    template=ZH_TEMPLATE,
    names=EN_NAMES,          # 英文单 token 名，复用已有列表
    places=ZH_PLACES,        # 地点/物品保持中文
    objects=ZH_OBJECTS,
    answer_prefix=" ",       # 英文名字作答案，先按带空格试
)