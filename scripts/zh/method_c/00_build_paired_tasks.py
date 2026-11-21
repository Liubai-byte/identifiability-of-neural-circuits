#!/usr/bin/env python3
"""生成 Method C 专用的 EN/ZH/ZH-EN 逐条语义配对任务。

原跨语言任务不做任何修改。新任务统一抽取人物角色，并固定为互译的 park/公园、
book/书，写入 ``artifacts/crosslingual/method_c/tasks``。
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from common import DEFAULT_CONFIG, conditions_from_config, load_config, write_json

from identifiability.contract import PromptPair
from identifiability.data.ioi import make_task

EN_NAMES = [
    "Mary", "John", "Sarah", "Tom", "Alice", "Bob", "Anna", "David",
    "Emma", "Jack", "Lucy", "Mark", "Kate", "Paul", "Jane", "Mike",
    "Lily", "Ben", "Grace", "Sam",
]
ZH_NAMES = [
    "伟", "芳", "军", "静", "强", "敏", "磊", "娟", "勇", "艳",
    "涛", "婷", "明", "丽", "刚", "雪", "峰", "琳", "波", "燕",
]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 Method C 三条件配对任务")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--force", action="store_true", help="允许覆盖不一致的旧生成物")
    return parser.parse_args()


def shared_records(n: int, seed: int) -> list[dict[str, int]]:
    rng = random.Random(seed)
    records = []
    seen: set[tuple[int, int, int, int]] = set()
    while len(records) < n:
        io_i, s_i, corrupt_io_i, corrupt_s_i = rng.sample(range(len(EN_NAMES)), 4)
        key = (io_i, s_i, corrupt_io_i, corrupt_s_i)
        if key in seen:
            continue
        seen.add(key)
        records.append(
            {
                "io_i": io_i,
                "s_i": s_i,
                "corrupt_io_i": corrupt_io_i,
                "corrupt_s_i": corrupt_s_i,
            }
        )
    return records


def names_for(condition: str) -> list[str]:
    return ZH_NAMES if condition == "zh" else EN_NAMES


def answer_prefix(condition: str) -> str:
    # Gemma 的英文姓名答案是带前导空格的单个 token；中文姓名不需要空格。
    return " " if condition in {"en", "zh_enname"} else ""


def template_for(condition: str, generation: dict[str, object]) -> str:
    if condition == "en":
        place = str(generation.get("english_place", "park"))
        object_name = str(generation.get("english_object", "book"))
        return (
            "When {IO} and {S} went to the "
            f"{place}, {{S}} gave a {object_name} to"
        )
    place = str(generation.get("chinese_place", "公园"))
    object_name = str(generation.get("chinese_object", "书"))
    return f"当{{IO}}和{{S}}去了{place}，{{S}}把一本{object_name}给了"


def role_positions(
    tokenizer,
    prompt: str,
    io: str,
    subject: str,
    place: str,
    object_name: str,
) -> dict[str, list[int]]:
    spans: dict[str, list[tuple[int, int]]] = {}

    def occurrences(text: str) -> list[tuple[int, int]]:
        found, start = [], 0
        while True:
            index = prompt.find(text, start)
            if index < 0:
                return found
            found.append((index, index + len(text)))
            start = index + 1

    subject_spans = occurrences(subject)
    spans["io"] = occurrences(io)[:1]
    spans["s1"] = subject_spans[:1]
    spans["s2"] = subject_spans[1:2]
    spans["place"] = occurrences(place)[:1]
    spans["object"] = occurrences(object_name)[:1]

    offsets = tokenizer(
        prompt, return_offsets_mapping=True, add_special_tokens=True
    )["offset_mapping"]
    result: dict[str, list[int]] = {}
    for role, character_spans in spans.items():
        positions = []
        for char_start, char_end in character_spans:
            positions.extend(
                index
                for index, (token_start, token_end) in enumerate(offsets)
                if token_end > token_start
                and token_start < char_end
                and token_end > char_start
            )
        result[role] = sorted(set(positions))
    return result


def build_condition(
    condition: str,
    records: list[dict[str, int]],
    tokenizer,
    generation: dict[str, object],
):
    names = names_for(condition)
    prefix = answer_prefix(condition)
    template = template_for(condition, generation)
    if condition == "en":
        place = str(generation.get("english_place", "park"))
        object_name = str(generation.get("english_object", "book"))
    else:
        place = str(generation.get("chinese_place", "公园"))
        object_name = str(generation.get("chinese_object", "书"))
    pairs: list[PromptPair] = []
    roles = {}
    for index, record in enumerate(records):
        io = names[record["io_i"]]
        subject = names[record["s_i"]]
        corrupt_io = names[record["corrupt_io_i"]]
        corrupt_subject = names[record["corrupt_s_i"]]
        clean = template.format(IO=io, S=subject)
        corrupted = template.format(IO=corrupt_io, S=corrupt_subject)
        prompt_id = f"{condition}_{index:04d}"
        answer_position = len(tokenizer(clean, add_special_tokens=True).input_ids) - 1
        pairs.append(
            PromptPair(
                id=prompt_id,
                clean=clean,
                corrupted=corrupted,
                answer_token=prefix + io,
                incorrect_answer_token=prefix + subject,
                answer_position=answer_position,
            )
        )
        roles[prompt_id] = role_positions(
            tokenizer, clean, io, subject, place, object_name
        )
    return pairs, roles


def _write_or_verify(path: Path, data: object, force: bool) -> None:
    if path.exists() and not force:
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != data:
            raise FileExistsError(
                f"{path} 已存在且内容与当前配置不同；确认后使用 --force"
            )
        return
    write_json(path, data)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    generation = config.get("task_generation", {})
    records = shared_records(
        int(generation.get("n_prompts", 100)), int(generation.get("seed", 0))
    )

    from transformers import AutoTokenizer

    model_path = Path(config.get("model_path", "models/gemma-2-2b"))
    if not model_path.is_absolute():
        model_path = Path(__file__).resolve().parents[3] / model_path
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)

    conditions = conditions_from_config(config)
    pairing_rows = []
    for condition, paths in conditions.items():
        pairs, roles = build_condition(condition, records, tokenizer, generation)
        spec = make_task(
            model_name=str(config.get("model_name", "google/gemma-2-2b")),
            transcoders="mntss/clt-gemma-2-2b-426k",
            prompts=pairs,
            tokenizer=tokenizer,
        )
        _write_or_verify(paths.task_path, spec.to_dict(), args.force)
        _write_or_verify(paths.roles_path, roles, args.force)
        for index, record in enumerate(records):
            if condition == "en":
                pairing_rows.append({"pair_id": f"pair_{index:04d}", **record})

    manifest_path = next(iter(conditions.values())).task_path.parent / "pairing_source.json"
    _write_or_verify(
        manifest_path,
        {
            "seed": int(generation.get("seed", 0)),
            "n_prompts": len(records),
            "fixed_content": {
                "en": {
                    "place": generation.get("english_place", "park"),
                    "object": generation.get("english_object", "book"),
                },
                "zh": {
                    "place": generation.get("chinese_place", "公园"),
                    "object": generation.get("chinese_object", "书"),
                },
            },
            "pairs": pairing_rows,
        },
        args.force,
    )
    print(f"已生成/核验 {len(records)} 组三条件配对任务：{manifest_path.parent}")


if __name__ == "__main__":
    main()
