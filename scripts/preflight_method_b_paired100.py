#!/usr/bin/env python3
"""Validate the frozen paired100 inputs and their absolute token coordinates.

This is a read-only model/tokenizer preflight. It does not run activation
patching and does not rewrite the supplied task, role, or pairing files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from identifiability.contract import TaskSpec


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "analysis" / "method_b_paired100"
INPUT = BASE / "input"
MANIFEST = BASE / "input_manifest.json"
CONDITIONS = ("en", "zh", "zh_enname")
TASK_FILES = {c: INPUT / f"task_{c}_paired.json" for c in CONDITIONS}
ROLE_FILES = {c: INPUT / f"roles_{c}_paired.json" for c in CONDITIONS}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ordered_id_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def fail(message: str) -> None:
    raise ValueError(message)


def normalized_token_text(tokenizer: Any, token_id: int) -> str:
    return tokenizer.decode([token_id]).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=BASE / "tokenizer_preflight.json")
    args = parser.parse_args()

    manifest = load_json(MANIFEST)
    issues: list[str] = []
    checks: list[str] = []

    for relative, expected in manifest["files"].items():
        path = BASE / relative
        actual = sha256(path)
        if actual != expected:
            issues.append(f"SHA256 mismatch: {relative}: {actual} != {expected}")
    checks.append("all seven frozen input file hashes match input_manifest.json")

    pairing = load_json(INPUT / "pairing_source.json")
    if pairing.get("n_prompts") != 100 or len(pairing.get("pairs", [])) != 100:
        issues.append("pairing_source.json does not contain exactly 100 pairs")
    pair_ids = [p.get("pair_id") for p in pairing.get("pairs", [])]
    if pair_ids != [f"pair_{i:04d}" for i in range(100)]:
        issues.append("pairing_source pair_id order is not pair_0000..pair_0099")
    checks.append("pairing_source contains pair_0000..pair_0099 in order")

    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True)
    summaries: dict[str, Any] = {}
    suffix_order: dict[str, list[int]] = {}

    for condition in CONDITIONS:
        raw = load_json(TASK_FILES[condition])
        task = TaskSpec.from_dict(raw)
        task_errors = task.validate()
        issues.extend(f"{condition}: TaskSpec: {e}" for e in task_errors)

        ids = [p.id for p in task.prompts]
        expected_ids = [f"{condition}_{i:04d}" for i in range(100)]
        if ids != expected_ids:
            issues.append(f"{condition}: prompt IDs/order differ from {condition}_0000..0099")
        actual_id_hash = ordered_id_hash(ids)
        expected_id_hash = manifest["ordered_id_sha256_newline_joined"][condition]
        if actual_id_hash != expected_id_hash:
            issues.append(f"{condition}: ordered ID hash mismatch")
        suffix_order[condition] = [int(x.rsplit("_", 1)[1]) for x in ids]

        roles = load_json(ROLE_FILES[condition])
        if list(roles) != ids:
            issues.append(f"{condition}: role IDs/order do not exactly match task IDs")

        expected_grid = manifest["formal_grids"][condition]
        if task.layers != list(range(26)):
            issues.append(f"{condition}: layers are not absolute 0..25")
        expected_positions = list(range(expected_grid["absolute_token_positions"][1] + 1))
        if task.token_positions != expected_positions:
            issues.append(f"{condition}: token positions are not {expected_positions}")

        expected_roles = manifest["semantic_role_positions"][condition]
        expected_fixed_roles = manifest["semantic_role_token_text"][condition]
        clean_lengths: Counter[int] = Counter()
        corrupted_lengths: Counter[int] = Counter()
        answer_lengths: Counter[int] = Counter()
        wrong_lengths: Counter[int] = Counter()
        sample_decodes: dict[str, str] | None = None
        index_to_name: dict[int, str] = {}
        role_observations: list[dict[str, Any]] = []

        def bind_name_index(index: int, name: str, prompt_id: str) -> None:
            previous = index_to_name.setdefault(index, name)
            if previous != name:
                issues.append(
                    f"{condition}/{prompt_id}: pairing name index {index} maps to both {previous!r} and {name!r}"
                )

        for ordinal, prompt in enumerate(task.prompts):
            clean_ids = tokenizer.encode(prompt.clean, add_special_tokens=True)
            corrupt_ids = tokenizer.encode(prompt.corrupted, add_special_tokens=True)
            answer_ids = tokenizer.encode(prompt.answer_token, add_special_tokens=False)
            wrong_ids = tokenizer.encode(prompt.incorrect_answer_token, add_special_tokens=False)
            clean_lengths[len(clean_ids)] += 1
            corrupted_lengths[len(corrupt_ids)] += 1
            answer_lengths[len(answer_ids)] += 1
            wrong_lengths[len(wrong_ids)] += 1

            if len(clean_ids) != len(task.token_positions):
                issues.append(
                    f"{condition}/{prompt.id}: clean length {len(clean_ids)} != grid width {len(task.token_positions)}"
                )
            if len(corrupt_ids) != len(task.token_positions):
                issues.append(
                    f"{condition}/{prompt.id}: corrupted length {len(corrupt_ids)} != grid width {len(task.token_positions)}"
                )
            if prompt.answer_position != len(clean_ids) - 1:
                issues.append(
                    f"{condition}/{prompt.id}: answer_position {prompt.answer_position} != final absolute position {len(clean_ids)-1}"
                )
            if len(answer_ids) != 1 or len(wrong_ids) != 1:
                issues.append(
                    f"{condition}/{prompt.id}: answer candidates are not single tokens: {answer_ids}, {wrong_ids}"
                )

            role_map = roles.get(prompt.id, {})
            normalized = {k: v[0] if isinstance(v, list) and len(v) == 1 else None for k, v in role_map.items()}
            if normalized != expected_roles:
                issues.append(f"{condition}/{prompt.id}: semantic role map differs: {role_map}")
            if any(pos not in task.token_positions for pos in normalized.values() if pos is not None):
                issues.append(f"{condition}/{prompt.id}: semantic role outside absolute grid")

            if all(normalized.get(role) is not None for role in expected_roles):
                clean_role_text = {
                    role: normalized_token_text(tokenizer, clean_ids[position])
                    for role, position in normalized.items()
                }
                corrupt_role_text = {
                    role: normalized_token_text(tokenizer, corrupt_ids[position])
                    for role, position in normalized.items()
                }
                expected_answer = prompt.answer_token.strip()
                expected_wrong = prompt.incorrect_answer_token.strip()
                if clean_role_text["io"] != expected_answer:
                    issues.append(
                        f"{condition}/{prompt.id}: io role {clean_role_text['io']!r} != answer {expected_answer!r}"
                    )
                for role in ("s1", "s2"):
                    if clean_role_text[role] != expected_wrong:
                        issues.append(
                            f"{condition}/{prompt.id}: {role} role {clean_role_text[role]!r} != subject {expected_wrong!r}"
                        )
                for role, expected_text in expected_fixed_roles.items():
                    if clean_role_text[role] != expected_text:
                        issues.append(
                            f"{condition}/{prompt.id}: {role} role {clean_role_text[role]!r} != {expected_text!r}"
                        )
                    if corrupt_role_text[role] != expected_text:
                        issues.append(
                            f"{condition}/{prompt.id}: corrupted {role} role {corrupt_role_text[role]!r} != {expected_text!r}"
                        )

                pair = pairing["pairs"][ordinal]
                expected_pair_id = f"pair_{ordinal:04d}"
                if pair.get("pair_id") != expected_pair_id:
                    issues.append(
                        f"{condition}/{prompt.id}: suffix does not resolve to {expected_pair_id}"
                    )
                bind_name_index(int(pair["io_i"]), clean_role_text["io"], prompt.id)
                bind_name_index(int(pair["s_i"]), clean_role_text["s1"], prompt.id)
                role_observations.append(
                    {
                        "id": prompt.id,
                        "pair_id": pair.get("pair_id"),
                        "corrupt_io_i": int(pair["corrupt_io_i"]),
                        "corrupt_s_i": int(pair["corrupt_s_i"]),
                        "corrupted_io": corrupt_role_text["io"],
                        "corrupted_s1": corrupt_role_text["s1"],
                        "corrupted_s2": corrupt_role_text["s2"],
                    }
                )

            if sample_decodes is None:
                sample_decodes = {
                    role: tokenizer.decode([clean_ids[position]])
                    for role, position in expected_roles.items()
                }

        for observation in role_observations:
            expected_corrupt_io = index_to_name.get(observation["corrupt_io_i"])
            expected_corrupt_s = index_to_name.get(observation["corrupt_s_i"])
            if expected_corrupt_io is None or expected_corrupt_s is None:
                issues.append(
                    f"{condition}/{observation['id']}: pairing source refers to an unresolved name index"
                )
                continue
            if observation["corrupted_io"] != expected_corrupt_io:
                issues.append(
                    f"{condition}/{observation['id']}: corrupted io {observation['corrupted_io']!r} != index {observation['corrupt_io_i']} name {expected_corrupt_io!r}"
                )
            for role in ("corrupted_s1", "corrupted_s2"):
                if observation[role] != expected_corrupt_s:
                    issues.append(
                        f"{condition}/{observation['id']}: {role} {observation[role]!r} != index {observation['corrupt_s_i']} name {expected_corrupt_s!r}"
                    )

        summaries[condition] = {
            "task_sha256": sha256(TASK_FILES[condition]),
            "role_sha256": sha256(ROLE_FILES[condition]),
            "prompt_count": len(task.prompts),
            "ordered_id_sha256_newline_joined": actual_id_hash,
            "layers": task.layers,
            "absolute_token_positions": task.token_positions,
            "answer_positions": sorted({p.answer_position for p in task.prompts}),
            "clean_length_distribution": dict(sorted(clean_lengths.items())),
            "corrupted_length_distribution": dict(sorted(corrupted_lengths.items())),
            "answer_token_length_distribution": dict(sorted(answer_lengths.items())),
            "incorrect_answer_token_length_distribution": dict(sorted(wrong_lengths.items())),
            "semantic_role_positions": expected_roles,
            "semantic_role_token_text": expected_fixed_roles,
            "resolved_pairing_name_index_count": len(index_to_name),
            "pair_id_and_content_index_checks": len(role_observations),
            "first_prompt_role_token_decodes": sample_decodes,
            "expected_component_scores": len(task.layers) * len(task.token_positions),
        }

    if not all(suffix_order[c] == list(range(100)) for c in CONDITIONS):
        issues.append("numeric suffix order is not aligned across all three conditions")
    checks.append("three task files are paired by numeric suffix 0000..0099")
    checks.append("all prompt and candidate tokenizations match the supplied absolute grids")
    checks.append("all supplied semantic role maps point to the expected names, place, and object")
    checks.append("all clean and corrupted names agree with pairing_source content indices")

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "pass" if not issues else "fail",
        "model_path": str(args.model_path),
        "tokenizer_class": type(tokenizer).__name__,
        "position_semantics": "zero-based absolute positions in each full prompt tokenization, including BOS",
        "checks": checks,
        "issues": issues,
        "conditions": summaries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "output": str(args.output),
        "issue_count": len(issues),
        "conditions": {
            c: {
                "prompt_count": summaries[c]["prompt_count"],
                "absolute_token_positions": summaries[c]["absolute_token_positions"],
                "expected_component_scores": summaries[c]["expected_component_scores"],
            }
            for c in CONDITIONS
        },
    }, ensure_ascii=False, indent=2))
    if issues:
        fail(f"preflight failed with {len(issues)} issue(s); see {args.output}")


if __name__ == "__main__":
    main()
