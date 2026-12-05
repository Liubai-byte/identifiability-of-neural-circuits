#!/usr/bin/env python3
"""Prepare Method B's role-aligned handoff for the D-owned comparison stage.

This script does not calculate A/B/C correlations.  It verifies Method B's
three complete absolute grids and projects them to the semantic roles frozen
in the paired100 attachment so D can compare like with like.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "analysis" / "method_b_paired100"
INPUT = BASE / "input"
RESULTS = BASE / "results"
HANDOFF = BASE / "handoff"
CONDITIONS = ("en", "zh", "zh_enname")
ROLES = ("io", "s1", "place", "s2", "object")


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def task_prompts(task: dict[str, Any]) -> list[dict[str, Any]]:
    prompts = task.get("prompts") or task.get("prompt_pairs")
    if not isinstance(prompts, list):
        raise ValueError("task has no prompt list")
    return prompts


def score_map(doc: dict[str, Any]) -> dict[tuple[int, int], float]:
    result: dict[tuple[int, int], float] = {}
    for row in doc["component_scores"]:
        key = (int(row["layer"]), int(row["token_position"]))
        score = float(row["score"])
        if key in result:
            raise ValueError(f"duplicate score cell: {key}")
        if not math.isfinite(score) or score < 0:
            raise ValueError(f"invalid formal score at {key}: {score}")
        result[key] = score
    return result


def main() -> None:
    projections: dict[str, list[dict[str, Any]]] = {}
    projections_query: dict[str, list[dict[str, Any]]] = {}
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "owner": "method_b",
        "purpose": "B-side handoff only; cross-method evaluation is owned by D",
        "primary_key": ["layer", "role"],
        "primary_roles": list(ROLES),
        "conditions": {},
    }

    for condition in CONDITIONS:
        task_path = INPUT / f"task_{condition}_paired.json"
        role_path = INPUT / f"roles_{condition}_paired.json"
        score_path = RESULTS / f"scores_activation_patching_{condition}.json"
        task = load(task_path)
        roles = load(role_path)
        scores_doc = load(score_path)
        scores = score_map(scores_doc)
        prompts = task_prompts(task)
        ids = [str(row["id"]) for row in prompts]
        if set(ids) != set(roles) or len(ids) != 100 or len(set(ids)) != 100:
            raise ValueError(f"{condition}: task/role IDs are not the same 100 IDs")

        scope = task["component_scope"]
        layers = [int(x) for x in scope["layers"]]
        positions = [int(x) for x in scope["token_positions"]]
        expected = {(layer, pos) for layer in layers for pos in positions}
        if set(scores) != expected:
            raise ValueError(
                f"{condition}: incomplete grid; missing={sorted(expected-set(scores))[:5]} "
                f"extra={sorted(set(scores)-expected)[:5]}"
            )

        first = roles[ids[0]]
        role_positions: dict[str, int] = {}
        for role in ROLES:
            values = first.get(role)
            if not isinstance(values, list) or len(values) != 1:
                raise ValueError(f"{condition}: {role} must map to one token")
            role_positions[role] = int(values[0])
        for prompt_id in ids:
            normalized = {role: [role_positions[role]] for role in ROLES}
            actual = {role: roles[prompt_id].get(role) for role in ROLES}
            if actual != normalized:
                raise ValueError(f"{condition}: unstable roles at {prompt_id}")

        primary: list[dict[str, Any]] = []
        for layer in layers:
            for role in ROLES:
                pos = role_positions[role]
                primary.append(
                    {
                        "layer": layer,
                        "role": role,
                        "source_token_position": pos,
                        "score": scores[(layer, pos)],
                    }
                )
        if len(primary) != 130:
            raise AssertionError(f"{condition}: expected 130 primary role cells")

        answer_positions = {int(row["answer_position"]) for row in prompts}
        if len(answer_positions) != 1:
            raise ValueError(f"{condition}: answer_position is not stable")
        query_pos = answer_positions.pop()
        addendum = primary + [
            {
                "layer": layer,
                "role": "query",
                "source_token_position": query_pos,
                "score": scores[(layer, query_pos)],
                "role_source": "derived from task answer_position; not in roles file",
            }
            for layer in layers
        ]
        addendum.sort(key=lambda row: (row["layer"], (*ROLES, "query").index(row["role"])))
        if len(addendum) != 156:
            raise AssertionError(f"{condition}: expected 156 six-role cells")

        projections[condition] = primary
        projections_query[condition] = addendum
        manifest["conditions"][condition] = {
            "task_file": str(task_path.relative_to(ROOT)),
            "task_sha256": digest(task_path),
            "roles_file": str(role_path.relative_to(ROOT)),
            "roles_sha256": digest(role_path),
            "scores_file": str(score_path.relative_to(ROOT)),
            "scores_sha256": digest(score_path),
            "absolute_grid_cells": len(scores),
            "primary_role_cells": len(primary),
            "query_addendum_cells": len(addendum),
            "role_positions": role_positions,
            "query_position": query_pos,
        }

    write(
        HANDOFF / "scores_by_role_5.json",
        {
            "schema_version": "1.0",
            "method": "activation_patching",
            "unit": "mlp_layer_semantic_role",
            "role_source": "paired100 attachment role files",
            "component_scores_by_condition": projections,
        },
    )
    write(
        HANDOFF / "scores_by_role_6_query_addendum.json",
        {
            "schema_version": "1.0",
            "method": "activation_patching",
            "unit": "mlp_layer_semantic_role",
            "warning": "query is a declared addendum derived from task answer_position",
            "component_scores_by_condition": projections_query,
        },
    )
    write(HANDOFF / "handoff_manifest.json", manifest)
    print("validated three complete grids and wrote B-side role handoff")


if __name__ == "__main__":
    main()
