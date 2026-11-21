#!/usr/bin/env python3
"""比较 EN / ZH / ZH-EN 的 Method C 语义角色归因。"""
from __future__ import annotations

import argparse
import json
import math
import random
from itertools import combinations
from pathlib import Path
from typing import Mapping, Sequence

from scipy.stats import kendalltau, pearsonr, spearmanr

from common import (
    DEFAULT_CONFIG,
    conditions_from_config,
    load_config,
    output_root,
    semantic_score_map,
    semantic_signed_map,
    write_csv,
    write_json,
)

Unit = tuple[int, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Method C 跨语言一致性比较")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--tag", default="full")
    return parser.parse_args()


def _finite(value: float) -> float:
    return float(value) if math.isfinite(float(value)) else 0.0


def correlation(a: Sequence[float], b: Sequence[float], method: str) -> float:
    if len(a) < 2 or len(set(a)) < 2 or len(set(b)) < 2:
        return 0.0
    if method == "spearman":
        value = spearmanr(a, b).statistic
    elif method == "kendall":
        value = kendalltau(a, b).statistic
    elif method == "pearson":
        value = pearsonr(a, b).statistic
    else:
        raise ValueError(method)
    return _finite(value)


def top_units(scores: Mapping[Unit, float], k: int) -> list[Unit]:
    return [unit for unit, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]]


def jaccard_topk(a: Mapping[Unit, float], b: Mapping[Unit, float], k: int) -> float:
    sa, sb = set(top_units(a, k)), set(top_units(b, k))
    return len(sa & sb) / len(sa | sb) if sa or sb else 1.0


def zscore_by_layer(scores: Mapping[Unit, float], roles: Sequence[str]) -> dict[Unit, float]:
    layers = sorted({layer for layer, _ in scores})
    result: dict[Unit, float] = {}
    for layer in layers:
        values = [float(scores.get((layer, role), 0.0)) for role in roles]
        avg = sum(values) / len(values)
        sd = (sum((value - avg) ** 2 for value in values) / len(values)) ** 0.5
        sd = sd or 1.0
        for role, value in zip(roles, values):
            result[(layer, role)] = (value - avg) / sd
    return result


def _unit_label(unit: Unit) -> str:
    return f"L{unit[0]}/{unit[1]}"


def compare_pair(
    name_a: str,
    name_b: str,
    scores_a: Mapping[Unit, float],
    scores_b: Mapping[Unit, float],
    signed_a: Mapping[Unit, float],
    signed_b: Mapping[Unit, float],
    roles: Sequence[str],
    top_ks: Sequence[int],
    layer_bands: Mapping[str, Sequence[int]],
    n_permutations: int,
    seed: int,
) -> dict:
    if set(scores_a) != set(scores_b):
        raise ValueError(
            f"{name_a}/{name_b} 的语义组件集合不一致："
            f"{len(scores_a)} != {len(scores_b)}"
        )
    if n_permutations < 1:
        raise ValueError("n_permutations 必须 >= 1")
    units = sorted(set(scores_a) & set(scores_b))
    va = [scores_a[unit] for unit in units]
    vb = [scores_b[unit] for unit in units]
    spearman = correlation(va, vb, "spearman")
    kendall = correlation(va, vb, "kendall")

    za = zscore_by_layer(scores_a, roles)
    zb = zscore_by_layer(scores_b, roles)
    z_spearman = correlation(
        [za[unit] for unit in units], [zb[unit] for unit in units], "spearman"
    )

    nonzero_signed = [
        unit for unit in units if signed_a.get(unit, 0.0) != 0 and signed_b.get(unit, 0.0) != 0
    ]
    sign_agreement = (
        sum(
            (signed_a[unit] > 0) == (signed_b[unit] > 0)
            for unit in nonzero_signed
        )
        / len(nonzero_signed)
        if nonzero_signed
        else 0.0
    )

    per_role = {}
    for role in roles:
        role_units = [unit for unit in units if unit[1] == role]
        per_role[role] = {
            "spearman": correlation(
                [scores_a[u] for u in role_units],
                [scores_b[u] for u in role_units],
                "spearman",
            ),
            "kendall": correlation(
                [scores_a[u] for u in role_units],
                [scores_b[u] for u in role_units],
                "kendall",
            ),
        }

    per_band = {}
    for band, bounds in layer_bands.items():
        start, end = int(bounds[0]), int(bounds[1])
        band_units = [unit for unit in units if start <= unit[0] <= end]
        per_band[band] = {
            "layers": [start, end],
            "n_units": len(band_units),
            "spearman": correlation(
                [scores_a[u] for u in band_units],
                [scores_b[u] for u in band_units],
                "spearman",
            ),
        }

    rng = random.Random(seed)
    null_global: list[float] = []
    null_layer_controlled: list[float] = []
    null_topk: dict[int, list[float]] = {k: [] for k in top_ks}
    for _ in range(n_permutations):
        permuted = vb[:]
        rng.shuffle(permuted)
        null_global.append(correlation(va, permuted, "spearman"))
        fake_scores = dict(zip(units, permuted))
        for k in top_ks:
            null_topk[k].append(jaccard_topk(scores_a, fake_scores, k))

        fake_zb: dict[Unit, float] = {}
        for layer in sorted({unit[0] for unit in units}):
            shuffled_roles = list(roles)
            rng.shuffle(shuffled_roles)
            for role, shuffled_role in zip(roles, shuffled_roles):
                fake_zb[(layer, role)] = zb[(layer, shuffled_role)]
        null_layer_controlled.append(
            correlation(
                [za[unit] for unit in units],
                [fake_zb[unit] for unit in units],
                "spearman",
            )
        )

    p_global = (sum(value >= spearman for value in null_global) + 1) / (
        n_permutations + 1
    )
    p_layer = (sum(value >= z_spearman for value in null_layer_controlled) + 1) / (
        n_permutations + 1
    )

    topk = {}
    for k in top_ks:
        a_top, b_top = set(top_units(scores_a, k)), set(top_units(scores_b, k))
        observed_jaccard = jaccard_topk(scores_a, scores_b, k)
        topk[str(k)] = {
            "jaccard": observed_jaccard,
            "permutation_null_mean": sum(null_topk[k]) / len(null_topk[k]),
            "permutation_p": (
                sum(value >= observed_jaccard for value in null_topk[k]) + 1
            )
            / (n_permutations + 1),
            "shared": [_unit_label(unit) for unit in sorted(a_top & b_top)],
            f"unique_{name_a}": [_unit_label(unit) for unit in sorted(a_top - b_top)],
            f"unique_{name_b}": [_unit_label(unit) for unit in sorted(b_top - a_top)],
        }

    return {
        "conditions": [name_a, name_b],
        "n_units": len(units),
        "spearman": spearman,
        "kendall": kendall,
        "layer_controlled_spearman": z_spearman,
        "sign_agreement": sign_agreement,
        "n_nonzero_signed_units": len(nonzero_signed),
        "permutation": {
            "n": n_permutations,
            "global_null_mean": sum(null_global) / len(null_global),
            "global_p": p_global,
            "layer_controlled_null_mean": sum(null_layer_controlled)
            / len(null_layer_controlled),
            "layer_controlled_p": p_layer,
        },
        "top_k": topk,
        "per_role": per_role,
        "per_layer_band": per_band,
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    names = list(conditions_from_config(config))
    root = output_root(config)
    roles = list(config["semantic"]["roles"])
    comparison = config.get("comparison", {})
    top_ks = [int(k) for k in comparison.get("top_k", [10, 20, 50])]
    n_permutations = int(comparison.get("n_permutations", 2000))
    seed = int(comparison.get("seed", 0))
    layer_bands = comparison.get(
        "layer_bands", {"early": [0, 8], "middle": [9, 17], "late": [18, 25]}
    )

    data = {}
    scores = {}
    signed = {}
    for name in names:
        path = root / "runs" / name / args.tag / "semantic_scores.json"
        data[name] = json.loads(path.read_text(encoding="utf-8"))
        scores[name] = semantic_score_map(data[name])
        signed[name] = semantic_signed_map(data[name])

    results = {}
    role_rows = []
    band_rows = []
    for name_a, name_b in combinations(names, 2):
        key = f"{name_a}_vs_{name_b}"
        result = compare_pair(
            name_a,
            name_b,
            scores[name_a],
            scores[name_b],
            signed[name_a],
            signed[name_b],
            roles,
            top_ks,
            layer_bands,
            n_permutations,
            seed,
        )
        results[key] = result
        for role, metrics in result["per_role"].items():
            role_rows.append({"comparison": key, "role": role, **metrics})
        for band, metrics in result["per_layer_band"].items():
            band_rows.append({"comparison": key, "band": band, **metrics})
        print(
            f"{key}: Spearman={result['spearman']:+.3f}, "
            f"layer-controlled={result['layer_controlled_spearman']:+.3f}"
        )

    destination = root / "comparisons" / args.tag
    write_json(
        destination / "comparison.json",
        {
            "schema_version": "1.0",
            "method": "integrated_gradients",
            "unit": "mlp_layer_semantic_role",
            "tag": args.tag,
            "results": results,
        },
    )
    write_csv(
        destination / "role_metrics.csv",
        role_rows,
        ["comparison", "role", "spearman", "kendall"],
    )
    write_csv(
        destination / "layer_band_metrics.csv",
        band_rows,
        ["comparison", "band", "layers", "n_units", "spearman"],
    )
    print(f"比较结果已写入 {destination}")


if __name__ == "__main__":
    main()
