#!/usr/bin/env python3
"""Method C 语言内分半稳定性与跨语言 paired bootstrap。"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from common import DEFAULT_CONFIG, conditions_from_config, load_config, output_root, write_json
from importlib import util

HERE = Path(__file__).resolve().parent
spec = util.spec_from_file_location("method_c_compare", HERE / "03_compare_languages.py")
compare = util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(compare)

Unit = tuple[int, str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Method C 跨语言稳定性分析")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--tag", default="full")
    parser.add_argument("--n-repeats", type=int, default=None)
    parser.add_argument("--n-bootstrap", type=int, default=None)
    return parser.parse_args()


def load_prompt_semantic(path: Path) -> dict[str, dict[Unit, float]]:
    per_pair: dict[str, dict[Unit, float]] = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            unit = (int(row["layer"]), row["role"])
            per_pair[row["pair_id"]][unit] = float(row["signed_attribution"])
    return dict(per_pair)


def aggregate_pairs(
    per_pair: Mapping[str, Mapping[Unit, float]], pair_ids: Iterable[str]
) -> dict[Unit, float]:
    selected = list(pair_ids)
    if not selected:
        return {}
    units = sorted(set.intersection(*(set(per_pair[pid]) for pid in selected)))
    return {
        unit: abs(sum(per_pair[pid][unit] for pid in selected) / len(selected))
        for unit in units
    }


def percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = (len(ordered) - 1) * q
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    fraction = index - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def summary(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": sum(values) / len(values) if values else 0.0,
        "lo_95": percentile(values, 0.025),
        "hi_95": percentile(values, 0.975),
    }


def within_language_stability(
    per_pair: Mapping[str, Mapping[Unit, float]],
    *,
    n_repeats: int,
    top_k: int,
    rng: random.Random,
) -> dict[str, object]:
    ids = sorted(per_pair)
    correlations: list[float] = []
    jaccards: list[float] = []
    for _ in range(n_repeats):
        shuffled = ids[:]
        rng.shuffle(shuffled)
        split = len(shuffled) // 2
        a = aggregate_pairs(per_pair, shuffled[:split])
        b = aggregate_pairs(per_pair, shuffled[split:])
        units = sorted(set(a) & set(b))
        correlations.append(
            compare.correlation([a[u] for u in units], [b[u] for u in units], "spearman")
        )
        jaccards.append(compare.jaccard_topk(a, b, top_k))
    return {
        "n_pairs": len(ids),
        "n_repeats": n_repeats,
        "spearman": summary(correlations),
        f"top_{top_k}_jaccard": summary(jaccards),
    }


def paired_bootstrap(
    a: Mapping[str, Mapping[Unit, float]],
    b: Mapping[str, Mapping[Unit, float]],
    *,
    n_bootstrap: int,
    top_k: int,
    rng: random.Random,
) -> dict[str, object]:
    common = sorted(set(a) & set(b))
    if not common:
        raise ValueError("paired bootstrap 没有共同 pair_id")
    correlations: list[float] = []
    jaccards: list[float] = []
    for _ in range(n_bootstrap):
        sampled = [rng.choice(common) for _ in common]
        # bootstrap 会重复抽样；直接按出现次数聚合，不能先转 set。
        sa = aggregate_pairs_with_replacement(a, sampled)
        sb = aggregate_pairs_with_replacement(b, sampled)
        units = sorted(set(sa) & set(sb))
        correlations.append(
            compare.correlation([sa[u] for u in units], [sb[u] for u in units], "spearman")
        )
        jaccards.append(compare.jaccard_topk(sa, sb, top_k))
    return {
        "n_common_pairs": len(common),
        "n_bootstrap": n_bootstrap,
        "spearman": summary(correlations),
        f"top_{top_k}_jaccard": summary(jaccards),
    }


def aggregate_pairs_with_replacement(
    per_pair: Mapping[str, Mapping[Unit, float]], pair_ids: Sequence[str]
) -> dict[Unit, float]:
    if not pair_ids:
        return {}
    units = sorted(set.intersection(*(set(per_pair[pid]) for pid in pair_ids)))
    return {
        unit: abs(sum(per_pair[pid][unit] for pid in pair_ids) / len(pair_ids))
        for unit in units
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    names = list(conditions_from_config(config))
    root = output_root(config)
    comparison_config = config.get("comparison", {})
    stability_config = config.get("stability", {})
    seed = int(stability_config.get("seed", comparison_config.get("seed", 0)))
    n_repeats = (
        args.n_repeats
        if args.n_repeats is not None
        else int(stability_config.get("split_repeats", 200))
    )
    n_bootstrap = (
        args.n_bootstrap
        if args.n_bootstrap is not None
        else int(stability_config.get("bootstrap_repeats", 1000))
    )
    top_values = [int(k) for k in comparison_config.get("top_k", [20])]
    top_k = 20 if 20 in top_values else top_values[0]

    data = {
        name: load_prompt_semantic(
            root / "runs" / name / args.tag / "prompt_semantic_attributions.csv"
        )
        for name in names
    }
    within = {}
    for index, name in enumerate(names):
        within[name] = within_language_stability(
            data[name],
            n_repeats=n_repeats,
            top_k=top_k,
            rng=random.Random(seed + index),
        )

    cross = {}
    pair_index = 0
    for i, name_a in enumerate(names):
        for name_b in names[i + 1 :]:
            key = f"{name_a}_vs_{name_b}"
            cross[key] = paired_bootstrap(
                data[name_a],
                data[name_b],
                n_bootstrap=n_bootstrap,
                top_k=top_k,
                rng=random.Random(seed + 100 + pair_index),
            )
            pair_index += 1

    destination = root / "comparisons" / args.tag / "stability.json"
    write_json(
        destination,
        {
            "schema_version": "1.0",
            "seed": seed,
            "within_language": within,
            "cross_language_paired_bootstrap": cross,
        },
    )
    print(f"稳定性结果已写入 {destination}")


if __name__ == "__main__":
    main()
