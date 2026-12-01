"""Top-k disagreement details for named component-score maps."""
from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
from typing import Any

import pandas as pd

from identifiability.eval.overlap import Key, top_k


def _ranked(scores: Mapping[Key, float]) -> dict[Key, int]:
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return {key: rank for rank, (key, _) in enumerate(ordered, start=1)}


def disagreement_rows(
    named: Mapping[str, Mapping[Key, float]], k: int
) -> pd.DataFrame:
    """Return pairwise top-k membership, with each union component labeled."""
    names = sorted(named)
    selected = {name: top_k(named[name], k) for name in names}
    ranks = {name: _ranked(named[name]) for name in names}
    rows: list[dict[str, Any]] = []

    for method_a, method_b in combinations(names, 2):
        union = selected[method_a] | selected[method_b]
        for layer, position in sorted(union):
            in_a = (layer, position) in selected[method_a]
            in_b = (layer, position) in selected[method_b]
            status = "shared" if in_a and in_b else (
                f"{method_a}_only" if in_a else f"{method_b}_only"
            )
            rows.append({
                "k": k,
                "method_a": method_a,
                "method_b": method_b,
                "layer": layer,
                "token_position": position,
                "status": status,
                f"{method_a}_selected": in_a,
                f"{method_b}_selected": in_b,
                f"{method_a}_rank": ranks[method_a][(layer, position)],
                f"{method_b}_rank": ranks[method_b][(layer, position)],
                f"{method_a}_score": named[method_a][(layer, position)],
                f"{method_b}_score": named[method_b][(layer, position)],
            })
    return pd.DataFrame(rows)


def consensus_rows(
    named: Mapping[str, Mapping[Key, float]], k: int
) -> pd.DataFrame:
    """Return selected components and the number of methods selecting each."""
    names = sorted(named)
    selected = {name: top_k(named[name], k) for name in names}
    union = set().union(*(selected[name] for name in names))
    rows: list[dict[str, Any]] = []

    for layer, position in sorted(union):
        selected_by = [name for name in names if (layer, position) in selected[name]]
        row: dict[str, Any] = {
            "k": k,
            "layer": layer,
            "token_position": position,
            "n_methods_selected": len(selected_by),
            "selected_by": ",".join(selected_by),
        }
        for name in names:
            row[f"{name}_score"] = named[name][(layer, position)]
            row[f"{name}_selected"] = name in selected_by
        rows.append(row)
    return pd.DataFrame(rows)


def top_k_summary(
    named: Mapping[str, Mapping[Key, float]], k: int
) -> pd.DataFrame:
    """Report cutoff ties and nonzero support for interpreting top-k sets."""
    rows = []
    for name in sorted(named):
        ordered = sorted(named[name].items(), key=lambda item: (-item[1], item[0]))
        cutoff = ordered[k - 1][1]
        rows.append({
            "k": k,
            "method": name,
            "cutoff_score": cutoff,
            "ties_at_cutoff": sum(score == cutoff for _, score in ordered),
            "positive_components": sum(score > 0 for score in named[name].values()),
            "selected_components": k,
        })
    return pd.DataFrame(rows)
