"""A4：把原始图转成统一单元长表 + top-k。

列固定: method, example_id, layer, position, token_str, feature_index, score, score_type, is_error_node
score_type ∈ {signed_sum, abs_sum}；error node 单独标记、不丢弃。

用法:
    python scripts/a4_long.py --graph_json artifacts/A3_graph_ioi_0001.json --example_id ioi_0001

产物:
    artifacts/A4_long_<example_id>.csv, artifacts/A4_top20_<example_id>.csv
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import graph_io  # 同目录

FIELDS = ["method", "example_id", "layer", "position", "token_str", "feature_index",
          "score", "score_type", "is_error_node"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_json", required=True)
    ap.add_argument("--example_id", default="ioi_0001")
    ap.add_argument("--out_dir", default="artifacts")
    ap.add_argument("--top_k", type=int, default=20)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    g = graph_io.load_graph_json(args.graph_json)
    records = graph_io.graph_to_long_table(g, args.example_id)

    # A4.5 校验：无 NaN
    nan_count = sum(1 for r in records if not math.isfinite(r["score"]))
    assert nan_count == 0, f"发现 {nan_count} 个 NaN/Inf"

    long_csv = out_dir / f"A4_long_{args.example_id}.csv"
    with open(long_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(records)

    # top-k：以 abs_sum 为主排序（对应 units.yaml primary=abs_sum_direct）
    abs_records = [r for r in records if r["score_type"] == "abs_sum"]
    abs_records.sort(key=lambda r: (-r["score"], r["layer"], r["position"]))
    top_csv = out_dir / f"A4_top{args.top_k}_{args.example_id}.csv"
    with open(top_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(abs_records[: args.top_k])

    # A4.5 统计
    scores = [r["score"] for r in records]
    nz = sum(1 for s in scores if s != 0)
    print(f"长表 {len(records)} 行 -> {long_csv}")
    print(f"top-{args.top_k} -> {top_csv}")
    print(f"score: min={min(scores):.6g} max={max(scores):.6g} "
          f"mean={sum(scores)/len(scores):.6g} 非零占比={nz/len(scores):.4f}")
    err_rows = [r for r in records if r["is_error_node"]]
    print(f"error node 行数={len(err_rows)}（已标记，未丢弃）")


if __name__ == "__main__":
    main()
