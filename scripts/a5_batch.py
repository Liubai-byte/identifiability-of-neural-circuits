"""A5：小批量（5–10 条）重复 A3+A4，报告耗时/稳定性/跨样本 top 组件。

- A5.1 逐条耗时、图规模、误差占比
- A5.2 同一输入跑两次（同 seed），top-20 一致性
- A5.3 反推 100/200 条机时
- A5.4 跨样本 top 组件频次（含 IO/S 位置 sanity check）

用法:
    python scripts/a5_batch.py --out_dir artifacts --seed 0 --n_samples 6 --max_feature_nodes 100
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import torch

from circuit_tracer.replacement_model import ReplacementModel
from circuit_tracer.attribution.attribute_transformerlens import attribute
from circuit_tracer.attribution.targets import CustomTarget
from circuit_tracer.graph import compute_graph_scores

import graph_io  # 同目录

MODEL = "google/gemma-2-2b"
CLT = "mntss/clt-gemma-2-2b-426k"

IOI = [
    ("When Mary and John went to the store, John gave a drink to", " Mary", " John", "Mary", "John"),
    ("When Sarah and Tom went to the park, Tom gave a ball to", " Sarah", " Tom", "Sarah", "Tom"),
    ("When Alice and Bob went to the office, Bob gave a letter to", " Alice", " Bob", "Alice", "Bob"),
    ("When Emma and Jack went to the school, Jack gave a book to", " Emma", " Jack", "Emma", "Jack"),
    ("When Lucy and Mark went to the market, Mark gave a gift to", " Lucy", " Mark", "Lucy", "Mark"),
    ("When Kate and Paul went to the station, Paul gave a ticket to", " Kate", " Paul", "Kate", "Paul"),
]


def attribute_one(model, clean, ans, inc, max_feature_nodes, batch_size, seed):
    torch.manual_seed(seed)
    ans_id = int(model.to_single_token(ans))
    inc_id = int(model.to_single_token(inc))
    vec = model.unembed.W_U[:, ans_id] - model.unembed.W_U[:, inc_id]
    targets = [CustomTarget(token_str=f"logit({ans})-logit({inc})", prob=1.0, vec=vec)]
    t0 = time.time()
    graph = attribute(clean, model, attribution_targets=targets,
                      max_feature_nodes=max_feature_nodes, batch_size=batch_size, verbose=False)
    return graph, time.time() - t0, ans_id, inc_id


def top_components(records: list[dict], k: int = 20) -> list[tuple]:
    abs_recs = [r for r in records if r["score_type"] == "abs_sum"]
    abs_recs.sort(key=lambda r: (-r["score"], r["layer"], r["position"]))
    return [(r["layer"], r["position"], r["feature_index"], r["is_error_node"]) for r in abs_recs[:k]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="artifacts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clt", default=CLT)
    ap.add_argument("--n_samples", type=int, default=6)
    ap.add_argument("--max_feature_nodes", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--top_k", type=int, default=20)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"加载模型 {MODEL} + {args.clt} ...")
    model = ReplacementModel.from_pretrained(MODEL, args.clt, dtype=torch.bfloat16)

    summary = []
    cross_top = Counter()  # (layer, position, feature_index) -> 出现次数

    # ---- A5.1 ----
    for i, (clean, ans, inc, io, s) in enumerate(IOI[: args.n_samples]):
        eid = f"ioi_{i:04d}"
        graph, wall, ans_id, inc_id = attribute_one(
            model, clean, ans, inc, args.max_feature_nodes, args.batch_size, args.seed)

        gpath = out_dir / f"A3_graph_{eid}.json"
        g = graph_io.save_graph_json(graph, gpath, ans_id, inc_id, tokenizer=model.tokenizer)
        records = graph_io.graph_to_long_table(g, eid)
        long_csv = out_dir / f"A4_long_{eid}.csv"
        with open(long_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)

        repl_score, compl_score = compute_graph_scores(graph)
        n_sel = len(graph.selected_features)
        n_nodes = graph.adjacency_matrix.shape[0]
        n_edges = int((graph.adjacency_matrix != 0).sum().item())

        summary.append({
            "example_id": eid, "wall_seconds": round(wall, 1),
            "n_selected_features": n_sel, "n_nodes": n_nodes, "n_edges": n_edges,
            "replacement_score": round(repl_score, 4), "completeness_score": round(compl_score, 4),
        })
        top = top_components(records, args.top_k)
        for c in top:
            cross_top[c] += 1
        print(f"[{eid}] wall={wall:.0f}s n_nodes={n_nodes} n_edges={n_edges} "
              f"repl_score={repl_score:.3f}")

    # ---- A5.2 一致性：第 0 条跑两次 ----
    clean0, ans0, inc0, *_ = IOI[0]
    g1, w1, a1, i1 = attribute_one(model, clean0, ans0, inc0, args.max_feature_nodes,
                                   args.batch_size, args.seed)
    g2, w2, a2, i2 = attribute_one(model, clean0, ans0, inc0, args.max_feature_nodes,
                                   args.batch_size, args.seed)
    r1 = graph_io.graph_to_long_table(graph_io.save_graph_json(g1, "/tmp/g1.json", a1, i1), "x")
    r2 = graph_io.graph_to_long_table(graph_io.save_graph_json(g2, "/tmp/g2.json", a2, i2), "x")
    top1 = top_components(r1, args.top_k)
    top2 = top_components(r2, args.top_k)
    consistent = top1 == top2
    print(f"\nA5.2 同输入两次 top-{args.top_k} 完全一致: {consistent}")
    if not consistent:
        print(f"  差异: 只在 run1={set(top1)-set(top2)}  只在 run2={set(top2)-set(top1)}")

    # ---- A5.3 反推 ----
    mean_wall = sum(s["wall_seconds"] for s in summary) / len(summary)
    print(f"\nA5.3 平均 {mean_wall:.0f}s/条 -> 100 条约 {mean_wall*100/3600:.1f}h, "
          f"200 条约 {mean_wall*200/3600:.1f}h")

    # ---- A5.4 跨样本 top 组件频次 + IO/S 位置 ----
    freq = sorted(cross_top.items(), key=lambda kv: -kv[1])[:20]
    print(f"\nA5.4 跨样本 top 组件频次（前 20）:")
    for (layer, pos, feat, is_err), cnt in freq:
        print(f"  (layer={layer}, pos={pos}, feat={feat}, is_error={is_err}) x{cnt}")

    # IO/S 位置 sanity check（解码找名字位置）
    tokens = model.ensure_tokenized(IOI[0][0])
    toks = [model.tokenizer.decode([t]) for t in tokens]
    io_pos = [p for p, t in enumerate(toks) if t.strip() == IOI[0][3]]
    s_pos = [p for p, t in enumerate(toks) if t.strip() == IOI[0][4]]
    print(f"  IO('{IOI[0][3]}') 位置 = {io_pos}  S('{IOI[0][4]}') 位置 = {s_pos}")
    io_hits = sum(c for (l, p, f, e), c in cross_top.items() if p in io_pos)
    s_hits = sum(c for (l, p, f, e), c in cross_top.items() if p in s_pos)
    print(f"  top 组件落在 IO 位置次数 = {io_hits}，落在 S 位置次数 = {s_hits}")

    # 写汇总 CSV
    sum_csv = out_dir / "A5_summary.csv"
    with open(sum_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"\n汇总 -> {sum_csv}")


if __name__ == "__main__":
    main()
