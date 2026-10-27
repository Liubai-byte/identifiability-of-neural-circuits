"""正式跑批：读 task.json → 逐条 attribute → scores_attribution_graph.json（D 契约格式）。

- 输入：task_discovery.json（D 生成的 100 条 IOI prompt 对，含 clean/corrupted/answer_token 等）
- 方法：每条 clean prompt 跑 attribute()，把 feature/error 节点的直接边贡献映射到 (layer, position)
- 输出：
    artifacts/run_full/A3_graph_<id>.json      原始图（可选存）
    artifacts/run_full/A4_long_<id>.csv        统一单元长表
    artifacts/run_full/scores_attribution_graph.json   D 契约格式的最终交付
    artifacts/run_full/A5_summary.csv          逐条耗时/图规模
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

from circuit_tracer.replacement_model import ReplacementModel
from circuit_tracer.attribution.attribute_transformerlens import attribute
from circuit_tracer.attribution.targets import CustomTarget

import graph_io  # 同目录

MODEL = "google/gemma-2-2b"
DEFAULT_CLT = "mntss/clt-gemma-2-2b-426k"


def long_table_records(g: dict, example_id: str) -> list[dict]:
    """图 → 长表（含 signed/abs 两种 score_type，error 标记）。与 graph_io.graph_to_long_table 一致。"""
    return graph_io.graph_to_long_table(g, example_id)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="task_discovery.json")
    ap.add_argument("--clt", default=DEFAULT_CLT)
    ap.add_argument("--out_dir", default="artifacts/run_full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_feature_nodes", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--save_graphs", action="store_true", help="保存每条原始图 JSON")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0=全部）")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    task = json.loads(Path(args.task).read_text(encoding="utf-8"))
    prompts = task["prompts"]
    if args.limit:
        prompts = prompts[args.start : args.start + args.limit]
    else:
        prompts = prompts[args.start:]
    print(f"任务: {task['task']}  样本数: {len(prompts)}  CLT: {args.clt}")

    print(f"加载 {MODEL} + {args.clt} ...", flush=True)
    t0 = time.time()
    model = ReplacementModel.from_pretrained(MODEL, args.clt, dtype=torch.bfloat16)
    print(f"加载完成 {time.time()-t0:.0f}s", flush=True)

    # 累积 (layer, position) -> [sum_abs, count, sum_signed, err_flag]
    accum: dict[tuple[int, int], dict] = defaultdict(lambda: {
        "abs_sum": 0.0, "n": 0, "signed_sum": 0.0, "err_n": 0})
    summary_rows = []
    t_all = time.time()

    for k, p in enumerate(prompts):
        eid = p["id"]
        t1 = time.time()
        try:
            ans_id = int(model.to_single_token(p["answer_token"]))
            inc_id = int(model.to_single_token(p["incorrect_answer_token"]))
            vec = model.unembed.W_U[:, ans_id] - model.unembed.W_U[:, inc_id]
            targets = [CustomTarget(
                token_str=f"logit({p['answer_token']})-logit({p['incorrect_answer_token']})",
                prob=1.0, vec=vec)]
            graph = attribute(
                p["clean"], model,
                attribution_targets=targets,
                max_feature_nodes=args.max_feature_nodes,
                batch_size=args.batch_size,
                verbose=False,
            )
        except Exception as e:
            print(f"[{k+1}/{len(prompts)}] {eid} FAILED: {type(e).__name__}: {e}", flush=True)
            summary_rows.append({"example_id": eid, "status": "failed",
                                 "error": f"{type(e).__name__}: {e}",
                                 "wall_seconds": round(time.time() - t1, 1)})
            continue

        # 图规模
        n_sel = len(graph.selected_features)
        n_nodes = graph.adjacency_matrix.shape[0]
        n_edges = int((graph.adjacency_matrix != 0).sum().item())
        repl, compl = compute_graph_scores_safe(graph)

        # 存原始图（可选）
        if args.save_graphs:
            graph_io.save_graph_json(graph, out_dir / f"A3_graph_{eid}.json",
                                     ans_id, inc_id, tokenizer=model.tokenizer)

        # 长表 + 聚合：统一走临时 JSON（和 save_graphs 路径共用同一逻辑）
        if args.save_graphs:
            gpath = out_dir / f"A3_graph_{eid}.json"
            graph_io.save_graph_json(graph, gpath, ans_id, inc_id, tokenizer=model.tokenizer)
            g = graph_io.load_graph_json(gpath)
        else:
            buf = out_dir / f"_tmp_{eid}.json"
            graph_io.save_graph_json(graph, buf, ans_id, inc_id, tokenizer=model.tokenizer)
            g = graph_io.load_graph_json(buf)
            buf.unlink()
        records = long_table_records(g, eid)
        long_csv = out_dir / f"A4_long_{eid}.csv"
        with open(long_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)

        for r in records:
            if r["score_type"] != "abs_sum":
                continue
            key = (r["layer"], r["position"])
            accum[key]["abs_sum"] += abs(r["score"])
            accum[key]["signed_sum"] += r["score"]
            accum[key]["n"] += 1
            if r["is_error_node"]:
                accum[key]["err_n"] += 1

        summary_rows.append({
            "example_id": eid,
            "status": "ok",
            "n_selected_features": n_sel, "n_nodes": n_nodes, "n_edges": n_edges,
            "replacement_score": round(repl, 4), "completeness_score": round(compl, 4),
            "wall_seconds": round(time.time() - t1, 1),
        })
        print(f"[{k+1}/{len(prompts)}] {eid} ok  nodes={n_nodes} edges={n_edges} "
              f"repl={repl:.3f}  ({time.time()-t1:.0f}s)", flush=True)

    # 聚合 -> (layer, position) 平均 abs 分数
    component_scores = {}
    for (layer, pos), v in accum.items():
        component_scores[(int(layer), int(pos))] = v["abs_sum"] / max(v["n"], 1)

    scores_doc = {
        "schema_version": "1.0",
        "method": "attribution_graph",
        "task": task["task"],
        "model_name": task["model_name"],
        "unit": "mlp_layer_token",
        "metric": "logit_diff",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
        "method_params": {
            "transcoders": args.clt,
            "max_feature_nodes": args.max_feature_nodes,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "layer_mapping": "read_layer (CLT 一读多写，归到 encoder 读取层；方法学假设，见 A1.3)",
            "score_agg": "mean over prompts of (sum of |direct edge| to logit_diff node) per (layer,position)",
            "note": "error nodes included, not dropped",
        },
        "component_scores": [
            {"layer": layer, "token_position": pos, "score": v}
            for (layer, pos), v in sorted(component_scores.items())
        ],
        "summary_rows": summary_rows,
    }
    out = out_dir / "scores_attribution_graph.json"
    out.write_text(json.dumps(scores_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n写入 {out}")

    sum_csv = out_dir / "A5_summary.csv"
    with open(sum_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"写入 {sum_csv}")
    n_ok = sum(1 for r in summary_rows if r.get("status") == "ok")
    print(f"完成 {n_ok}/{len(prompts)} 条，总耗时 {(time.time()-t_all)/60:.0f} 分钟")


def compute_graph_scores_safe(graph):
    try:
        from circuit_tracer.graph import compute_graph_scores
        return compute_graph_scores(graph)
    except Exception:
        return float("nan"), float("nan")


if __name__ == "__main__":
    main()
