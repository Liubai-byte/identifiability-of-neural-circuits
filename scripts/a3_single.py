"""A3：单样本跑通 attribute()，产出原始图 JSON + 记录参数/耗时/图规模/位置映射。

用法:
    python scripts/a3_single.py --out_dir artifacts --seed 0 --max_feature_nodes 100

产物:
    artifacts/A3_graph_<example_id>.json
"""
from __future__ import annotations

import argparse
import resource
import sys
import time
from pathlib import Path

import torch

from circuit_tracer.replacement_model import ReplacementModel
from circuit_tracer.attribution.attribute_transformerlens import attribute
from circuit_tracer.attribution.targets import CustomTarget

import graph_io  # 同目录

MODEL = "google/gemma-2-2b"
CLT = "mntss/clt-gemma-2-2b-426k"

PROMPT = "When Mary and John went to the store, John gave a drink to"
ANSWER = " Mary"
INCORRECT = " John"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="artifacts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clt", default=CLT)
    ap.add_argument("--max_feature_nodes", type=int, default=100)
    ap.add_argument("--example_id", default="ioi_0000")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--answer", default=ANSWER)
    ap.add_argument("--incorrect", default=INCORRECT)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--offload", choices=["cpu", "disk", "None"], default="None")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    # 记录调用参数（原样，A3.2）
    params = {
        "model": MODEL, "transcoder_set": args.clt, "prompt": args.prompt,
        "answer_token": args.answer, "incorrect_token": args.incorrect,
        "seed": args.seed, "max_feature_nodes": args.max_feature_nodes,
        "batch_size": args.batch_size, "offload": args.offload,
        "desired_logit_prob": 0.95, "max_n_logits": 1,
    }

    print(f"加载模型 {MODEL} + {args.clt} ...")
    t_load = time.time()
    model = ReplacementModel.from_pretrained(MODEL, args.clt, dtype=torch.bfloat16)
    print(f"加载完成 {time.time()-t_load:.1f}s")

    # logit_diff 目标（自定义 unembed 方向 = W_U[answer] - W_U[incorrect]）
    ans_id = int(model.to_single_token(args.answer))
    inc_id = int(model.to_single_token(args.incorrect))
    vec = model.unembed.W_U[:, ans_id] - model.unembed.W_U[:, inc_id]
    targets = [CustomTarget(token_str=f"logit({args.answer})-logit({args.incorrect})", prob=1.0, vec=vec)]

    # 原模型 logit_diff（对照）
    tokens = model.ensure_tokenized(args.prompt)
    with torch.no_grad():
        orig = model(tokens)[0, -1]
    logit_diff_orig = float(orig[ans_id] - orig[inc_id])

    # attribute()
    t0 = time.time()
    offload = None if args.offload == "None" else args.offload
    graph = attribute(
        args.prompt, model,
        attribution_targets=targets,
        max_feature_nodes=args.max_feature_nodes,
        batch_size=args.batch_size,
        offload=offload,
        verbose=True,
    )
    wall = time.time() - t0

    # 峰值内存（macOS 单位字节 / Linux 单位 KB）
    _ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = _ru / 1024 if sys.platform == "linux" else _ru / 1024 / 1024

    # 图规模
    n_layers = graph.cfg.n_layers
    n_pos = graph.n_pos
    n_selected = len(graph.selected_features)
    n_logits = len(graph.logit_targets)
    adj = graph.adjacency_matrix
    n_nodes = adj.shape[0]
    n_edges = int((adj != 0).sum().item())
    feat_cols = list(range(n_selected))
    err_cols = list(range(n_selected, n_selected + n_layers * n_pos))
    logit_rows = list(range(n_nodes - n_logits, n_nodes))
    feat_to_logit = int((adj[logit_rows][:, feat_cols] != 0).sum().item())
    err_to_logit = int((adj[logit_rows][:, err_cols] != 0).sum().item())

    # 保存原始图 JSON
    gpath = out_dir / f"A3_graph_{args.example_id}.json"
    g = graph_io.save_graph_json(graph, gpath, answer_id=ans_id, incorrect_id=inc_id,
                                 tokenizer=model.tokenizer)
    g["params"] = params
    g["wall_seconds"] = wall
    g["peak_memory_mb"] = peak_mb
    g["logit_diff_original"] = logit_diff_orig
    gpath.write_text(__import__("json").dumps(g, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- 汇报（A3.3 / A3.4 / A3.5）----
    print("\n=== A3.2 调用参数 ===")
    for k, v in params.items():
        print(f"  {k} = {v!r}")

    print("\n=== A3.3 墙钟/内存/图规模 ===")
    print(f"  wall_time_s = {wall:.1f}")
    print(f"  peak_memory_mb = {peak_mb:.0f}")
    print(f"  n_nodes = {n_nodes}  n_edges = {n_edges}")
    print(f"  n_selected_features = {n_selected}  n_error_nodes = {n_layers*n_pos}  "
          f"n_token_nodes = {n_pos}  n_logit_nodes = {n_logits}")
    print(f"  feature->logit 边 = {feat_to_logit}  error->logit 边 = {err_to_logit}")

    print("\n=== A3.4 位置 -> token 映射（含 BOS 校验）===")
    bos_id = model.tokenizer.bos_token_id
    for p in range(n_pos):
        ts = model.tokenizer.decode([tokens[p]])
        tag = " <BOS>" if tokens[p].item() == bos_id else ""
        print(f"  position {p:2d} -> {ts!r}{tag}")
    print(f"  position 0 是否为 BOS: {tokens[0].item() == bos_id}  (bos_token_id={bos_id})")

    print("\n=== A3.5 目标 logit 节点 ===")
    for t in graph.logit_targets:
        print(f"  token_str = {t.token_str!r}  vocab_idx = {t.vocab_idx}")
    print(f"  logit_diff(原模型) = {logit_diff_orig:.4f}")

    print(f"\n产物: {gpath}")


if __name__ == "__main__":
    main()
