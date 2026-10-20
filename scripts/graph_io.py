"""Graph 的 JSON 序列化 + A4 长表转换（A3 保存、A4/A5 共用）。

节点顺序（circuit-tracer 约定，列 = 源节点）：
  [0, n_selected)                  selected features
  [n_selected, +n_layers*n_pos)    error nodes (layer-major)
  [.., +n_pos)                     token/embed nodes
  [-n_logits:]                     logit nodes
"""
from __future__ import annotations

import json
from pathlib import Path


def save_graph_json(graph, path, answer_id=None, incorrect_id=None, tokenizer=None) -> dict:
    d = {
        "input_string": graph.input_string,
        "input_tokens": graph.input_tokens.cpu().tolist(),
        "n_layers": graph.cfg.n_layers,
        "n_pos": graph.n_pos,
        "active_features": graph.active_features.cpu().tolist(),
        "selected_features": graph.selected_features.cpu().tolist(),
        "activation_values": graph.activation_values.cpu().tolist(),
        "adjacency_matrix": graph.adjacency_matrix.cpu().tolist(),
        "logit_targets": [{"token_str": t.token_str, "vocab_idx": t.vocab_idx}
                          for t in graph.logit_targets],
        "logit_probabilities": graph.logit_probabilities.cpu().tolist(),
        "scan_name": graph.scan_name,
        "answer_id": answer_id,
        "incorrect_id": incorrect_id,
    }
    if tokenizer is not None:
        d["token_strs"] = [tokenizer.decode([t]) for t in d["input_tokens"]]
    Path(path).write_text(json.dumps(d), encoding="utf-8")
    return d


def load_graph_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def graph_to_long_table(g: dict, example_id: str) -> list[dict]:
    """把图转成统一单元长表。返回 records，每行含两种 score_type。

    关键映射假设（§10 问题2，待人工确认）：layer = feature 的读取层（= 首个写入层）。
    CLT 是一读多写，这里默认归到读取层，不拆散到 L..25。
    """
    n_layers = g["n_layers"]
    n_pos = g["n_pos"]
    active = g["active_features"]
    selected = g["selected_features"]
    adj = g["adjacency_matrix"]
    n_selected = len(selected)
    n_logits = len(g["logit_targets"])
    N = len(adj)
    logit_row = N - n_logits  # 单 logit_diff target 时 = N-1

    # token 字符串
    token_strs = g.get("token_strs")
    if token_strs is None:
        # 需要外部传入 tokenizer 解码；这里回退为 token id
        token_strs = [f"tok{i}" for i in g["input_tokens"]]

    records = []

    def add_node(layer, pos, feat_idx, is_error, col):
        signed = adj[logit_row][col]
        records.append({
            "method": "attribution_graph",
            "example_id": example_id,
            "layer": layer,
            "position": pos,
            "token_str": token_strs[pos],
            "feature_index": feat_idx,
            "score": signed,
            "score_type": "signed_sum",
            "is_error_node": is_error,
        })
        records.append({
            "method": "attribution_graph",
            "example_id": example_id,
            "layer": layer,
            "position": pos,
            "token_str": token_strs[pos],
            "feature_index": feat_idx,
            "score": abs(signed),
            "score_type": "abs_sum",
            "is_error_node": is_error,
        })

    # feature nodes
    for i in range(n_selected):
        layer, pos, feat_idx = active[selected[i]]
        add_node(layer, pos, feat_idx, False, i)

    # error nodes
    for L in range(n_layers):
        for p in range(n_pos):
            col = n_selected + L * n_pos + p
            add_node(L, p, -1, True, col)

    return records
