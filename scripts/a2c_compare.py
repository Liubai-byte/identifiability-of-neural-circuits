"""A2C：426k vs 2.5M 逐层重建质量对比。

对 ioi_0000 一条样本，逐层算 cos(CLT 重建, 原始 hook_mlp_out) + A2 口径 err_ratio。

用法（分别跑两个 CLT，各产一个 JSON，再并排对比）：
    python scripts/a2c_compare.py --clt mntss/clt-gemma-2-2b-426k --out_dir artifacts
    python scripts/a2c_compare.py --clt mntss/clt-gemma-2-2b-2.5M --out_dir artifacts

产物：artifacts/A2C_<repo短名>.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # 纯 CPU

import torch

from circuit_tracer.replacement_model import ReplacementModel

MODEL = "google/gemma-2-2b"
PROMPT = "When Mary and John went to the store, John gave a drink to"  # ioi_0000


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.reshape(-1).float()
    b = b.reshape(-1).float()
    denom = a.norm() * b.norm()
    return float((a @ b) / (denom + 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clt", default="mntss/clt-gemma-2-2b-426k")
    ap.add_argument("--out_dir", default="artifacts")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    print(f"加载 {MODEL} + {args.clt} ...", flush=True)
    t0 = time.time()
    model = ReplacementModel.from_pretrained(MODEL, args.clt, dtype=torch.bfloat16)
    print(f"加载完成 {time.time()-t0:.0f}s  d_transcoder={model.transcoders.d_transcoder}", flush=True)

    tokens = model.ensure_tokenized(PROMPT)
    n_layers = model.cfg.n_layers
    n_pos = tokens.shape[0]

    mlp_in_cache, mlp_in_hooks, _ = model.get_caching_hooks(
        lambda n: model.feature_input_hook in n)
    mlp_out_cache, mlp_out_hooks, _ = model.get_caching_hooks(
        lambda n: n.endswith(model.original_feature_output_hook))
    model.run_with_hooks(tokens, fwd_hooks=mlp_in_hooks + mlp_out_hooks)
    mlp_in = torch.cat(list(mlp_in_cache.values()), dim=0)    # [n_layers, n_pos, d_model]
    mlp_out = torch.cat(list(mlp_out_cache.values()), dim=0)

    comp = model.transcoders.compute_attribution_components(mlp_in, model.zero_positions)
    recon = comp["reconstruction"]                             # [n_layers, n_pos, d_model] 含 b_dec

    layer_cos: list[float] = []
    layer_err: list[float] = []
    for L in range(n_layers):
        # cos 排除 BOS（官方 recon 在 BOS 的 feature 激活被 zero，会失真）
        layer_cos.append(cos_sim(recon[L, 1:], mlp_out[L, 1:]))
        # err_ratio 用 A2 口径（含所有位置，逐位置 norm 比值再按位置平均）
        e = (mlp_out[L] - recon[L]).norm(dim=-1) / mlp_out[L].norm(dim=-1)
        layer_err.append(float(e.mean()))

    result = {
        "clt": args.clt,
        "model": MODEL,
        "n_layers": n_layers,
        "n_pos": n_pos,
        "d_transcoder": int(model.transcoders.d_transcoder),
        "layer_cos": layer_cos,
        "mean_cos": float(sum(layer_cos) / len(layer_cos)),
        "layer_err_ratio": layer_err,
        "mean_err_ratio": float(sum(layer_err) / len(layer_err)),
    }

    out = out_dir / f"A2C_{args.clt.split('/')[-1]}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"mean_cos={result['mean_cos']:.4f}  mean_err_ratio={result['mean_err_ratio']:.4f}")
    print(f"layer_cos (0..25): {[round(c, 3) for c in layer_cos]}")
    print(f"\n写入 {out}")


if __name__ == "__main__":
    main()
