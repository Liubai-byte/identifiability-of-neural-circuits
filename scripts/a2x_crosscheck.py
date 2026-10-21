"""A2X：交叉验证替换模型 logits，判定 a2_fidelity.py 手写 hook 是否有 bug。

关键改动：手写 hook 用稀疏重建（ReLU 后只处理非零 feature），数值等价于 dense 版但快两个数量级。
对比项：
1. 手写版 reconstruction vs circuit-tracer 官方 compute_attribution_components 重建（判手写重建是否有 bug）
2. ReplacementModel 普通前向（direct）vs 手写 hook（handwritten）的 logits
"""
from __future__ import annotations

import argparse
import json
import os
import time
from functools import partial
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # 纯 CPU

import torch

from circuit_tracer.replacement_model import ReplacementModel

MODEL = "google/gemma-2-2b"
CLT = "mntss/clt-gemma-2-2b-426k"

IOI = [
    ("When Mary and John went to the store, John gave a drink to", " Mary", " John"),
    ("When Sarah and Tom went to the park, Tom gave a ball to", " Sarah", " Tom"),
    ("When Alice and Bob went to the office, Bob gave a letter to", " Alice", " Bob"),
]


def replacement_logits_sparse(model, tokens, record_recon=None):
    """稀疏版手写 hook：逐层用 transcoder 重建替换 hook_mlp_out（CLT 跨层写）。"""
    n_layers = model.cfg.n_layers
    n_pos = tokens.shape[0]
    recon_contrib: list[torch.Tensor | None] = [None] * n_layers

    def encode_acc(x, hook, layer):
        x2 = x.squeeze(0)                                # [n_pos, d_model]
        f = model.transcoders.encode_layer(x2, layer)    # [n_pos, d_trans]（ReLU 后）
        nz = (f != 0).nonzero()                          # [n_nz, 2] (pos, feat)
        if nz.shape[0] == 0:
            return x
        p_i = nz[:, 0]
        f_i = nz[:, 1]
        acts = f[p_i, f_i]                               # [n_nz]
        W_dec_sel = model.transcoders._get_decoder_vectors(layer, feat_ids=f_i.cpu())
        contribs = acts[:, None, None] * W_dec_sel       # [n_nz, n_out, d_model]
        for o in range(contribs.shape[1]):
            j = layer + o
            if recon_contrib[j] is None:
                recon_contrib[j] = torch.zeros(
                    n_pos, model.cfg.d_model, dtype=x.dtype, device=x.device)
            recon_contrib[j].index_add_(0, p_i, contribs[:, o, :])
        return x

    def replace_out(mlp_out, hook, layer):
        return (model.transcoders.b_dec[layer] + recon_contrib[layer]).unsqueeze(0)

    hooks = [(f"blocks.{l}.hook_resid_mid", partial(encode_acc, layer=l)) for l in range(n_layers)]
    hooks += [(f"blocks.{l}.hook_mlp_out", partial(replace_out, layer=l)) for l in range(n_layers)]
    with model.hooks(hooks):
        logits = model(tokens)

    if record_recon is not None:
        rec = torch.stack([model.transcoders.b_dec[l] + recon_contrib[l] for l in range(n_layers)])
        record_recon.append(rec)  # [n_layers, n_pos, d_model]
    return logits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="artifacts")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    print(f"加载 {MODEL} + {CLT} ...", flush=True)
    model = ReplacementModel.from_pretrained(MODEL, CLT, dtype=torch.bfloat16)
    print(f"skip_transcoder={model.skip_transcoder}  feature_input={model.feature_input_hook}  "
          f"original_output={model.original_feature_output_hook}", flush=True)

    results = []
    for i, (clean, ans, inc) in enumerate(IOI):
        t = time.time()
        tokens = model.ensure_tokenized(clean)
        n_pos = tokens.shape[0]
        ans_id = int(model.to_single_token(ans))
        inc_id = int(model.to_single_token(inc))

        # 官方重建（前向 cache mlp_in/mlp_out，稀疏）
        mlp_in_cache, mlp_in_hooks, _ = model.get_caching_hooks(
            lambda n: model.feature_input_hook in n)
        mlp_out_cache, mlp_out_hooks, _ = model.get_caching_hooks(
            lambda n: n.endswith(model.original_feature_output_hook))
        direct = model.run_with_hooks(tokens, fwd_hooks=mlp_in_hooks + mlp_out_hooks)
        mlp_in = torch.cat(list(mlp_in_cache.values()), dim=0)
        mlp_out = torch.cat(list(mlp_out_cache.values()), dim=0)
        comp = model.transcoders.compute_attribution_components(mlp_in, model.zero_positions)
        recon_official = comp["reconstruction"]
        err_ratio = (mlp_out - recon_official).norm(dim=-1) / mlp_out.norm(dim=-1)

        # 手写 hook 前向（稀疏版）
        record_recon: list[torch.Tensor] = []
        with torch.no_grad():
            handwritten = replacement_logits_sparse(model, tokens, record_recon)[0, -1].float()
        recon_hand = record_recon[0]  # [n_layers, n_pos, d_model]

        direct_last = direct[0, -1].float()

        # 重建对比（手写 vs 官方），区分 BOS（官方 zero 了 BOS，手写没 zero）
        recon_delta = (recon_hand - recon_official).norm(dim=-1)
        non_bos = recon_delta[:, 1:] if n_pos > 1 else recon_delta

        d = direct_last - handwritten
        results.append({
            "example_id": f"ioi_{i:04d}",
            "n_pos": n_pos,
            "logit_diff_direct": float(direct_last[ans_id] - direct_last[inc_id]),
            "logit_diff_handwritten": float(handwritten[ans_id] - handwritten[inc_id]),
            "argmax_direct_token": model.tokenizer.decode([int(direct_last.argmax())]),
            "argmax_handwritten_token": model.tokenizer.decode([int(handwritten.argmax())]),
            "argmax_agree": int(direct_last.argmax() == handwritten.argmax()),
            "max_abs_delta_logits": float(d.abs().max()),
            "mean_abs_delta_logits": float(d.abs().mean()),
            "recon_max_delta_all": float(recon_delta.max()),
            "recon_max_delta_nonbos": float(non_bos.max()),
            "recon_mean_delta_nonbos": float(non_bos.mean()),
            "mean_err_ratio": float(err_ratio.mean()),
            "wall_seconds": round(time.time() - t, 1),
        })
        r = results[-1]
        print(f"[{i}] ld_direct={r['logit_diff_direct']:+.3f}  ld_hand={r['logit_diff_handwritten']:+.3f}  "
              f"maxΔlogit={r['max_abs_delta_logits']:.3f}  reconΔ非BOS={r['recon_max_delta_nonbos']:.2e}  "
              f"err_ratio={r['mean_err_ratio']:.4f}  ({time.time()-t:.0f}s)", flush=True)

    out = out_dir / "A2X_crosscheck.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n写入 {out}")


if __name__ == "__main__":
    main()
