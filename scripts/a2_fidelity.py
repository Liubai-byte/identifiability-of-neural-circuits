"""A2：replacement model 保真度量化。

口径（对齐 circuit-tracer 实际 API，非照搬任务书字面）：
- A2.3 误差占比：error = mlp_out - reconstruction，比值 = ||error|| / ||mlp_out||（按层/按位置）
- A2.1/A2.2 替换 logits：逐层把 hook_mlp_out 换成 transcoder 重建（顺序替换，处理 CLT 跨层写），
  再比较原模型 vs 替换模型的最终 logits 与 logit_diff。
- A2.4：记录 cfg.output_logits_soft_cap。

用法:
    python scripts/a2_fidelity.py --out_dir artifacts --seed 0 --n_samples 10

产物:
    artifacts/A2_fidelity.csv
"""
from __future__ import annotations

import argparse
import csv
import time
from functools import partial
from pathlib import Path

import torch

from circuit_tracer.replacement_model import ReplacementModel

MODEL = "google/gemma-2-2b"
CLT = "mntss/clt-gemma-2-2b-426k"

# 10 条 IOI clean prompt：(clean, answer_token, incorrect_token)
IOI = [
    ("When Mary and John went to the store, John gave a drink to", " Mary", " John"),
    ("When Sarah and Tom went to the park, Tom gave a ball to", " Sarah", " Tom"),
    ("When Alice and Bob went to the office, Bob gave a letter to", " Alice", " Bob"),
    ("When Emma and Jack went to the school, Jack gave a book to", " Emma", " Jack"),
    ("When Lucy and Mark went to the market, Mark gave a gift to", " Lucy", " Mark"),
    ("When Kate and Paul went to the station, Paul gave a ticket to", " Kate", " Paul"),
    ("When Jane and Mike went to the bank, Mike gave a bag to", " Jane", " Mike"),
    ("When Lily and Ben went to the library, Ben gave a note to", " Lily", " Ben"),
    ("When Grace and Sam went to the museum, Sam gave a key to", " Grace", " Sam"),
    ("When Hannah and Peter went to the cafe, Peter gave a phone to", " Hannah", " Peter"),
]


def replacement_logits(model, tokens: torch.Tensor) -> torch.Tensor:
    """顺序替换前向：每层 hook_mlp_out 用 transcoder 重建替换，返回最终 logits。"""
    n_layers = model.cfg.n_layers
    recon_contrib: list[torch.Tensor | None] = [None] * n_layers

    def encode_acc(x, hook, layer):
        f = model.transcoders.encode_layer(x, layer)  # [batch, n_pos, d_trans]
        W_dec = model.transcoders._get_decoder_vectors(layer)  # [d_trans, n_layers-layer, d_model]
        contribs = torch.einsum("bpf,fod->bpod", f, W_dec)  # [batch, n_pos, n_layers-layer, d_model]
        for j in range(layer, n_layers):
            c = contribs[:, :, j - layer]
            recon_contrib[j] = c if recon_contrib[j] is None else recon_contrib[j] + c
        return x

    def replace_out(mlp_out, hook, layer):
        return model.transcoders.b_dec[layer] + recon_contrib[layer]

    hooks = [(f"blocks.{l}.hook_resid_mid", partial(encode_acc, layer=l)) for l in range(n_layers)]
    hooks += [(f"blocks.{l}.hook_mlp_out", partial(replace_out, layer=l)) for l in range(n_layers)]
    with model.hooks(hooks):
        logits = model(tokens)
    return logits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="artifacts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clt", default=CLT)
    ap.add_argument("--n_samples", type=int, default=10)
    ap.add_argument("--start", type=int, default=0, help="从第几条 IOI 样本开始（补跑用，0 基）")
    ap.add_argument("--append", action="store_true", help="追加到已有 A2_fidelity.csv 而非覆盖")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    t0 = time.time()
    print(f"加载模型 {MODEL} + CLT {args.clt}（bf16, cpu）...")
    model = ReplacementModel.from_pretrained(
        MODEL, args.clt, backend="transformerlens", dtype=torch.bfloat16
    )
    print(f"加载完成，耗时 {time.time()-t0:.1f}s")
    print(f"n_layers={model.cfg.n_layers}  d_model={model.cfg.d_model}  "
          f"softcap={model.cfg.output_logits_soft_cap}  n_features/layer={model.transcoders.d_transcoder}")

    rows = []
    for i, (clean, ans, inc) in enumerate(IOI[args.start : args.start + args.n_samples]):
        gid = args.start + i
        t = time.time()
        tokens = model.ensure_tokenized(clean)
        n_pos = tokens.shape[0]

        # ---- A2.3 / A2.4：误差占比 + softcap ----
        mlp_in_cache, mlp_in_hooks, _ = model.get_caching_hooks(
            lambda name: model.feature_input_hook in name
        )
        mlp_out_cache, mlp_out_hooks, _ = model.get_caching_hooks(
            lambda name: name.endswith(model.original_feature_output_hook)
        )
        model.run_with_hooks(tokens, fwd_hooks=mlp_in_hooks + mlp_out_hooks)
        mlp_in = torch.cat(list(mlp_in_cache.values()), dim=0)   # [n_layers, n_pos, d_model]
        mlp_out = torch.cat(list(mlp_out_cache.values()), dim=0)
        recon = model.transcoders.compute_attribution_components(
            mlp_in, model.zero_positions
        )["reconstruction"]
        error = mlp_out - recon
        err_ratio = (error.norm(dim=-1) / mlp_out.norm(dim=-1)).detach()  # [n_layers, n_pos]
        mean_err_ratio = float(err_ratio.mean().item())

        # ---- A2.1 / A2.2：原模型 vs 替换模型 logits ----
        with torch.no_grad():
            orig_logits = model(tokens)[0, -1]          # [vocab] 最后位置
            repl_logits = replacement_logits(model, tokens)[0, -1]
        max_abs_dlogit = float((repl_logits - orig_logits).abs().max().item())
        mean_abs_dlogit = float((repl_logits - orig_logits).abs().mean().item())
        argmax_agree = int(repl_logits.argmax() == orig_logits.argmax())

        ans_id = int(model.to_single_token(ans))
        inc_id = int(model.to_single_token(inc))
        ld_orig = float(orig_logits[ans_id] - orig_logits[inc_id])
        ld_repl = float(repl_logits[ans_id] - repl_logits[inc_id])
        d_logit_diff = ld_repl - ld_orig

        rows.append({
            "example_id": f"ioi_{gid:04d}",
            "n_pos": n_pos,
            "mean_err_ratio": mean_err_ratio,
            "max_abs_dlogit": max_abs_dlogit,
            "mean_abs_dlogit": mean_abs_dlogit,
            "argmax_agree": argmax_agree,
            "logit_diff_orig": ld_orig,
            "logit_diff_repl": ld_repl,
            "d_logit_diff": d_logit_diff,
            "softcap": model.cfg.output_logits_soft_cap,
            "wall_seconds": round(time.time() - t, 1),
        })
        print(f"[{gid+1}/{args.start+args.n_samples}] {clean[:40]}...  err_ratio={mean_err_ratio:.4f}  "
              f"max|Δlogit|={max_abs_dlogit:.4f}  d_logit_diff={d_logit_diff:.4f}  ({time.time()-t:.0f}s)")

    out_csv = out_dir / "A2_fidelity.csv"
    fieldnames = list(rows[0].keys())
    if args.append and out_csv.exists():
        existing = {r["example_id"]: r for r in csv.DictReader(open(out_csv, newline=""))}
        for r in rows:
            existing[r["example_id"]] = r
        merged = [existing[k] for k in sorted(existing)]
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(merged)
        print(f"\n追加 {len(rows)} 行 -> {out_csv}（共 {len(merged)} 行）")
    else:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        print(f"\n写入 {out_csv}")
    print(f"总耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
