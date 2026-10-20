"""A1.2：实测判定 per-layer vs cross-layer（扰动第 L 层输入，观察哪些层输出变化）。

只下载单层权重（W_enc_L + W_dec_L），不全量下载（426k CLT 全量 28.5GB，无必要）。

用法:
    python scripts/a1_2_experiment.py --out_dir artifacts --seed 0 --layer 5

产物:
    artifacts/A1.2_experiment.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

CLT_REPO = "mntss/clt-gemma-2-2b-426k"
PLT_REPO = "mwhanna/gemma-scope-transcoders"


def perturb_test(name: str, W_enc: torch.Tensor, W_dec: torch.Tensor, seed: int) -> dict:
    """扰动读层输入 x，观察哪些输出层变化。返回 {n_out_layers, changed_layers, delta_norms}."""
    torch.manual_seed(seed)
    d_model = W_enc.shape[1]
    x0 = torch.randn(d_model, dtype=W_enc.dtype)
    delta = torch.randn(d_model, dtype=W_enc.dtype) * 0.05

    f0 = F.relu(x0 @ W_enc.T)
    f1 = F.relu((x0 + delta) @ W_enc.T)

    # W_dec: CLT 为 [d_trans, n_out, d_model]，PLT 为 [d_trans, d_model]
    if W_dec.ndim == 3:
        r0 = torch.einsum("f,fod->od", f0, W_dec)
        r1 = torch.einsum("f,fod->od", f1, W_dec)
        n_out = W_dec.shape[1]
    else:
        r0 = torch.einsum("f,fd->d", f0, W_dec)
        r1 = torch.einsum("f,fd->d", f1, W_dec)
        n_out = 1

    delta_norms = (r1 - r0).norm(dim=-1) if W_dec.ndim == 3 else (r1 - r0).norm().reshape(1)
    changed = int((delta_norms > 1e-6).sum().item())
    return {
        "name": name,
        "n_output_layers": n_out,
        "changed_output_layers": changed,
        "delta_norms": [float(x) for x in delta_norms.cpu().tolist()],
        "n_active_features_changed": int((f1 != f0).sum().item()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="artifacts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layer", type=int, default=5)
    args = ap.parse_args()
    L = args.layer

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    t0 = time.time()

    # ---- CLT（跨层）----
    t = time.time()
    enc_path = hf_hub_download(CLT_REPO, f"W_enc_{L}.safetensors")
    dec_path = hf_hub_download(CLT_REPO, f"W_dec_{L}.safetensors")
    W_enc = load_file(enc_path)[f"W_enc_{L}"]
    W_dec = load_file(dec_path)[f"W_dec_{L}"]
    clt = perturb_test(f"CLT (read layer {L})", W_enc, W_dec, args.seed)
    clt["repo"] = CLT_REPO
    clt["W_enc_shape"] = list(W_enc.shape)
    clt["W_dec_shape"] = list(W_dec.shape)
    clt["wall_seconds"] = round(time.time() - t, 1)
    results.append(clt)

    # ---- PLT（单层，对照）----
    t = time.time()
    st_path = hf_hub_download(PLT_REPO, f"layer_{L}.safetensors")
    st = load_file(st_path)
    keys = list(st.keys())
    # 按维度匹配 encoder/decoder（2D 是权重，1D 是 bias）
    enc_key = next(k for k in keys if "enc" in k.lower() and st[k].ndim == 2)
    dec_key = next(k for k in keys if "dec" in k.lower() and st[k].ndim == 2)
    plt = perturb_test(f"PLT (read layer {L})", st[enc_key], st[dec_key], args.seed)
    plt["repo"] = PLT_REPO
    plt["W_enc_shape"] = list(st[enc_key].shape)
    plt["W_dec_shape"] = list(st[dec_key].shape)
    plt["keys_sample"] = keys
    plt["wall_seconds"] = round(time.time() - t, 1)
    results.append(plt)

    results.append({"total_wall_seconds": round(time.time() - t0, 1)})

    out_path = out_dir / "A1.2_experiment.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"写入 {out_path}\n")
    for r in results:
        if "W_enc_shape" in r:
            print(f"[{r['name']}] W_enc{r['W_enc_shape']}  W_dec{r['W_dec_shape']}")
            print(f"    输出层数={r['n_output_layers']}  扰动后变化的输出层数={r['changed_output_layers']}")
            print(f"    → {'跨层（写多个后续层）' if r['n_output_layers'] > 1 else '单层（只写本层）'}")


if __name__ == "__main__":
    main()
