"""三方 logit lens：EN / ZH / ZH-EN 的逐层 logp(IO)-logp(S) 轨迹。

不走 CLT，直接用原始 Gemma-2-2B，因此不受 replacement 0.433/0.531 的限制。
用来独立检验：中文框架下是否仍存在 IOI 的经典中间签名（中层抬升、后层压回）。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "zh"))
from common import answer_tokens, build_pairs, load_model, render, single_id  # noqa: E402

BASE = ROOT / "artifacts" / "crosslingual"
N = 100


def curve(model, tok, lang: str, n: int = N):
    recs = build_pairs(lang, n=n, seed=0)
    L = model.cfg.n_layers
    acc = torch.zeros(L)
    with torch.inference_mode():
        for rec in recs:
            t = model.to_tokens(render(lang, rec), prepend_bos=True)
            io, s = answer_tokens(lang, rec)
            iid, sid = single_id(tok, io), single_id(tok, s)
            ans = int(t.shape[-1]) - 1
            _, cache = model.run_with_cache(
                t, names_filter=lambda nm: ".hook_resid_post" in nm)
            for l in range(L):
                resid = cache[f"blocks.{l}.hook_resid_post"][:, ans:ans + 1, :]
                logp = torch.log_softmax(model.unembed(model.ln_final(resid)), dim=-1)
                acc[l] += float(logp[0, 0, iid] - logp[0, 0, sid])
    return (acc / len(recs)).tolist()


def pearson(a, b):
    n = len(a); ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))
    return num / den if den else float("nan")


def shape(seq):
    i = max(range(len(seq)), key=lambda k: seq[k])
    return i, seq[i], seq[-1], seq[i] - seq[-1]


def main():
    model, tok = load_model()
    langs = ("en", "zh", "zh_enname")
    curves = {l: curve(model, tok, l) for l in langs}
    (BASE / "logitlens_three.json").write_text(json.dumps(curves, indent=2), encoding="utf-8")

    print(f"{'L':>3} " + " ".join(f"{l:>11}" for l in langs))
    for i in range(len(curves["en"])):
        print(f"{i:>3} " + " ".join(f"{curves[l][i]:>+11.3f}" for l in langs))

    print("\n形状摘要（峰值层 / 峰值 / 末层 / 抑制幅度）：")
    for l in langs:
        i, pk, last, drop = shape(curves[l])
        print(f"  {l:>10}: L{i:>2} ({pk:+.3f}) → 末层 {last:+.3f}，抑制 {drop:.3f}")

    print(f"\n曲线相关: EN-ZH {pearson(curves['en'], curves['zh']):+.3f}  "
          f"EN-ZHEN {pearson(curves['en'], curves['zh_enname']):+.3f}  "
          f"ZH-ZHEN {pearson(curves['zh'], curves['zh_enname']):+.3f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        for l in langs:
            ax.plot(range(len(curves[l])), curves[l], marker="o", ms=3, label=l)
        ax.axhline(0, lw=0.8, color="gray")
        ax.set_xlabel("layer"); ax.set_ylabel("logp(IO) − logp(S) @ answer pos")
        ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
        out = BASE / "logitlens_three.png"
        fig.savefig(out, dpi=150)
        print(f"图写入 {out}")
    except Exception as e:
        print("（画图跳过）", type(e).__name__)


if __name__ == "__main__":
    main()
