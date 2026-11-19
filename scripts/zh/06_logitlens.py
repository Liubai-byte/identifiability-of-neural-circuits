"""逐层 logit lens：比对中英文在答案位置的 logp(IO)-logp(S) 轨迹，
看是否共享同一中间计算签名（IOI 的 S-inhibition：中层抬升、后层压回）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_pairs, answer_tokens, load_model, render, single_id

BASE = Path("artifacts/crosslingual")
N = 100


def curve(model, tok, lang: str, n: int = N):
    """每层在答案位置的 logp(IO) - logp(S)。

    用 log_softmax 而非原始 logits：Gemma-2 末端有 soft-cap，绝对数值不可跨语言比，
    但相对差在 soft-cap 下仍单调，用来比曲线形状是安全的。
    """
    recs = build_pairs(lang, n=n, seed=0)
    n_layers = model.cfg.n_layers
    acc = torch.zeros(n_layers)
    with torch.inference_mode():
        for rec in recs:
            t = model.to_tokens(render(lang, rec), prepend_bos=True)
            io, s = answer_tokens(lang, rec)
            iid, sid = single_id(tok, io), single_id(tok, s)
            ans = int(t.shape[-1]) - 1
            _, cache = model.run_with_cache(
                t, names_filter=lambda nm: ".hook_resid_post" in nm)
            for l in range(n_layers):
                resid = cache[f"blocks.{l}.hook_resid_post"][:, ans:ans + 1, :]
                logp = torch.log_softmax(model.unembed(model.ln_final(resid)), dim=-1)
                acc[l] += float(logp[0, 0, iid] - logp[0, 0, sid])
    return (acc / len(recs)).tolist()


def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den if den else float("nan")


def summarize(seq):
    i = max(range(len(seq)), key=lambda k: seq[k])
    return i, seq[i], seq[-1], seq[i] - seq[-1]


def main():
    model, tok = load_model()
    curves = {lang: curve(model, tok, lang) for lang in ("en", "zh")}
    (BASE / "logitlens_curve.json").write_text(
        json.dumps(curves, indent=2), encoding="utf-8")

    print(f"{'layer':>5} {'EN logp(IO)-logp(S)':>21} {'ZH':>10}  形状")
    for l, (a, b) in enumerate(zip(curves["en"], curves["zh"])):
        bar = ("+" * min(24, max(0, int(a * 20)))) if a > 0 else ("-" * min(24, int(-a * 20)))
        print(f"{l:>5} {a:>+10.3f} {b:>+10.3f}  {bar}")

    print("\n形状摘要（峰值层 / 峰值 / 末层 / 抑制幅度）：")
    for lang in ("en", "zh"):
        i, pk, last, drop = summarize(curves[lang])
        print(f"  {lang}: L{i} ({pk:+.3f}) → 末层 {last:+.3f}，抑制幅度 {drop:.3f}")
    print(f"\n曲线 Pearson = {pearson(curves['en'], curves['zh']):+.3f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        for name, c in (("EN", curves["en"]), ("ZH", curves["zh"])):
            ax.plot(range(len(c)), c, marker="o", ms=3, label=name)
        ax.axhline(0, lw=0.8, color="gray")
        ax.set_xlabel("layer")
        ax.set_ylabel("logp(IO) - logp(S) at answer position")
        ax.set_title("Logit lens: IOI name-signal trajectory")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        out = BASE / "logitlens_curve.png"
        fig.savefig(out, dpi=150)
        print(f"图写入 {out}")
    except Exception as e:
        print("（画图跳过）", type(e).__name__, e)


if __name__ == "__main__":
    main()
