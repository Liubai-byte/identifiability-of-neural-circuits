"""注意力模式检验：给 11a 的头贴功能标签，与 patching 相互独立。

对每个头，统计末位（END）的注意力分配：
  IO  : END→IO 权重      高 → name mover（把 IO 名字搬到末位）
  S   : END→S1+S2 权重   高 → negative name mover（复制的是主语）
  dup : S2→S1 权重       高 → duplicate-token 型（记住"S 出现过"）
头编号与语言无关（同一套模型权重），三种语言可以直接比较同一批头。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "zh"))
from common import build_pairs, load_model, render  # noqa: E402

BASE = ROOT / "artifacts" / "crosslingual"
N = 100
K = 12
LANGS = ["en", "zh_enname", "zh"]


def get_recs(lang: str) -> list[dict]:
    if lang == "zh_enname":
        out = []
        for r in build_pairs("en", n=N, seed=0):
            tail = r["id"].rsplit("_", 1)[-1]
            out.append(dict(r, id=f"zh_enname_{tail}", place=0, obj=0))
        return out
    return build_pairs(lang, n=N, seed=0)


def groups(lang: str) -> dict[str, int]:
    roles = json.loads((BASE / f"roles_{lang}.json").read_text(encoding="utf-8"))
    first = next(iter(roles.values()))
    return {g: first[g][0] for g in ("io", "s1", "s2")}


def main():
    model, _ = load_model()
    top = json.loads((BASE / "head_scores_en.json").read_text(encoding="utf-8"))["top_heads"][:K]
    heads = [(int(k[1:k.index("H")]), int(k[k.index("H") + 1:])) for k in top]
    hook_names = {f"blocks.{l}.attn.hook_pattern" for l, _ in heads}

    table: dict[str, dict] = {}
    for lang in LANGS:
        toks = model.to_tokens([render(lang, r) for r in get_recs(lang)], prepend_bos=True)
        end = int(toks.shape[1]) - 1
        g = groups(lang)
        with torch.inference_mode():
            _, cache = model.run_with_cache(toks, names_filter=lambda nm: nm in hook_names)
        for l, h in heads:
            pat = cache[f"blocks.{l}.attn.hook_pattern"][:, h]   # [batch, q, k]
            row = table.setdefault(f"L{l}H{h}", {})
            row[lang] = dict(
                IO=float(pat[:, end, g["io"]].mean()),
                S=float((pat[:, end, g["s1"]] + pat[:, end, g["s2"]]).mean()),
                dup=float(pat[:, g["s2"], g["s1"]].mean()),
            )
        del cache

    print(f"{'head':>8} | " + " | ".join(f"{l:^20}" for l in LANGS))
    print(f"{'':>8} | " + " | ".join(f"{'IO':>6} {'S':>6} {'dup':>6}" for _ in LANGS))
    for name, row in table.items():
        cells = " | ".join(
            f"{row[l]['IO']:>6.2f} {row[l]['S']:>6.2f} {row[l]['dup']:>6.2f}" for l in LANGS)
        print(f"{name:>8} | {cells}")

    print("\n功能标签（以 EN 为准，阈值仅作提示）：")
    for name, row in table.items():
        e = row["en"]
        if e["IO"] >= 0.2 and e["IO"] > e["S"]:
            lab = "name-mover(+)"
        elif e["S"] >= 0.2 and e["S"] > e["IO"]:
            lab = "negative-NM（复制 S）"
        elif e["dup"] >= 0.3:
            lab = "duplicate-like"
        else:
            lab = "-"
        print(f"  {name:>8}: {lab}")

    (BASE / "head_attention.json").write_text(
        json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {BASE / 'head_attention.json'}")


if __name__ == "__main__":
    main()
