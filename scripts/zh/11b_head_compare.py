"""比较 EN / ZH-EN / ZH 的 head 级回路。

三个指标：
  1. top-k 头的 Jaccard（回路是否由同一批头组成）
  2. 208 个头的 Spearman 排序相关（重要性的整体一致性）
  3. 层分布（top 头落在哪些层段）
另打印 EN 的 top 头在另两个条件下的排名，直观看迁移。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

BASE = Path("artifacts/crosslingual")
LANGS = ["en", "zh_enname", "zh"]


def load(lang: str) -> dict[str, float]:
    d = json.loads((BASE / f"head_scores_{lang}.json").read_text(encoding="utf-8"))
    return d["all_pos"]


def rank(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = rank(a), rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else 0.0


def layer_of(key: str) -> int:
    return int(key[1 : key.index("H")])


def main(k: int = 20, n_perm: int = 2000, seed: int = 0) -> None:
    sc = {l: load(l) for l in LANGS}
    keys = sorted(sc["en"], key=layer_of)

    print(f"{'':>12} " + " ".join(f"{l:>12}" for l in LANGS))
    for lang in LANGS:
        top = sorted(keys, key=lambda x: -sc[lang][x])[:15]
        print(f"{lang:>12}: " + ", ".join(top))

    print(f"\n=== top-{k} 头 Jaccard ===")
    rng = random.Random(seed)
    for i in range(len(LANGS)):
        for j in range(i + 1, len(LANGS)):
            A, B = LANGS[i], LANGS[j]
            ta = set(sorted(keys, key=lambda x: -sc[A][x])[:k])
            tb = set(sorted(keys, key=lambda x: -sc[B][x])[:k])
            obs = len(ta & tb) / len(ta | tb)
            va = [sc[A][x] for x in keys]
            vb = [sc[B][x] for x in keys]
            rho = spearman(va, vb)
            null = []
            for _ in range(n_perm):
                perm = vb[:]
                rng.shuffle(perm)
                null.append(spearman(va, perm))
            p = (sum(x >= rho for x in null) + 1) / (n_perm + 1)
            print(f"  {A:>10} vs {B:<10} J={obs:.4f} 共享={len(ta & tb):>2}/{k}  "
                  f"rho={rho:+.3f}  p={p:.4f}")

    print(f"\n=== EN top-15 头在另两组里的排名（共 {len(keys)} 个头）===")
    top_en = sorted(keys, key=lambda x: -sc["en"][x])[:15]
    rank_tbl = {l: {x: r + 1 for r, x in enumerate(sorted(keys, key=lambda y: -sc[l][y]))}
                for l in LANGS}
    print(f"{'head':>9} {'EN':>5} {'ZH-EN':>7} {'ZH':>6}")
    for h in top_en:
        print(f"{h:>9} {rank_tbl['en'][h]:>5} {rank_tbl['zh_enname'][h]:>7} "
              f"{rank_tbl['zh'][h]:>6}")

    print("\n=== top-10 头的层分布 ===")
    for lang in LANGS:
        top = sorted(keys, key=lambda x: -sc[lang][x])[:10]
        ls = sorted(layer_of(h) for h in top)
        print(f"  {lang:>10}: {ls}")


if __name__ == "__main__":
    main()
