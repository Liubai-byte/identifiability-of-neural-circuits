"""三个条件（EN / ZH / ZH-EN）的特征级重叠。

核心设计：
  EN vs ZH-EN —— 名字 token 完全相同，差异只剩"框架语言"
  EN vs ZH    —— 名字与框架都不同，是原来的对照
  若 EN-ZH-EN 明显高于 EN-ZH，说明 09 里的低重叠主要来自名字字符集，
  而非语言层面的机制差异。

额外做"名字特征追踪"：EN 中主导 token 是某个英文名的特征，
在 ZH-EN 里是否仍然排得高（同一名字 → 同一 token → 同一特征身份）。
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path("artifacts/crosslingual")
SKIP_LAYERS = {25}          # 07 / 09 / 10a 三处证据都指向 L25 不可靠


def load(tag: str):
    run = BASE / f"run_{tag}"
    files = sorted(run.glob(f"A4_long_{tag}_*.csv"))
    if not files:
        raise FileNotFoundError(f"{run} 没有 A4_long_{tag}_*.csv")
    total, toks = defaultdict(float), defaultdict(Counter)
    for f in files:
        with f.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["score_type"] != "abs_sum":
                    continue
                if row["is_error_node"].strip().lower() == "true":
                    continue
                fi = int(row["feature_index"])
                layer = int(row["layer"])
                if fi < 0 or layer in SKIP_LAYERS:
                    continue
                key = (layer, fi)
                total[key] += float(row["score"])
                toks[key][row["token_str"]] += 1
    n = len(files)
    print(f"[{tag}] {n} 条 prompt → {len(total)} 个 (layer, feature)")
    return {k: v / n for k, v in total.items()}, toks


def topk(d, k):
    return sorted(d, key=lambda u: -d[u])[:k]


def jaccard(a, b, k):
    ta, tb = set(topk(a, k)), set(topk(b, k))
    return len(ta & tb) / len(ta | tb) if ta | tb else 0.0, len(ta & tb)


def perm_p(a, b, k, n_perm=2000, seed=0):
    obs, _ = jaccard(a, b, k)
    keys = sorted(set(a) | set(b))
    av = {u: a.get(u, 0.0) for u in keys}
    bv = {u: b.get(u, 0.0) for u in keys}
    rng = random.Random(seed)
    null = []
    for _ in range(n_perm):
        perm = list(bv.values()); rng.shuffle(perm)
        null.append(jaccard(av, dict(zip(keys, perm)), k)[0])
    return obs, (sum(x >= obs for x in null) + 1) / (n_perm + 1), sum(null) / len(null)


def main(k: int, n_perm: int):
    runs = {t: load(t) for t in ("en", "zh", "zh_enname")}

    print(f"\n=== 特征级 top-{k} Jaccard（已排除 L25）===")
    for a, b in (("en", "zh_enname"), ("en", "zh"), ("zh", "zh_enname")):
        obs, p, nm = perm_p(runs[a][0], runs[b][0], k, n_perm)
        _, n_sh = jaccard(runs[a][0], runs[b][0], k)
        print(f"  {a:>10} vs {b:<10}: J={obs:.4f}  共享={n_sh:>2}/{k}  "
              f"零分布={nm:.4f}  p={p:.4f}")

    # 名字特征追踪
    print(f"\n=== 名字特征追踪（EN 中主导 token 为英文名的特征）===")
    en, en_tok = runs["en"]
    en_names = {"Mary","John","Sarah","Tom","Alice","Bob","Anna","David","Emma","Jack",
                "Lucy","Mark","Kate","Paul","Jane","Mike","Lily","Ben","Grace","Sam"}
    name_feats = [u for u in en if en_tok[u] and en_tok[u].most_common(1)[0][0].strip() in en_names]
    print(f"EN 中名字类特征总数: {len(name_feats)}")

    for tag in ("zh", "zh_enname"):
        other, o_tok = runs[tag]
        keys = sorted(set(en) | set(other))
        en_v = {u: en.get(u, 0.0) for u in keys}
        o_v = {u: other.get(u, 0.0) for u in keys}
        en_rank = {u: i for i, u in enumerate(sorted(keys, key=lambda x: -en_v[x]))}
        o_rank = {u: i for i, u in enumerate(sorted(keys, key=lambda x: -o_v[x]))}
        top50_en = set(sorted(keys, key=lambda x: -en_v[x])[:50])
        hit = [u for u in name_feats if u in top50_en]
        if not hit:
            print(f"  {tag}: EN 名字特征没有进入 EN top-50，跳过")
            continue
        in_top50 = sum(1 for u in hit if u in set(sorted(keys, key=lambda x: -o_v[x])[:50]))
        in_top200 = sum(1 for u in hit if o_rank[u] < 200)
        print(f"  {tag}: EN top-50 里的名字特征 {len(hit)} 个 → "
              f"{tag} top-50 命中 {in_top50}，top-200 命中 {in_top200}")
        for u in hit[:6]:
            print(f"    L{u[0]}#{u[1]} ({en_tok[u].most_common(1)[0][0]!r}) "
                  f"EN_rank={en_rank[u]:>3} {tag}_rank={o_rank[u]:>4} "
                  f"{tag}_tok={o_tok.get(u, Counter()).most_common(1)[0][0] if o_tok.get(u) else '-'!r}")

    (BASE / "feature_overlap_three.json").write_text(json.dumps({
        "k": k, "excluded_layers": sorted(SKIP_LAYERS),
        "pairs": {f"{a}_vs_{b}": dict(
            jaccard=jaccard(runs[a][0], runs[b][0], k)[0],
            p=perm_p(runs[a][0], runs[b][0], k, n_perm)[1])
            for a, b in (("en", "zh_enname"), ("en", "zh"), ("zh", "zh_enname"))},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {BASE / 'feature_overlap_three.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--n_perm", type=int, default=2000)
    a = ap.parse_args()
    main(a.k, a.n_perm)
