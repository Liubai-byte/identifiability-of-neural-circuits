"""特征级回路重叠：直接用 A4 长表的 feature_index，不需要 --save_graphs。

A4 列：method, example_id, layer, position, token_str, feature_index,
       score, score_type, is_error_node
- score_type 实际取值 signed_sum / abs_sum（不是 abs）
- 只用 abs_sum，排除 is_error_node == True
- 每条 prompt 内同一 (layer, feature_index) 跨位置求和
- 跨 prompt 取均值

关键点：score 是邻接矩阵最后一行的直接效应，偏向后层。所以同时输出
层分布，避免把"层效应"误读成"特征身份一致"。
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path("artifacts/crosslingual")


def load(run_dir: Path, lang: str):
    files = sorted(run_dir.glob(f"A4_long_{lang}_*.csv"))
    if not files:
        raise FileNotFoundError(f"{run_dir} 下没有 A4_long_{lang}_*.csv")

    total = defaultdict(float)
    toks = defaultdict(Counter)
    layer_cnt = Counter()
    skipped_neg = 0

    for f in files:
        with f.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["score_type"] != "abs_sum":
                    continue
                if row["is_error_node"].strip().lower() == "true":
                    continue
                fi = int(row["feature_index"])
                if fi < 0:                  # token / embed 节点
                    skipped_neg += 1
                    continue
                key = (int(row["layer"]), fi)
                total[key] += float(row["score"])
                toks[key][row["token_str"]] += 1
                layer_cnt[int(row["layer"])] += 1

    n = len(files)
    print(f"[{lang}] {n} 条 prompt → {len(total)} 个 (layer, feature)"
          f"；跳过非特征节点行 {skipped_neg}")
    return {k: v / n for k, v in total.items()}, toks, layer_cnt


def topk(d: dict, k: int) -> list:
    return sorted(d, key=lambda u: -d[u])[:k]


def jaccard(a: dict, b: dict, k: int) -> float:
    ta, tb = set(topk(a, k)), set(topk(b, k))
    return len(ta & tb) / len(ta | tb) if ta | tb else 0.0


def top_tok(toks: dict, key) -> str:
    c = toks.get(key)
    return c.most_common(1)[0][0] if c else "-"


def main(k: int, n_perm: int, seed: int) -> None:
    en, en_tok, en_lay = load(BASE / "run_en", "en")
    zh, zh_tok, zh_lay = load(BASE / "run_zh", "zh")

    keys = sorted(set(en) | set(zh))
    en_u = {u: en.get(u, 0.0) for u in keys}
    zh_u = {u: zh.get(u, 0.0) for u in keys}

    obs = jaccard(en_u, zh_u, k)
    rng = random.Random(seed)
    null = []
    for _ in range(n_perm):
        perm = list(zh_u.values())
        rng.shuffle(perm)
        null.append(jaccard(en_u, dict(zip(keys, perm)), k))
    p = (sum(x >= obs for x in null) + 1) / (n_perm + 1)

    print(f"\ntop-{k} 特征级 Jaccard = {obs:.4f}"
          f"（零分布 {sum(null) / len(null):.4f}, p = {p:.4f}）")
    print(f"位置级 Jaccard 参照值 = 0.4815（02_compare 的结果）")

    shared = set(topk(en_u, k)) & set(topk(zh_u, k))
    print(f"共享特征数 = {len(shared)} / {k}")

    print(f"\nEN top-15: " + ", ".join(
        f"L{l}#{f}({top_tok(en_tok, (l, f))})" for l, f in topk(en_u, 15)))
    print(f"ZH top-15: " + ", ".join(
        f"L{l}#{f}({top_tok(zh_tok, (l, f))})" for l, f in topk(zh_u, 15)))

    print(f"\n共享 top 特征（两边都在前 {k}）:")
    for l, f in sorted(shared, key=lambda u: -(en_u[u] + zh_u[u]))[:20]:
        print(f"  L{l:>2} #{f:<6} EN={en_u[(l, f)]:.4f} "
              f"ZH={zh_u[(l, f)]:.4f}  EN_tok={top_tok(en_tok, (l, f))} "
              f"ZH_tok={top_tok(zh_tok, (l, f))}")

    print(f"\n层分布（特征节点行数占比）")
    tot = sum(en_lay.values()) + sum(zh_lay.values())
    for l in sorted(set(en_lay) | set(zh_lay)):
        e = en_lay.get(l, 0); z = zh_lay.get(l, 0)
        print(f"  L{l:>2}  EN={e:>6}  ZH={z:>6}")

    (BASE / "feature_overlap.json").write_text(json.dumps(dict(
        k=k, jaccard=obs, p=p, null_mean=sum(null) / len(null),
        n_units=len(keys), n_shared=len(shared),
        shared=[f"L{l}#{f}" for l, f in sorted(shared)],
        top_en=[f"L{l}#{f}" for l, f in topk(en_u, k)],
        top_zh=[f"L{l}#{f}" for l, f in topk(zh_u, k)],
    ), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {BASE / 'feature_overlap.json'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--n_perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.k, a.n_perm, a.seed)
