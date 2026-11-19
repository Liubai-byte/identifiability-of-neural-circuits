"""比较中英文归因图：映射到 (layer, role)，算 Jaccard / Spearman / 置换检验。"""
from __future__ import annotations

import json
import random
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROLES

BASE = Path("artifacts/crosslingual")


def load_scores(run_dir: Path, roles_path: Path):
    """→ {(layer, role): score}，role 分数取该角色所有 token 位置的均值。"""
    data = json.loads((run_dir / "scores_attribution_graph.json").read_text(encoding="utf-8"))
    roles = json.loads(roles_path.read_text(encoding="utf-8"))
    per_pos = {(r["layer"], r["token_position"]): r["score"]
               for r in data["component_scores"]}
    layers = sorted({k[0] for k in per_pos})

    # 同一语言单模板 → 每条 prompt 的角色位置相同，取第一条即可
    role_pos = next(iter(roles.values()))
    out = {}
    for layer, role in product(layers, ROLES):
        vals = [per_pos.get((layer, p), 0.0) for p in role_pos.get(role, [])]
        if vals:
            out[(layer, role)] = sum(vals) / len(vals)
    return out, layers


def rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else 0.0


def jaccard(sa, sb, k):
    ta = set(sorted(sa, key=lambda u: -sa[u])[:k])
    tb = set(sorted(sb, key=lambda u: -sb[u])[:k])
    return len(ta & tb) / len(ta | tb)


def main(k: int = 20, n_perm: int = 2000, seed: int = 0):
    en, layers = load_scores(BASE / "run_en", BASE / "roles_en.json")
    zh, _ = load_scores(BASE / "run_zh", BASE / "roles_zh.json")
    units = sorted(set(en) & set(zh))

    va = [en[u] for u in units]
    vb = [zh[u] for u in units]
    obs_j = jaccard(en, zh, k)
    obs_s = spearman(va, vb)

    rng = random.Random(seed)
    null_j, null_s = [], []
    for _ in range(n_perm):
        perm = vb[:]
        rng.shuffle(perm)
        fake = dict(zip(units, perm))
        null_j.append(jaccard(en, fake, k))
        null_s.append(spearman(va, perm))

    p_j = sum(x >= obs_j for x in null_j) / n_perm
    p_s = sum(x >= obs_s for x in null_s) / n_perm

    print(f"单模板对比：{len(units)} 个 (layer, role) 单元，{len(layers)} 层")
    print(f"top-{k} Jaccard = {obs_j:.4f}（置换零分布均值 {sum(null_j)/n_perm:.4f}, p = {p_j:.4f}）")
    print(f"整体 Spearman = {obs_s:.4f}（零分布均值 {sum(null_s)/n_perm:.4f}, p = {p_s:.4f}）")

    print("\n按角色看层间一致性（Spearman over layers）：")
    for role in ROLES:
        us = [u for u in units if u[1] == role]
        a = [en[u] for u in us]
        b = [zh[u] for u in us]
        print(f"  {role:7s} rho = {spearman(a, b):+.3f}")

    print("\n各自 top-10 单元：")
    for name, sc in (("EN", en), ("ZH", zh)):
        top = sorted(sc, key=lambda u: -sc[u])[:10]
        print(f"  {name}: " + ", ".join(f"L{l}/{r}" for l, r in top))

    (BASE / "compare.json").write_text(json.dumps(dict(
        units=len(units), jaccard=obs_j, p_jaccard=p_j,
        spearman=obs_s, p_spearman=p_s,
        top_en=[f"L{l}/{r}" for l, r in sorted(en, key=lambda u: -en[u])[:k]],
        top_zh=[f"L{l}/{r}" for l, r in sorted(zh, key=lambda u: -zh[u])[:k]],
    ), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
