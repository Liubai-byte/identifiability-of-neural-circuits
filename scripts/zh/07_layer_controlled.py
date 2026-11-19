"""层内受控的回路相关：去掉"深度效应"后，中英文角色模式是否仍一致。

背景：位置级 Spearman=0.875 可能只是"两边都重视中后层"造成的。
做法：每层内部对 5 个角色做 z-score 再算相关；零模型在每层内部打乱 ZH 的角色标签。
"""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import ROLES  # noqa: E402

_spec = importlib.util.spec_from_file_location("compare02", HERE / "02_compare.py")
cmp02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cmp02)

BASE = Path("artifacts/crosslingual")


def zscore_by_layer(scores: dict, layer: int) -> dict:
    vals = [scores.get((layer, r), 0.0) for r in ROLES]
    m = sum(vals) / len(vals)
    sd = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
    return {r: (scores.get((layer, r), 0.0) - m) / sd for r in ROLES}


def main(n_perm: int = 2000, seed: int = 0) -> None:
    en, layers = cmp02.load_scores(BASE / "run_en", BASE / "roles_en.json")
    zh, _ = cmp02.load_scores(BASE / "run_zh", BASE / "roles_zh.json")
    units = sorted(set(en) & set(zh))

    zen = {l: zscore_by_layer(en, l) for l in layers}
    zzh = {l: zscore_by_layer(zh, l) for l in layers}

    # 1. 每层的角色剖面差（层内 z）：绝对值大 = 该层两语言的角色分工不同
    print("层内 z-score 剖面差 EN − ZH")
    print(f"{'layer':>5} " + " ".join(f"{r:>8}" for r in ROLES))
    for l in layers:
        print(f"{l:>5} " + " ".join(f"{zen[l][r] - zzh[l][r]:>+8.2f}" for r in ROLES))

    # 2. 整体相关：原始 vs 层内 z
    raw_rho = cmp02.spearman([en[u] for u in units], [zh[u] for u in units])
    va = [zen[l][r] for l, r in units]
    vb = [zzh[l][r] for l, r in units]
    obs = cmp02.spearman(va, vb)
    print(f"\n原始 Spearman      = {raw_rho:+.4f}")
    print(f"层内 z 后 Spearman = {obs:+.4f}")

    # 3. 零模型：每层内部随机打乱 ZH 的角色标签（保留层间深度结构）
    rng = random.Random(seed)
    null = []
    for _ in range(n_perm):
        fake = {}
        for l in layers:
            perm = ROLES[:]
            rng.shuffle(perm)
            for r, p in zip(ROLES, perm):
                fake[(l, r)] = zzh[l][p]
        null.append(cmp02.spearman(va, [fake[u] for u in units]))
    p_val = (sum(x >= obs for x in null) + 1) / (n_perm + 1)
    print(f"层内角色置换零模型 : mean={sum(null) / len(null):+.4f}, p={p_val:.4f}")

    # 4. 分角色：层内 z 后，各角色剖面跨层是否一致
    print("\n分角色跨层一致性（层内 z 后）：")
    per_role = {}
    for role in ROLES:
        us = [u for u in units if u[1] == role]
        a = [zen[l][role] for l, _ in us]
        b = [zzh[l][role] for l, _ in us]
        per_role[role] = cmp02.spearman(a, b)
        print(f"  {role:7s} rho = {per_role[role]:+.3f}")

    (BASE / "layer_controlled.json").write_text(json.dumps(dict(
        raw_spearman=raw_rho, zscored_spearman=obs,
        null_mean=sum(null) / len(null), p=p_val, per_role=per_role,
    ), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
