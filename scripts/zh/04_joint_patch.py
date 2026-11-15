"""联合 activation patching：把英文 top-k 单元同时注入中文 prompt。

条件：
  joint_cross : 全部 top-k 单元，英文激活 → 中文对应角色位置（核心）
  joint_self  : 全部 top-k 单元，中文 corrupted 激活 → 中文 clean（管线校验，应显著为负）
  joint_ctrl  : 同样的层，但源/目标都换成随机非角色位置（噪声对照）
  rolewise    : 只注入单个角色的全部层（io / s1 / s2），cross 和 self 各一组
指标：Δ logit_diff 与翻转率（base>0 且 patched<0 的比例）
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (build_pairs, answer_tokens, load_model, logit_diff,
                    render, single_id)

BASE = Path("artifacts/crosslingual")
N = 100


def main():
    model, tok = load_model()
    roles_en = json.loads((BASE / "roles_en.json").read_text(encoding="utf-8"))
    roles_zh = json.loads((BASE / "roles_zh.json").read_text(encoding="utf-8"))
    cmp = json.loads((BASE / "compare.json").read_text(encoding="utf-8"))

    units = [(int(s[1:s.index("/")]), s[s.index("/") + 1:]) for s in cmp["top_en"]]
    print("联合注入单元：" + ", ".join(f"L{l}/{r}" for l, r in units))

    hooks_all = {f"blocks.{l}.hook_mlp_out" for l, _ in units}
    filt = lambda n: n in hooks_all
    en_recs = build_pairs("en", n=N, seed=0)
    zh_recs = build_pairs("zh", n=N, seed=0)
    rng = random.Random(0)

    conds = ["joint_cross", "joint_self", "joint_ctrl",
             "io_cross", "io_self", "s1_cross", "s1_self", "s2_cross", "s2_self"]
    acc = {c: [] for c in conds}
    flips = {c: 0 for c in conds}

    def mk_hook(src, sp, tp):
        def fn(act, hook):
            out = act.clone()
            out[:, tp, :] = src[:, sp, :]
            return out
        return fn

    with torch.inference_mode():
        for idx in range(N):
            en_r, zh_r = en_recs[idx], zh_recs[idx]
            zh_t = model.to_tokens(render("zh", zh_r), prepend_bos=True)
            zhc_t = model.to_tokens(render("zh", zh_r, corrupted=True), prepend_bos=True)
            en_t = model.to_tokens(render("en", en_r), prepend_bos=True)

            good, bad = answer_tokens("zh", zh_r)
            gid, bid = single_id(tok, good), single_id(tok, bad)
            ans_pos = int(zh_t.shape[-1]) - 1

            zh_roles = roles_zh[zh_r["id"]]
            en_roles = roles_en[en_r["id"]]
            seq_en = int(en_t.shape[-1])
            en_used = {p for r in en_roles.values() for p in r}
            zh_used = {p for r in zh_roles.values() for p in r}

            base_logits, zh_cache = model.run_with_cache(zh_t, names_filter=filt)
            base = logit_diff(base_logits, ans_pos, gid, bid)
            _, zhc_cache = model.run_with_cache(zhc_t, names_filter=filt)
            _, en_cache = model.run_with_cache(en_t, names_filter=filt)

            def build(src_cache, role=None, randomize=False):
                hs = []
                for (l, r) in units:
                    if role is not None and r != role:
                        continue
                    h = f"blocks.{l}.hook_mlp_out"
                    if randomize:
                        sp = rng.choice([p for p in range(seq_en) if p not in en_used])
                        tp = rng.choice([p for p in range(int(zh_t.shape[-1])) if p not in zh_used])
                    else:
                        if not en_roles.get(r) or not zh_roles.get(r):
                            continue
                        sp, tp = en_roles[r][0], zh_roles[r][0]
                    hs.append((h, mk_hook(src_cache[h], sp, tp)))
                return hs

            def run(hs):
                lg = model.run_with_hooks(zh_t, return_type="logits", fwd_hooks=hs)
                return logit_diff(lg, ans_pos, gid, bid)

            plan = {
                "joint_cross": build(en_cache),
                "joint_self": build(zhc_cache),
                "joint_ctrl": build(en_cache, randomize=True),
                "io_cross": build(en_cache, role="io"),
                "io_self": build(zhc_cache, role="io"),
                "s1_cross": build(en_cache, role="s1"),
                "s1_self": build(zhc_cache, role="s1"),
                "s2_cross": build(en_cache, role="s2"),
                "s2_self": build(zhc_cache, role="s2"),
            }
            for c, hs in plan.items():
                if not hs:
                    continue
                d = run(hs) - base
                acc[c].append(d)
                if base > 0 and d + base < 0:
                    flips[c] += 1

            if (idx + 1) % 20 == 0:
                print(f"  {idx + 1}/{N}")

    print(f"\n{'condition':>12} {'mean Δ':>9} {'flip率':>8} {'n':>4}")
    rows = {}
    for c in conds:
        if not acc[c]:
            continue
        m = sum(acc[c]) / len(acc[c])
        rows[c] = dict(mean_delta=m, flip_rate=flips[c] / len(acc[c]), n=len(acc[c]))
        print(f"{c:>12} {m:>+9.3f} {rows[c]['flip_rate']:>8.2%} {len(acc[c]):>4}")

    (BASE / "joint_patch.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
