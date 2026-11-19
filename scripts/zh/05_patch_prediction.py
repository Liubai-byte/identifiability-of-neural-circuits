"""看跨语言注入之后模型到底预测了什么：区分功能迁移 / 模拟变脏 / 纯破坏。

三个条件共用同一批 top-k 单元：
  cross  : 英文激活 → 中文对应角色位置（核心）
  self   : 中文 corrupted 激活 → 中文 clean（定义上应当"预测被替换的名字"，
           用来验证分类逻辑本身没写错）
  ctrl   : 英文随机位置激活 → 中文随机位置（噪声对照）
指标：top-1 类别分布、英文 IO 名 logit 变化、归一化恢复度。
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (LANG, build_pairs, answer_tokens, load_model, logit_diff,
                    render, single_id)

BASE = Path("artifacts/crosslingual")
N = 100


def topk_preds(model, logits, pos, k=5):
    """返回 [(解码文本, logit)]。用 tokenizer.decode 避免 to_string 的类型问题。"""
    v, i = logits[0, pos].topk(k)
    return [(model.tokenizer.decode([int(x)]).strip(), float(s))
            for x, s in zip(i, v)]


def categorize(pred, en_io, zh_io, zh_corr, en_names):
    p = pred.strip().lower()
    if p == en_io.strip().lower():
        return "EN_IO"            # 英文 prompt 的那个 IO 名字 → 功能迁移
    if p == zh_corr.strip().lower():
        return "ZH_CORRUPTED_IO"  # 中文 corrupted 的 IO → 只是变脏
    if p == zh_io.strip().lower():
        return "ZH_IO"            # 正确答案
    if p in {x.lower() for x in en_names}:
        return "EN_NAME_OTHER"    # 另一个英文名：名字空间被拉动
    return "OTHER"


def mk_hook(src, sp, tp):
    def fn(act, hook):
        out = act.clone()
        out[:, tp, :] = src[:, sp, :]
        return out
    return fn


def main():
    model, tok = load_model()
    roles_en = json.loads((BASE / "roles_en.json").read_text(encoding="utf-8"))
    roles_zh = json.loads((BASE / "roles_zh.json").read_text(encoding="utf-8"))
    cmp = json.loads((BASE / "compare.json").read_text(encoding="utf-8"))
    units = [(int(s[1:s.index("/")]), s[s.index("/") + 1:]) for s in cmp["top_en"]]
    print("注入单元：" + ", ".join(f"L{l}/{r}" for l, r in units))

    en_recs = build_pairs("en", n=N, seed=0)
    zh_recs = build_pairs("zh", n=N, seed=0)
    en_names = LANG["en"]["names"]
    hooks_all = {f"blocks.{l}.hook_mlp_out" for l, _ in units}
    filt = lambda n: n in hooks_all
    rng = random.Random(0)

    stats = {c: Counter() for c in ("cross", "self", "ctrl")}
    rows = []

    with torch.inference_mode():
        for idx in range(N):
            en_r, zh_r = en_recs[idx], zh_recs[idx]
            zh_t = model.to_tokens(render("zh", zh_r), prepend_bos=True)
            zhc_t = model.to_tokens(render("zh", zh_r, corrupted=True), prepend_bos=True)
            en_t = model.to_tokens(render("en", en_r), prepend_bos=True)

            good, bad = answer_tokens("zh", zh_r)
            gid, bid = single_id(tok, good), single_id(tok, bad)
            ans = int(zh_t.shape[-1]) - 1
            n_zh = int(zh_t.shape[-1])
            n_en = int(en_t.shape[-1])

            en_io = LANG["en"]["names"][en_r["io_i"]]
            zh_io = LANG["zh"]["names"][zh_r["io_i"]]
            zh_corr = LANG["zh"]["names"][zh_r["cio_i"]]
            en_io_id = single_id(tok, en_io)

            base_lg = model(zh_t, return_type="logits")
            corr_lg = model(zhc_t, return_type="logits")
            ld_clean = logit_diff(base_lg, ans, gid, bid)
            ld_corr = logit_diff(corr_lg, ans, gid, bid)

            _, zhc_cache = model.run_with_cache(zhc_t, names_filter=filt)
            _, en_cache = model.run_with_cache(en_t, names_filter=filt)

            en_roles, zh_roles = roles_en[en_r["id"]], roles_zh[zh_r["id"]]
            used_en = {p for v in en_roles.values() for p in v}
            used_zh = {p for v in zh_roles.values() for p in v}

            plan = {}
            for cond in ("cross", "self", "ctrl"):
                hs = []
                for l, r in units:
                    h = f"blocks.{l}.hook_mlp_out"
                    if cond == "ctrl":
                        sp = rng.choice([p for p in range(n_en) if p not in used_en])
                        tp = rng.choice([p for p in range(n_zh) if p not in used_zh])
                    else:
                        if not en_roles.get(r) or not zh_roles.get(r):
                            continue
                        sp, tp = en_roles[r][0], zh_roles[r][0]
                    src = zhc_cache[h] if cond == "self" else en_cache[h]
                    hs.append((h, mk_hook(src, sp, tp)))
                plan[cond] = hs

            out = {}
            for cond, hs in plan.items():
                lg = model.run_with_hooks(zh_t, return_type="logits", fwd_hooks=hs)
                out[cond] = (lg, logit_diff(lg, ans, gid, bid))

            span = ld_clean - ld_corr
            for cond, (lg, ld) in out.items():
                top = topk_preds(model, lg, ans)
                cat = categorize(top[0][0], en_io, zh_io, zh_corr, en_names)
                stats[cond][cat] += 1

            top_cross = topk_preds(model, out["cross"][0], ans)
            rows.append(dict(
                id=zh_r["id"], ld_clean=ld_clean, ld_corr=ld_corr,
                ld_cross=out["cross"][1], ld_self=out["self"][1],
                ld_ctrl=out["ctrl"][1],
                recovery=(out["cross"][1] - ld_corr) / span if abs(span) > 1e-6 else float("nan"),
                d_en_io_logit=float(out["cross"][0][0, ans, en_io_id]
                                    - base_lg[0, ans, en_io_id]),
                cat_cross=categorize(top_cross[0][0], en_io, zh_io, zh_corr, en_names),
                top5_cross=[t for t, _ in top_cross],
                en_io=en_io, zh_io=zh_io, zh_corr=zh_corr,
                self_top1=topk_preds(model, out["self"][0], ans)[0][0],
            ))

            if (idx + 1) % 20 == 0:
                print(f"  {idx + 1}/{N}")

    print(f"\n首要预测类别分布（n={N}）")
    print(f"{'category':>18} {'cross':>8} {'self':>8} {'ctrl':>8}")
    cats = sorted({k for s in stats.values() for k in s},
                  key=lambda k: -stats["cross"][k])
    for c in cats:
        print(f"{c:>18} {stats['cross'][c]:>7.0%} {stats['self'][c]:>7.0%} "
              f"{stats['ctrl'][c]:>7.0%}")

    rec = [r["recovery"] for r in rows if r["recovery"] == r["recovery"]]
    den = [r["d_en_io_logit"] for r in rows]
    print(f"\n条件均值：clean={sum(r['ld_clean'] for r in rows)/N:+.3f} "
          f"corr={sum(r['ld_corr'] for r in rows)/N:+.3f} "
          f"cross={sum(r['ld_cross'] for r in rows)/N:+.3f} "
          f"self={sum(r['ld_self'] for r in rows)/N:+.3f} "
          f"ctrl={sum(r['ld_ctrl'] for r in rows)/N:+.3f}")
    print(f"归一化恢复度 mean={sum(rec)/len(rec):+.3f}（1=保持干净, 0=等同变脏）")
    print(f"英文 IO 名 logit 变化 mean={sum(den)/len(den):+.3f}")

    print("\n前 8 条明细：")
    for r in rows[:8]:
        print(f"  {r['id']} {r['cat_cross']:>16} rec={r['recovery']:+.2f} "
              f"dEN={r['d_en_io_logit']:+.2f} top3={r['top5_cross'][:3]} "
              f"(self_top1={r['self_top1']})")

    (BASE / "patch_prediction.json").write_text(
        json.dumps(dict(stats={k: dict(v) for k, v in stats.items()}, rows=rows),
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {BASE / 'patch_prediction.json'}")


if __name__ == "__main__":
    main()
