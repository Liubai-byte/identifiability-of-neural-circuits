"""跨语言 activation patching：英文激活 → 中文对应角色位置。

对英文 top-k 单元 (layer, role)：
  cross  : 英文 prompt 在该 (layer, role) 的激活 → 注入中文 prompt 同一角色位置
  self   : 中文 corrupted 激活 → 注入中文 clean（同语言参照尺度）
  ctrl_pos   : 英文同层随机位置激活 → 注入中文该角色位置
  ctrl_prompt: 另一条英文样本的同角色激活 → 注入中文
指标：Δ = patched_logit_diff - clean_logit_diff，以及归一化 ratio = |Δ_cross| / |Δ_self|
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (MODEL_NAME, build_pairs, answer_tokens, load_model, logit_diff,
                    render, role_char_spans, single_id, spans_to_positions)

BASE = Path("artifacts/crosslingual")
TOPK = 10
N = 100


def hook_for(src_tensor, src_pos: int, tgt_pos: int):
    def fn(act, hook):
        out = act.clone()
        out[:, tgt_pos, :] = src_tensor[:, src_pos, :]
        return out
    return fn


def main():
    model, tok = load_model()
    roles_en = json.loads((BASE / "roles_en.json").read_text(encoding="utf-8"))
    roles_zh = json.loads((BASE / "roles_zh.json").read_text(encoding="utf-8"))

    # 英文 top-k 单元（用单模板英文归因图的结果）
    scores = json.loads(((BASE / "run_en") / "scores_attribution_graph.json").read_text(encoding="utf-8"))
    per_pos = {(r["layer"], r["token_position"]): r["score"]
               for r in scores["component_scores"]}
    first_en = next(iter(roles_en.values()))
    unit_scores = {}
    for (layer, pos), v in per_pos.items():
        for role, poss in first_en.items():
            if pos in poss:
                unit_scores[(layer, role)] = v / len(poss)
    units = sorted(unit_scores, key=lambda u: -unit_scores[u])[:TOPK]
    print("英文 top 单元：" + ", ".join(f"L{l}/{r}" for l, r in units))

    en_recs = build_pairs("en", n=N, seed=0)
    zh_recs = build_pairs("zh", n=N, seed=0)
    rng = random.Random(0)

    hooks = {f"blocks.{l}.hook_mlp_out" for l, _ in units}
    filt = lambda name: name in hooks
    acc = {}

    with torch.inference_mode():
        for idx in range(N):
            en_r, zh_r = en_recs[idx], zh_recs[idx]
            shuffle_r = en_recs[(idx + N // 2) % N]

            en_clean = render("en", en_r)
            zh_clean = render("zh", zh_r)
            zh_corr = render("zh", zh_r, corrupted=True)
            en_other = render("en", shuffle_r)

            en_t = model.to_tokens(en_clean, prepend_bos=True)
            zh_t = model.to_tokens(zh_clean, prepend_bos=True)
            zhc_t = model.to_tokens(zh_corr, prepend_bos=True)
            eno_t = model.to_tokens(en_other, prepend_bos=True)

            good, bad = answer_tokens("zh", zh_r)
            gid, bid = single_id(tok, good), single_id(tok, bad)
            zh_pos_answer = int(zh_t.shape[-1]) - 1

            en_roles = roles_en[en_r["id"]]
            zh_roles = roles_zh[zh_r["id"]]
            other_roles = roles_en[shuffle_r["id"]]

            zh_logits, zh_cache = model.run_with_cache(zh_t, names_filter=filt)
            _, zhc_cache = model.run_with_cache(zhc_t, names_filter=filt)
            _, en_cache = model.run_with_cache(en_t, names_filter=filt)
            _, eno_cache = model.run_with_cache(eno_t, names_filter=filt)

            base = logit_diff(zh_logits, zh_pos_answer, gid, bid)
            seq_en = int(en_t.shape[-1])

            for layer, role in units:
                h = f"blocks.{layer}.hook_mlp_out"
                if not en_roles.get(role) or not zh_roles.get(role):
                    continue
                en_pos = en_roles[role][0]
                zh_pos = zh_roles[role][0]

                def run(src, sp):
                    lg = model.run_with_hooks(
                        zh_t, return_type="logits",
                        fwd_hooks=[(h, hook_for(src, sp, zh_pos))])
                    return logit_diff(lg, zh_pos_answer, gid, bid) - base

                d_self = run(zhc_cache[h], zh_pos)
                d_cross = run(en_cache[h], en_pos)
                d_cpos = run(en_cache[h], rng.randrange(0, seq_en))
                d_cpr = run(eno_cache[h], other_roles[role][0])

                a = acc.setdefault((layer, role), dict(self=[], cross=[], cpos=[], cprm=[]))
                a["self"].append(d_self)
                a["cross"].append(d_cross)
                a["cpos"].append(d_cpos)
                a["cprm"].append(d_cpr)

            if (idx + 1) % 10 == 0:
                print(f"  {idx + 1}/{N} done，当前 base logit_diff = {base:+.3f}")

    rows = []
    for unit, a in acc.items():
        m = lambda xs: sum(xs) / len(xs)
        self_m, cross_m = m(a["self"]), m(a["cross"])
        ratio = abs(cross_m) / (abs(self_m) + 1e-6)
        rows.append(dict(layer=unit[0], role=unit[1],
                         delta_self=self_m, delta_cross=cross_m,
                         ratio=ratio,
                         delta_ctrl_pos=m(a["cpos"]),
                         delta_ctrl_prompt=m(a["cprm"])))

    rows.sort(key=lambda r: -r["ratio"])
    (BASE / "cross_patch.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'layer':>5} {'role':>8} {'self':>9} {'cross':>9} {'ratio':>7} "
          f"{'ctrl_pos':>9} {'ctrl_prm':>9}")
    for r in rows:
        print(f"{r['layer']:>5} {r['role']:>8} {r['delta_self']:>9.3f} "
              f"{r['delta_cross']:>9.3f} {r['ratio']:>7.3f} "
              f"{r['delta_ctrl_pos']:>9.3f} {r['delta_ctrl_prompt']:>9.3f}")


if __name__ == "__main__":
    main()
