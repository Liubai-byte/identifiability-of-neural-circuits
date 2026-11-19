"""特征级 denoising：按 clean↔corrupted 的特征差选目标，做跨语言注入。

选特征（每 prompt 独立）：
    Δ_en(l, f) = a_en_clean[l, io] − a_en_corr[l, io]
    top-k 按 |Δ_en| → 这些是"英文里编码 IO 身份"的特征

三个产出：
  1. 共享身份统计（不需要干预）：同一批 feature id 在 ZH-EN 里
     是否也有 |Δ_zz| 明显非零 → 特征级"共用同一变量"的直接证据
  2. 单个特征 denoising：
       self  : 注入 ZH-EN clean 的值（上限，应接近 1）
       cross : 注入 EN clean 的值（核心）
       ctrl  : 注入 EN corrupted 的值（应接近 0）
  3. 联合注入：全部 top-k 一起注入

恢复度 = (ld_patch − ld_corr) / (ld_clean − ld_corr)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "zh"))
from common import (answer_tokens, build_pairs, render,  # noqa: E402
                    role_char_spans, single_id, spans_to_positions)

BASE = ROOT / "artifacts" / "crosslingual"


def zz_record(en_rec: dict) -> dict:
    """EN → ZH-EN：名字索引完全继承，地点/物品固定。"""
    tail = en_rec["id"].rsplit("_", 1)[-1]
    return dict(en_rec, id=f"zh_enname_{tail}", place=0, obj=0)


def ld(logits, pos, g, b) -> float:
    return float((logits[0, pos, g] - logits[0, pos, b]).float().cpu())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--layer_lo", type=int, default=10)
    ap.add_argument("--layer_hi", type=int, default=22)
    ap.add_argument("--limit", type=int, default=20)
    a = ap.parse_args()

    from circuit_tracer.replacement_model import ReplacementModel
    from transformers import AutoTokenizer

    print("加载 ...", flush=True)
    rm = ReplacementModel.from_pretrained(
        "google/gemma-2-2b", "mntss/clt-gemma-2-2b-426k", dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained("models/gemma-2-2b", local_files_only=True)

    en_recs = build_pairs("en", n=100, seed=0)
    idxs = list(range(min(a.limit, 100)))

    shared_hits, shared_tot = 0, 0
    per_feat = []      # (layer, feature, self, cross, ctrl, |Δ_en|, |Δ_zz|)
    joint = {"self": [], "cross": [], "ctrl": []}
    n_used = 0

    with torch.inference_mode():
        for i in idxs:
            en_r = en_recs[i]
            zz_r = zz_record(en_r)

            en_p, en_c = render("en", en_r), render("en", en_r, corrupted=True)
            zz_p, zz_c = render("zh_enname", zz_r), render("zh_enname", zz_r, corrupted=True)

            good, bad = answer_tokens("zh_enname", zz_r)
            gid, bid = single_id(tok, good), single_id(tok, bad)

            lg_c, a_zzc = rm.feature_intervention(zz_c, [], return_activations=True)
            lg_p, a_zzp = rm.feature_intervention(zz_p, [], return_activations=True)
            _, a_enp = rm.feature_intervention(en_p, [], return_activations=True)
            _, a_enc = rm.feature_intervention(en_c, [], return_activations=True)

            pos = int(lg_c.shape[1]) - 1
            ld_c, ld_p = ld(lg_c, pos, gid, bid), ld(lg_p, pos, gid, bid)
            span = ld_p - ld_c
            if abs(span) < 1e-3:
                continue

            pe = spans_to_positions(tok, en_p, role_char_spans("en", en_r, en_p))["io"][0]
            pz = spans_to_positions(tok, zz_p, role_char_spans("zh_enname", zz_r, zz_p))["io"][0]

            def rec(ivs):
                lg, _ = rm.feature_intervention(zz_c, ivs, return_activations=False)
                return (ld(lg, pos, gid, bid) - ld_c) / span

            # 在 [layer_lo, layer_hi) 内按 |Δ_en| 选 top-k
            cand = []
            for l in range(a.layer_lo, min(a.layer_hi, a_enp.shape[0])):
                d_en = (a_enp[l, pe] - a_enc[l, pe]).abs()
                d_zz = (a_zzp[l, pz] - a_zzc[l, pz]).abs()
                vals, idx = d_en.topk(a.topk)
                for v, f in zip(vals.tolist(), idx.tolist()):
                    cand.append((v, l, f, float(d_zz[f])))
            cand.sort(key=lambda t: -t[0])

            j_self, j_cross, j_ctrl = [], [], []
            for d_en, l, f, d_zz in cand[: a.topk]:
                self_v = float(a_zzp[l, pz, f])
                cross_v = float(a_enp[l, pe, f])
                ctrl_v = float(a_enc[l, pe, f])

                s = rec([(l, pz, f, self_v)])
                c = rec([(l, pz, f, cross_v)])
                k = rec([(l, pz, f, ctrl_v)])
                per_feat.append((l, f, s, c, k, d_en, d_zz))

                shared_tot += 1
                if d_zz > 0.3 * d_en:
                    shared_hits += 1

                j_self.append((l, pz, f, self_v))
                j_cross.append((l, pz, f, cross_v))
                j_ctrl.append((l, pz, f, ctrl_v))

            if j_self:
                joint["self"].append(rec(j_self))
                joint["cross"].append(rec(j_cross))
                joint["ctrl"].append(rec(j_ctrl))
            n_used += 1
            if n_used % 5 == 0:
                print(f"  {n_used}/{len(idxs)}", flush=True)

    m = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    print(f"\n使用 {n_used} 条 prompt，每条约 {a.topk} 个特征 × 3 条件")
    print(f"共享身份统计：EN 选出的 {shared_tot} 个 (prompt, 特征) 中，"
          f"{shared_hits} 个在 ZH-EN 的 io 位置也有明显变化"
          f"（|Δ_zz| > 0.3|Δ_en|）→ {shared_hits / max(shared_tot, 1):.1%}")

    print(f"\n{'':>20} {'self':>9} {'cross':>9} {'ctrl':>9}")
    print(f"{'单特征平均':>20} {m([r[2] for r in per_feat]):>+9.3f} "
          f"{m([r[3] for r in per_feat]):>+9.3f} {m([r[4] for r in per_feat]):>+9.3f}")
    print(f"{'联合注入':>20} {m(joint['self']):>+9.3f} "
          f"{m(joint['cross']):>+9.3f} {m(joint['ctrl']):>+9.3f}")

    print(f"\n前 12 个 (按 |Δ_en| 排序) :")
    print(f"{'feature':>14} {'self':>8} {'cross':>8} {'ctrl':>8} {'|Δen|':>8} {'|Δzz|':>8}")
    for l, f, s, c, k, de, dz in sorted(per_feat, key=lambda r: -r[5])[:12]:
        print(f"L{l}#{f:<9} {s:>+8.3f} {c:>+8.3f} {k:>+8.3f} {de:>8.2f} {dz:>8.2f}")

    (BASE / "feature_denoise.json").write_text(json.dumps(dict(
        n_prompts=n_used, topk=a.topk, layers=[a.layer_lo, a.layer_hi],
        shared_identity_rate=shared_hits / max(shared_tot, 1),
        single=dict(self=m([r[2] for r in per_feat]),
                    cross=m([r[3] for r in per_feat]),
                    ctrl=m([r[4] for r in per_feat])),
        joint=dict(self=m(joint["self"]), cross=m(joint["cross"]),
                   ctrl=m(joint["ctrl"])),
    ), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {BASE / 'feature_denoise.json'}")


if __name__ == "__main__":
    main()
