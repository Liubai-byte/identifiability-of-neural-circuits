"""幅值对齐对照：把英文特征值按比例缩放到中文 clean 的同等幅值后再注入。

cross_raw     : 直接注入 EN clean 的值
cross_matched : 注入 EN clean 的值 × (|ZH-EN clean 值| / |EN clean 值|)
self          : 注入 ZH-EN clean 的值

若 cross_matched ≈ self，说明 raw 的额外效应来自幅值；
若 cross_matched 仍 > self，说明英文值确实携带更强的身份信息。
同时给出 |Δzz|/|Δen| 的比值分布与联合注入的 bootstrap 置信区间。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "zh"))
from common import (answer_tokens, build_pairs, render,  # noqa: E402
                    role_char_spans, single_id, spans_to_positions)

BASE = ROOT / "artifacts" / "crosslingual"


def zz_record(r: dict) -> dict:
    tail = r["id"].rsplit("_", 1)[-1]
    return dict(r, id=f"zh_enname_{tail}", place=0, obj=0)


def ld(lg, pos, g, b) -> float:
    return float((lg[0, pos, g] - lg[0, pos, b]).float().cpu())


def boot(xs, n=2000, seed=0):
    if not xs:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    ms = [sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n)]
    ms.sort()
    return sum(xs) / len(xs), ms[int(0.025 * n)], ms[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--layer_lo", type=int, default=10)
    ap.add_argument("--layer_hi", type=int, default=22)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from circuit_tracer.replacement_model import ReplacementModel
    from transformers import AutoTokenizer

    print("加载 ...", flush=True)
    rm = ReplacementModel.from_pretrained(
        "google/gemma-2-2b", "mntss/clt-gemma-2-2b-426k", dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained("models/gemma-2-2b", local_files_only=True)

    en_recs = build_pairs("en", n=100, seed=0)
    idxs = list(range(100)) if not a.limit else list(range(min(a.limit, 100)))

    conds = ["self", "cross_raw", "cross_matched"]
    per_feat, ratios = [], []
    joint = {c: [] for c in conds}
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

            cand = []
            for l in range(a.layer_lo, min(a.layer_hi, a_enp.shape[0])):
                v, ix = (a_enp[l, pe] - a_enc[l, pe]).abs().topk(a.topk)
                for de, f in zip(v.tolist(), ix.tolist()):
                    dz = float((a_zzp[l, pz, f] - a_zzc[l, pz, f]).abs())
                    cand.append((de, l, f, dz))
            cand.sort(key=lambda t: -t[0])

            ivs = {c: [] for c in conds}
            for de, l, f, dz in cand[: a.topk]:
                self_v = float(a_zzp[l, pz, f])
                en_v = float(a_enp[l, pe, f])
                scale = abs(self_v) / abs(en_v) if abs(en_v) > 1e-6 else 0.0
                matched = en_v * scale

                s = rec([(l, pz, f, self_v)])
                cr = rec([(l, pz, f, en_v)])
                cm = rec([(l, pz, f, matched)])
                per_feat.append((l, f, s, cr, cm, de, dz))
                if de > 1e-6:
                    ratios.append(dz / de)

                ivs["self"].append((l, pz, f, self_v))
                ivs["cross_raw"].append((l, pz, f, en_v))
                ivs["cross_matched"].append((l, pz, f, matched))

            if ivs["self"]:
                for c in conds:
                    joint[c].append(rec(ivs[c]))
            n_used += 1
            if n_used % 10 == 0:
                print(f"  {n_used}/{len(idxs)}", flush=True)

    m = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    print(f"\n使用 {n_used} 条 prompt，每条约 {a.topk} 个特征")
    print(f"\n{'':>16} {'single':>10}")
    for idx, c in enumerate(conds[:3], start=2):
        print(f"{c:>16} {m([r[idx] for r in per_feat]):>+10.3f}")
    print(f"\n{'联合注入':>16} {'mean':>9} {'95% CI':>22}")
    for c in conds:
        mu, lo, hi = boot(joint[c])
        print(f"{c:>16} {mu:>+9.3f}   [{lo:+.3f}, {hi:+.3f}]")

    ratios.sort()
    if ratios:
        print(f"\n|Δzz|/|Δen| 比值分布：n={len(ratios)}  "
              f"p25={ratios[len(ratios)//4]:.2f}  "
              f"中位={ratios[len(ratios)//2]:.2f}  "
              f"p75={ratios[3*len(ratios)//4]:.2f}")

    (BASE / "magnitude_control.json").write_text(json.dumps(dict(
        n_prompts=n_used, topk=a.topk,
        single={c: m([r[i] for r in per_feat]) for i, c in zip((2, 3, 4), conds)},
        joint={c: dict(zip(("mean", "lo", "hi"), boot(joint[c]))) for c in conds},
        ratio_median=ratios[len(ratios) // 2] if ratios else None,
    ), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {BASE / 'magnitude_control.json'}")


if __name__ == "__main__":
    main()
