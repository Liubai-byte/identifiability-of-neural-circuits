"""denoising 跨语言特征注入。

基线 = ZH-EN corrupted（名字被换掉，logit diff 低）
上限 = ZH-EN clean
向 corrupted 的对应角色位置注入某个特征值，看恢复度：
    recovery = (ld_patch − ld_corr) / (ld_clean − ld_corr)
    1.0 = 完全恢复（该特征值在中文框架里等价于中文自己的值）
    0.0 = 无效

条件：
  self       : ZH-EN clean 的该特征值        （上限检验，应≈1）
  cross      : EN clean 的该特征值            （核心）
  ctrl_corr  : EN corrupted 的该特征值        （应≈0）
  ctrl_feat  : EN clean 同层随机特征的值      （应≈0）
  ctrl_pos   : EN clean 随机位置的值          （应≈0）

关键修正：ZH-EN 记录直接从 EN 记录派生，四个名字索引原样继承，
保证同一 prompt 的 io/s1/s2 名字完全一致。
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "zh"))
from common import (LANG, answer_tokens, build_pairs, render,  # noqa: E402
                    role_char_spans, single_id, spans_to_positions)

BASE = ROOT / "artifacts" / "crosslingual"
ROLES = ("io", "s1", "s2")
D_FEAT = 16384


def zz_record(en_rec: dict) -> dict:
    """EN 记录 → ZH-EN 记录：名字索引完全继承，地点/物品固定为 0。"""
    return dict(en_rec, id=f"zh_enname_{en_rec['id'].split('_')[-1]}", place=0, obj=0)


def ld(logits, pos, g, b) -> float:
    return float((logits[0, pos, g] - logits[0, pos, b]).float().cpu())


def pick_features(k: int, featset: str):
    total, toks = defaultdict(float), defaultdict(Counter)
    files = sorted((BASE / "run_en").glob("A4_long_en_*.csv"))
    for f in files:
        with f.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["score_type"] != "abs_sum":
                    continue
                if r["is_error_node"].strip().lower() == "true":
                    continue
                fi, ly = int(r["feature_index"]), int(r["layer"])
                if fi < 0 or ly == 25:
                    continue
                total[(ly, fi)] += float(r["score"])
                toks[(ly, fi)][r["token_str"]] += 1
    scores = {u: v / len(files) for u, v in total.items()}
    names = set(LANG["en"]["names"])

    def is_name(u):
        return bool(toks[u]) and toks[u].most_common(1)[0][0].strip() in names

    if featset == "name":
        scores = {u: v for u, v in scores.items() if is_name(u)}
    order = sorted(scores, key=lambda u: -scores[u])[:k]
    label = {u: (toks[u].most_common(1)[0][0] if toks[u] else "-") for u in order}
    return order, label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--featset", choices=["name", "top"], default="name")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from circuit_tracer.replacement_model import ReplacementModel
    from transformers import AutoTokenizer

    print("加载 ReplacementModel ...", flush=True)
    rm = ReplacementModel.from_pretrained(
        "google/gemma-2-2b", "mntss/clt-gemma-2-2b-426k", dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained("models/gemma-2-2b", local_files_only=True)

    units, label = pick_features(a.topk, a.featset)
    print("注入特征：" + ", ".join(f"L{l}#{f}({label[(l, f)]})" for l, f in units))

    en_recs = build_pairs("en", n=100, seed=0)
    idxs = list(range(100)) if not a.limit else list(range(min(a.limit, 100)))

    rng = random.Random(0)
    conds = ["self", "cross", "ctrl_corr", "ctrl_feat", "ctrl_pos"]
    acc = {u: {c: [] for c in conds} for u in units}
    joint = {"self": [], "cross": [], "ld_clean": [], "ld_corr": []}
    n_used = 0

    with torch.inference_mode():
        for i in idxs:
            en_r = en_recs[i]
            zz_r = zz_record(en_r)

            en_p = render("en", en_r)
            en_c = render("en", en_r, corrupted=True)
            zz_p = render("zh_enname", zz_r)
            zz_c = render("zh_enname", zz_r, corrupted=True)

            good, bad = answer_tokens("zh_enname", zz_r)
            gid, bid = single_id(tok, good), single_id(tok, bad)

            lg_corr, a_zzc = rm.feature_intervention(zz_c, [], return_activations=True)
            lg_clean, a_zzp = rm.feature_intervention(zz_p, [], return_activations=True)
            _, a_enp = rm.feature_intervention(en_p, [], return_activations=True)
            _, a_enc = rm.feature_intervention(en_c, [], return_activations=True)

            pos = int(lg_corr.shape[1]) - 1
            base_corr = ld(lg_corr, pos, gid, bid)
            base_clean = ld(lg_clean, pos, gid, bid)
            span = base_clean - base_corr
            if abs(span) < 1e-3:
                continue

            rz = spans_to_positions(tok, zz_p, role_char_spans("zh_enname", zz_r, zz_p))
            re_ = spans_to_positions(tok, en_p, role_char_spans("en", en_r, en_p))
            n_en, n_zz = a_enp.shape[1], a_zzp.shape[1]
            used_en = {p for v in re_.values() for p in v}
            free_en = [p for p in range(n_en) if p not in used_en] or [0]

            def rec(ivs):
                lg, _ = rm.feature_intervention(zz_c, ivs, return_activations=False)
                return (ld(lg, pos, gid, bid) - base_corr) / span

            j_self, j_cross = [], []
            for layer, feat in units:
                for role in ROLES:
                    if not rz.get(role) or not re_.get(role):
                        continue
                    pz, pe = rz[role][0], re_[role][0]
                    vals = {
                        "self": float(a_zzp[layer, pz, feat]),
                        "cross": float(a_enp[layer, pe, feat]),
                        "ctrl_corr": float(a_enc[layer, pe, feat]),
                        "ctrl_feat": float(a_enp[layer, pe, rng.randrange(D_FEAT)]),
                        "ctrl_pos": float(a_enp[layer, rng.choice(free_en), feat]),
                    }
                    for c, v in vals.items():
                        acc[(layer, feat)][c].append(rec([(layer, pz, feat, v)]))
                    if role == "io":
                        j_self.append((layer, pz, feat, vals["self"]))
                        j_cross.append((layer, pz, feat, vals["cross"]))

            if j_self:
                joint["self"].append(rec(j_self))
                joint["cross"].append(rec(j_cross))
                joint["ld_clean"].append(base_clean)
                joint["ld_corr"].append(base_corr)
            n_used += 1
            if n_used % 10 == 0:
                print(f"  {n_used}/{len(idxs)}", flush=True)

    print(f"\n使用 {n_used} 条；基线 ZH-EN clean/corr = "
          f"{sum(joint['ld_clean']) / max(n_used, 1):+.2f} / "
          f"{sum(joint['ld_corr']) / max(n_used, 1):+.2f}")
    print(f"\n{'feature':>16} " + " ".join(f"{c:>10}" for c in conds))
    out = {}
    for u in units:
        m = {c: (sum(v) / len(v) if v else float("nan")) for c, v in acc[u].items()}
        out[f"L{u[0]}#{u[1]}"] = dict(m, token=label[u])
        print(f"L{u[0]:>2}#{u[1]:<10}({label[u]:<6}) "
              + " ".join(f"{m[c]:>+10.3f}" for c in conds))

    print(f"\n联合注入（io 位置）：self={sum(joint['self']) / max(len(joint['self']), 1):+.3f}  "
          f"cross={sum(joint['cross']) / max(len(joint['cross']), 1):+.3f}")

    (BASE / "feature_inject.json").write_text(json.dumps(dict(
        featset=a.featset, n_prompts=n_used,
        per_feature=out,
        joint=dict(self=sum(joint["self"]) / max(len(joint["self"]), 1),
                   cross=sum(joint["cross"]) / max(len(joint["cross"]), 1),
                   ld_clean=sum(joint["ld_clean"]) / max(n_used, 1),
                   ld_corr=sum(joint["ld_corr"]) / max(n_used, 1)),
    ), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {BASE / 'feature_inject.json'}")


if __name__ == "__main__":
    main()
