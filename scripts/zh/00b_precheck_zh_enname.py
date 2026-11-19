"""语码混用前置检查：中文模板 + 英文单 token 名。

除了常规检查，额外测两件事：
  1. 答案前缀：" Mary" 与 "Mary" 哪个才能让模型给出高 logit diff
  2. 序列长度是否仍然唯一（英文名在中文上下文里可能被拆成多 token）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "zh"))
from common import (LANG, build_pairs, load_model, logit_diff, n_tokens,
                    render, role_char_spans, single_id, spans_to_positions)  # noqa: E402

LANG_KEY = "zh_enname"
OUT = Path("artifacts/crosslingual")
OUT.mkdir(parents=True, exist_ok=True)
N = 100


def main():
    model, tok = load_model()
    cfg = LANG[LANG_KEY]
    pairs = build_pairs(LANG_KEY, n=N, seed=0)

    print(f"模板: {cfg['template']}")
    print(f"样例: {render(LANG_KEY, pairs[0])!r}")

    # 1. 名字是否单 token
    bad = [x for x in cfg["names"]
           if len(tok.encode(x, add_special_tokens=False)) != 1]
    print(f"\n非单 token 名字: {bad or '无'}")

    # 2. 短语整体是否被拆开（关键：英文名夹在汉字之间）
    probe = render(LANG_KEY, pairs[0])
    ids = tok.encode(probe, add_special_tokens=True)
    print(f"\n样例 token 化（{len(ids)} 个）: {[tok.decode([i]) for i in ids]}")

    rows, skip = [], 0
    with torch.inference_mode():
        for rec in pairs:
            clean, corr = render(LANG_KEY, rec), render(LANG_KEY, rec, corrupted=True)
            try:
                if n_tokens(tok, clean) != n_tokens(tok, corr):
                    skip += 1
                    continue
                spans = role_char_spans(LANG_KEY, rec, clean)
                roles = spans_to_positions(tok, clean, spans)
                if len(roles["io"]) != 1 or len(roles["s2"]) != 1:
                    skip += 1
                    continue
            except Exception as e:
                print(f"  skip {rec['id']}: {e}")
                skip += 1
                continue

            ct = model.to_tokens(clean, prepend_bos=True)
            kt = model.to_tokens(corr, prepend_bos=True)
            if ct.shape != kt.shape:
                skip += 1
                continue
            pos = int(ct.shape[-1]) - 1

            io_name = cfg["names"][rec["io_i"]]
            s_name = cfg["names"][rec["s_i"]]

            # 两种前缀都测
            res = {}
            for tag, pre in (("space", " "), ("none", "")):
                try:
                    gid = single_id(tok, pre + io_name)
                    bid = single_id(tok, pre + s_name)
                except ValueError as e:
                    res[tag] = None
                    continue
                lg_c = model(ct, return_type="logits")
                lg_k = model(kt, return_type="logits")
                res[tag] = dict(
                    ld_clean=logit_diff(lg_c, pos, gid, bid),
                    ld_corr=logit_diff(lg_k, pos, gid, bid),
                )

            rows.append(dict(id=rec["id"], seq_len=int(ct.shape[-1]),
                             **{f"{k}_{m}": v[m] for k, v in res.items() if v
                                for m in ("ld_clean", "ld_corr")}))

    n_ok = len(rows)
    print(f"\n可用样本: {n_ok}/{len(pairs)}（跳过 {skip}）")
    print(f"序列长度集合: {sorted({r['seq_len'] for r in rows})}")

    for tag, label in (("space", '前缀 " Mary"'), ("none", '前缀 "Mary"')):
        vals = [r[f"{tag}_ld_clean"] for r in rows if f"{tag}_ld_clean" in r]
        if not vals:
            print(f"\n{label}: 全部失败（不是单 token）")
            continue
        acc = sum(v > 0 for v in vals) / len(vals)
        corr = [r[f"{tag}_ld_corr"] for r in rows if f"{tag}_ld_corr" in r]
        print(f"\n{label}（n={len(vals)}）")
        print(f"  clean logit diff = {sum(vals)/len(vals):+.3f}")
        print(f"  corrupted        = {sum(corr)/len(corr):+.3f}")
        print(f"  准确率           = {acc:.3f}")

    (OUT / "precheck_zh_enname.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {OUT / 'precheck_zh_enname.json'}")


if __name__ == "__main__":
    main()
