"""中文 IOI 可行性前置检查：不达标就不要继续后面的实验。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (LANG, build_pairs, answer_tokens, load_model, logit_diff,
                    n_tokens, render, role_char_spans, single_id, spans_to_positions)

OUT = Path("artifacts/crosslingual")
OUT.mkdir(parents=True, exist_ok=True)
N = 100


def check_lang(model, tok, lang: str) -> dict:
    cfg = LANG[lang]
    pairs = build_pairs(lang, n=N, seed=0)

    # 1. 词表层面的单 token 检查
    bad_names = [x for x in cfg["names"] if len(tok.encode(x, add_special_tokens=False)) != 1]
    bad_ans = []
    for rec in pairs[:20]:
        good, bad = answer_tokens(lang, rec)
        if len(tok.encode(good, add_special_tokens=False)) != 1:
            bad_ans.append(good)
    print(f"[{lang}] 非单 token 名字：{bad_names}")
    print(f"[{lang}] 非单 token 答案样例：{sorted(set(bad_ans))[:5]}")

    rows, skipped = [], 0
    with torch.inference_mode():
        for rec in pairs:
            clean, corr = render(lang, rec), render(lang, rec, corrupted=True)
            try:
                if n_tokens(tok, clean) != n_tokens(tok, corr):
                    skipped += 1
                    continue
                good, bad = answer_tokens(lang, rec)
                good_id, bad_id = single_id(tok, good), single_id(tok, bad)
                spans = role_char_spans(lang, rec, clean)
                roles = spans_to_positions(tok, clean, spans)
            except Exception as e:  # 结构不平行就跳过并记账
                print(f"  skip {rec['id']}: {e}")
                skipped += 1
                continue

            clean_t = model.to_tokens(clean, prepend_bos=True)
            corr_t = model.to_tokens(corr, prepend_bos=True)
            if clean_t.shape != corr_t.shape:
                skipped += 1
                continue
            pos = int(clean_t.shape[-1]) - 1
            if len(roles["io"]) != 1 or len(roles["s2"]) != 1:
                skipped += 1
                continue

            ld_clean = logit_diff(model(clean_t, return_type="logits"), pos, good_id, bad_id)
            ld_corr = logit_diff(model(corr_t, return_type="logits"), pos, good_id, bad_id)
            rows.append(dict(id=rec["id"], ld_clean=ld_clean, ld_corr=ld_corr,
                             seq_len=int(clean_t.shape[-1]),
                             answer_pos=pos,
                             roles={k: v for k, v in roles.items()}))

    n_ok = len(rows)
    acc = sum(r["ld_clean"] > 0 for r in rows) / max(n_ok, 1)
    report = dict(
        lang=lang, n_built=len(pairs), n_usable=n_ok, n_skipped=skipped,
        baseline_logit_diff=sum(r["ld_clean"] for r in rows) / max(n_ok, 1),
        corrupted_logit_diff=sum(r["ld_corr"] for r in rows) / max(n_ok, 1),
        accuracy=acc,
        distinct_seq_lens=sorted({r["seq_len"] for r in rows}),
        role_positions=sorted({
            json.dumps({k: sorted(v) for k, v in r["roles"].items()},
                       ensure_ascii=False, sort_keys=True)
            for r in rows
        })[:1],
    )
    return report


def main():
    model, tok = load_model()
    reports = {lang: check_lang(model, tok, lang) for lang in ("en", "zh")}
    path = OUT / "precheck.json"
    path.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    for lang, r in reports.items():
        print(f"\n=== {lang} ===")
        print(f"  可用样本 {r['n_usable']}/{r['n_built']}（跳过 {r['n_skipped']}）")
        print(f"  序列长度集合 {r['distinct_seq_lens']}")
        print(f"  clean logit_diff {r['baseline_logit_diff']:.3f}")
        print(f"  corrupted logit_diff {r['corrupted_logit_diff']:.3f}")
        print(f"  准确率 {r['accuracy']:.3f}")
    print(f"\n写入 {path}")


if __name__ == "__main__":
    main()
