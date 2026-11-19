"""生成语码混用任务文件：中文模板 + 英文单 token 名。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "zh"))

from common import (answer_tokens, build_pairs, load_model, n_tokens,
                    render, role_char_spans, spans_to_positions)  # noqa: E402
from identifiability.contract import PromptPair  # noqa: E402
from identifiability.data.ioi import make_task  # noqa: E402

LANG_KEY = "zh_enname"
OUT = Path("artifacts/crosslingual")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    _, tok = load_model()
    pairs, roles_all = [], {}
    for rec in build_pairs(LANG_KEY, n=100, seed=0):
        clean = render(LANG_KEY, rec)
        corr = render(LANG_KEY, rec, corrupted=True)
        good, bad = answer_tokens(LANG_KEY, rec)
        pairs.append(PromptPair(
            id=rec["id"], clean=clean, corrupted=corr,
            answer_token=good, incorrect_answer_token=bad,
            answer_position=n_tokens(tok, clean) - 1,
        ))
        roles_all[rec["id"]] = spans_to_positions(
            tok, clean, role_char_spans(LANG_KEY, rec, clean))

    spec = make_task(
        model_name="google/gemma-2-2b",
        transcoders="mntss/clt-gemma-2-2b-426k",
        prompts=pairs,
        tokenizer=tok,
        out_path=str(OUT / f"task_{LANG_KEY}_single.json"),
    )
    (OUT / f"roles_{LANG_KEY}.json").write_text(
        json.dumps(roles_all, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{LANG_KEY}] {len(pairs)} 条 → {OUT}/task_{LANG_KEY}_single.json")
    print(f"样例 clean: {pairs[0].clean!r}")
    print(f"样例 corr : {pairs[0].corrupted!r}")
    print(f"答案位置  : {pairs[0].answer_position}（序列长 {n_tokens(tok, pairs[0].clean)}）")


if __name__ == "__main__":
    main()
