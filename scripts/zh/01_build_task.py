"""生成单模板的 en / zh 任务文件，附角色位置 sidecar。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (LANG, answer_tokens, build_pairs, load_model, n_tokens,
                    render, role_char_spans, spans_to_positions)

from identifiability.contract import PromptPair
from identifiability.data.ioi import make_task

OUT = Path("artifacts/crosslingual")
OUT.mkdir(parents=True, exist_ok=True)


def build(lang: str, tok, n: int = 100) -> None:
    pairs, roles_all = [], {}
    for rec in build_pairs(lang, n=n, seed=0):
        clean, corr = render(lang, rec), render(lang, rec, corrupted=True)
        good, bad = answer_tokens(lang, rec)
        pairs.append(PromptPair(
            id=rec["id"], clean=clean, corrupted=corr,
            answer_token=good, incorrect_answer_token=bad,
            answer_position=n_tokens(tok, clean) - 1,
        ))
        roles_all[rec["id"]] = spans_to_positions(
            tok, clean, role_char_spans(lang, rec, clean))

    spec = make_task(
        model_name="google/gemma-2-2b",
        transcoders="mntss/clt-gemma-2-2b-426k",
        prompts=pairs,
        tokenizer=tok,
        out_path=str(OUT / f"task_{lang}_single.json"),
    )
    (OUT / f"roles_{lang}.json").write_text(
        json.dumps(roles_all, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{lang}] {len(pairs)} 条 → {OUT}/task_{lang}_single.json")


def main():
    _, tok = load_model()
    for lang in ("en", "zh"):
        build(lang, tok)


if __name__ == "__main__":
    main()
