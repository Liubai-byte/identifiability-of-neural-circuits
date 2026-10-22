#!/usr/bin/env python3
"""D 的 accuracy 测试：底模 Gemma 2 2B 跑 IOI，评估模型真实能力。

用法一（YAML 配置，推荐）：
    uv run python scripts/test_accuracy.py --config configs/accuracy.yaml

用法二（命令行，可覆盖 YAML）：
    uv run python scripts/test_accuracy.py task.json --n 500 --out results/accuracy.json

优先级：默认 < YAML < 命令行参数。

指标：
    accuracy                     argmax == answer_token 的比例
    logit_diff_positive_rate     logit(answer)-logit(incorrect) > 0 的比例
    logit_diff_mean / median     目标量 logit_diff 的分布（越大越自信）
    answer_position_mismatches   task.json 存的 answer_position 与真实末位位置的差异条数
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from identifiability.config import load_yaml
from identifiability.contract import TaskSpec
from identifiability.model.loader import load_gemma2_2b


def test_accuracy(prompts, model, tok) -> dict:
    import torch

    n_ok = n_ld = n_pos = 0
    logit_diffs: list[float] = []
    per: list[dict] = []

    for p in prompts:
        ids = tok(p.clean, return_tensors="pt").input_ids.to(model.device)  # (1, L)
        with torch.no_grad():
            logits = model(ids).logits[0]  # (L, vocab)

        last = int(ids.shape[1] - 1)  # 真实末位（"to"）位置
        if last != p.answer_position:
            n_pos += 1

        ans_id = tok.encode(p.answer_token, add_special_tokens=False)[0]
        wrong_id = tok.encode(p.incorrect_answer_token, add_special_tokens=False)[0]

        pred_id = int(logits[last].argmax())
        ok = pred_id == ans_id
        n_ok += ok
        ld = float(logits[last, ans_id] - logits[last, wrong_id])
        logit_diffs.append(ld)
        n_ld += ld > 0

        per.append({
            "id": p.id,
            "pred": tok.decode([pred_id]),
            "answer": p.answer_token,
            "exact": ok,
            "logit_diff": ld,
            "stored_pos": p.answer_position,
            "true_last_pos": last,
        })

    n = len(prompts)
    return {
        "n": n,
        "accuracy": n_ok / n,
        "logit_diff_positive_rate": n_ld / n,
        "logit_diff_mean": statistics.mean(logit_diffs),
        "logit_diff_median": statistics.median(logit_diffs),
        "answer_position_mismatches": n_pos,
        "per_prompt": per,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="D 的 IOI accuracy 测试（底模 Gemma 2 2B）")
    ap.add_argument("task", nargs="?", default=None, help="task.json 路径（也可由 --config 提供）")
    ap.add_argument("--config", default=None, help="YAML 配置（task/n/dtype/device/out）")
    ap.add_argument("--n", type=int, default=None, help="只测前 n 条；0=全部")
    ap.add_argument("--out", default=None, help="结果输出路径")
    ap.add_argument("--dtype", default=None, choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default=None, help="cuda / mps / cpu，默认自动")
    args = ap.parse_args()

    cfg = load_yaml(args.config) if args.config else {}
    task = args.task or cfg.get("task")
    if not task:
        ap.error("需要 task 路径：命令行传，或用 --config 指定含 task 字段的 YAML")

    n = args.n if args.n is not None else int(cfg.get("n", 0))
    out = args.out or cfg.get("out", "results/accuracy.json")
    dtype = args.dtype or cfg.get("dtype", "bfloat16")
    device = args.device or cfg.get("device")

    spec = TaskSpec.from_json(task)
    prompts = spec.prompts[:n] if n > 0 else spec.prompts
    print(f"共 {len(prompts)} 条 prompt；加载底模 + tokenizer（一次）...")

    model, tok = load_gemma2_2b(device=device, dtype=dtype)
    result = test_accuracy(prompts, model, tok)

    print(f"accuracy                   = {result['accuracy']:.4f}")
    print(f"logit_diff_positive_rate   = {result['logit_diff_positive_rate']:.4f}")
    print(f"logit_diff_mean            = {result['logit_diff_mean']:.4f}")
    print(f"logit_diff_median          = {result['logit_diff_median']:.4f}")
    print(f"answer_position_mismatches = {result['answer_position_mismatches']}")

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()
