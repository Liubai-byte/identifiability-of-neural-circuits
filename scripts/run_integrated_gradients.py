#!/usr/bin/env python3
"""方法三（内部积分梯度 / EAP-IG）正式运行入口。

读取 task.json，跑 ``IntegratedGradients.score()``，落盘 scores_integrated_gradients.json。

用法（项目根目录，已 uv sync）：
    uv run python scripts/run_integrated_gradients.py task_discovery.json
    uv run python scripts/run_integrated_gradients.py task_discovery.json \
        -o scores_integrated_gradients.json --n-steps 30 --device cuda --dtype bfloat16
"""

from __future__ import annotations

import argparse
import hashlib

from identifiability.contract import TaskSpec
from identifiability.methods.integrated_gradients import IntegratedGradients


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="运行方法三：内部积分梯度（EAP-IG @ node 级）"
    )
    p.add_argument("task", help="task.json 路径")
    p.add_argument(
        "-o",
        "--out",
        default="scores_integrated_gradients.json",
        help="输出 scores.json 路径",
    )
    p.add_argument(
        "--n-steps", type=int, default=30, help="积分路径离散点个数（越大越准、越慢）"
    )
    p.add_argument(
        "--baseline",
        choices=["corrupted", "zero"],
        default="corrupted",
        help="积分基线：corrupted（污染 prompt 激活）或 zero（零向量）",
    )
    p.add_argument("--device", default=None, help="计算设备，默认自动选择 cuda/mps/cpu")
    p.add_argument(
        "--dtype", default="bfloat16", help="模型精度，如 bfloat16 / float32"
    )
    p.add_argument(
        "--model-path",
        default=None,
        help="本地模型目录（如 models/gemma-2-2b），传了则离线加载、跳过 HF 下载",
    )
    p.add_argument(
        "--position-alignment",
        choices=["absolute", "answer_relative"],
        default="answer_relative",
        help="token 位置对齐方式（与 B 的 activation_patching 约定一致，默认 answer_relative）",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    task = TaskSpec.from_json(args.task)

    # 方法三：内部积分梯度
    result = IntegratedGradients(
        n_steps=args.n_steps,
        baseline=args.baseline,
        device=args.device,
        dtype=args.dtype,
        position_alignment=args.position_alignment,
        model_path=args.model_path,
    ).score(task)

    # 复现元数据（与 B 的 activation_patching RUN.md 约定一致）：
    # 记录 task 文件名、切分、prompt 数量，以及 prompt ID 的 SHA-256，
    # 供 D 核验三种方法用的是同一批 discovery 样例。
    prompt_ids_sha256 = hashlib.sha256(
        "\n".join(prompt.id for prompt in task.prompts).encode()
    ).hexdigest()
    result.method_params.update(
        {
            "task_file": args.task,
            "split": "discovery",
            "num_prompts": len(task.prompts),
            "prompt_ids_sha256": prompt_ids_sha256,
        }
    )

    # 落盘前自查（不通过会抛错）
    result.ensure_valid(task)
    result.to_json(args.out)
    print(
        f"已写出 {args.out}：{len(result.component_scores)} 个组件（method={result.method}）"
    )


if __name__ == "__main__":
    main()
