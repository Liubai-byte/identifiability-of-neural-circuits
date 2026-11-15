#!/usr/bin/env python3
"""独立校验脚本：校验一份 scores.json 是否符合契约。

用法（项目根目录，已 uv sync）：
    uv run python scripts/validate_scores.py scores.json [task.json]
"""
from __future__ import annotations

import sys

from identifiability.contract import ComponentScores, TaskSpec


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)

    scores_path = sys.argv[1]
    task_path = sys.argv[2] if len(sys.argv) > 2 else None

    cs = ComponentScores.from_json(scores_path)
    spec = TaskSpec.from_json(task_path) if task_path else None
    errs = cs.validate(spec)

    if errs:
        print("校验失败：")
        for e in errs:
            print("  -", e)
        sys.exit(1)

    print(f"OK：{scores_path}（method={cs.method}，{len(cs.component_scores)} 个组件）")


if __name__ == "__main__":
    main()
