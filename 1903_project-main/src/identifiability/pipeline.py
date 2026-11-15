"""编排：读三个方法的 scores.json -> 校验 -> 对齐 -> 评估 -> 写结果。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from identifiability.alignment.granularity import align_scores
from identifiability.contract import ComponentScores, TaskSpec
from identifiability.eval.overlap import (
    pairwise_jaccard,
    pairwise_kendall,
    pairwise_spearman,
)


def run_evaluation(
    task_path: str | Path,
    scores_paths: dict[str, str | Path],
    k: int = 10,
    out_dir: str | Path = "results",
) -> dict[str, Any]:
    """读入 task.json 与三份 scores.json，输出一致性矩阵。

    scores_paths: {"attribution_graph": ..., "activation_patching": ...,
                   "integrated_gradients": ...}
    """
    spec = TaskSpec.from_json(task_path)
    errs = spec.validate()
    if errs:
        raise ValueError("TaskSpec 校验失败：\n  - " + "\n  - ".join(errs))

    named: dict[str, dict[tuple[int, int], float]] = {}
    for name, p in scores_paths.items():
        cs = ComponentScores.from_json(p)
        cs.ensure_valid(spec)
        if cs.model_name != spec.model_name:
            raise ValueError(f"{name}: model_name 不匹配（{cs.model_name} != {spec.model_name}）")
        if cs.task != spec.task:
            raise ValueError(f"{name}: task 不匹配（{cs.task} != {spec.task}）")
        # 对齐到完整 (layer, token) 网格，缺失补 0，保证三者 key 空间一致
        named[name] = align_scores(cs.component_scores, spec.layers, spec.token_positions)

    jacc = pairwise_jaccard(named, k=k)
    spear = pairwise_spearman(named)
    kend = pairwise_kendall(named)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jacc.to_json(out / "jaccard_topk.json", orient="index", indent=2, force_ascii=False)
    spear.to_json(out / "spearman.json", orient="index", indent=2, force_ascii=False)
    kend.to_json(out / "kendall.json", orient="index", indent=2, force_ascii=False)

    return {"jaccard_topk": jacc, "spearman": spear, "kendall": kend}
