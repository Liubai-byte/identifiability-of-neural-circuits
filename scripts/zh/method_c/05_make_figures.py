#!/usr/bin/env python3
"""根据 Method C 机器可读结果生成热力图、散点图和逐层曲线。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import DEFAULT_CONFIG, conditions_from_config, load_config, output_root, semantic_score_map


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 Method C 跨语言图表")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--tag", default="full")
    return parser.parse_args()


def main() -> None:
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("生成图表需要 matplotlib；可先运行数值分析") from exc

    args = parse_args()
    config = load_config(args.config)
    names = list(conditions_from_config(config))
    roles = list(config["semantic"]["roles"])
    root = output_root(config)
    figure_dir = root / "figures" / args.tag
    figure_dir.mkdir(parents=True, exist_ok=True)

    scores = {}
    for name in names:
        path = root / "runs" / name / args.tag / "semantic_scores.json"
        scores[name] = semantic_score_map(json.loads(path.read_text(encoding="utf-8")))

    layers = sorted({layer for score in scores.values() for layer, _ in score})
    matrices = {
        name: np.array([[score.get((layer, role), 0.0) for role in roles] for layer in layers])
        for name, score in scores.items()
    }
    vmax = max(float(matrix.max()) for matrix in matrices.values()) or 1.0
    # 为颜色条保留独立列，避免它覆盖最后一张热力图及其横轴标签。
    fig = plt.figure(
        figsize=(5 * len(names) + 0.8, 8),
        constrained_layout=True,
    )
    grid = fig.add_gridspec(
        1,
        len(names) + 1,
        width_ratios=[1] * len(names) + [0.055],
        wspace=0.08,
    )
    axes = []
    for index in range(len(names)):
        axes.append(
            fig.add_subplot(
                grid[0, index],
                sharey=axes[0] if axes else None,
            )
        )
    colorbar_axis = fig.add_subplot(grid[0, -1])
    image = None
    for index, (axis, name) in enumerate(zip(axes, names)):
        image = axis.imshow(matrices[name], aspect="auto", origin="lower", vmin=0, vmax=vmax)
        axis.set_title(name)
        axis.set_xticks(range(len(roles)), roles, rotation=45, ha="right")
        axis.set_yticks(range(len(layers)), layers)
        axis.tick_params(labelleft=index == 0)
        axis.set_xlabel("semantic role")
    axes[0].set_ylabel("MLP layer")
    fig.colorbar(image, cax=colorbar_axis, label="|mean signed IG|")
    fig.suptitle("Method C cross-lingual semantic-role attribution")
    fig.savefig(figure_dir / "semantic_heatmaps.png", dpi=180)
    plt.close(fig)

    pairs = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
    fig, axes = plt.subplots(1, len(pairs), figsize=(5 * len(pairs), 4.5))
    if len(pairs) == 1:
        axes = [axes]
    for axis, (a, b) in zip(axes, pairs):
        units = sorted(set(scores[a]) & set(scores[b]))
        axis.scatter([scores[a][u] for u in units], [scores[b][u] for u in units], s=18, alpha=0.65)
        axis.set_title(f"{a} vs {b}")
        axis.set_xlabel(a)
        axis.set_ylabel(b)
    fig.tight_layout()
    fig.savefig(figure_dir / "pairwise_scatter.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for axis, role in zip(axes.flat, roles):
        for name in names:
            axis.plot(layers, [scores[name].get((layer, role), 0.0) for layer in layers], label=name)
        axis.set_title(role)
        axis.set_xlabel("layer")
        axis.set_ylabel("score")
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "role_layer_curves.png", dpi=180)
    plt.close(fig)
    print(f"图表已写入 {figure_dir}")


if __name__ == "__main__":
    main()
