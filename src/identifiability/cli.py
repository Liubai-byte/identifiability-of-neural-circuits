"""命令行入口（typer）。

用法（在项目根目录、已 uv sync 后）：
    uv run identifiability make-task --out task.json
    uv run identifiability validate scores.json task.json
    uv run identifiability evaluate task.json \
        --attribution-graph ag.json \
        --activation-patching ap.json \
        --integrated-gradients ig.json
"""
from __future__ import annotations

from pathlib import Path

import typer

from identifiability.contract import ComponentScores, TaskSpec
from identifiability.data.ioi import make_task
from identifiability.pipeline import run_evaluation

app = typer.Typer(help="回路可辨识性项目 CLI", no_args_is_help=True)


@app.command()
def make_task(
    out: str = typer.Option("task.json", help="输出路径"),
    model_name: str = typer.Option("google/gemma-2-2b", help="模型名"),
    n: int = typer.Option(100, help="生成的 prompt 数量"),
    seed: int = typer.Option(0, help="随机种子"),
) -> None:
    """生成 task.json（输入契约文件，发给 A/B/C）。"""
    spec = make_task(model_name=model_name, n=n, seed=seed, out_path=out)
    typer.echo(f"已生成 {out}：{len(spec.prompts)} 个 prompt，{len(spec.layers)} 层")


@app.command()
def validate(
    scores: str = typer.Argument(..., help="scores.json 路径"),
    task: str = typer.Argument(..., help="task.json 路径"),
) -> None:
    """校验一份 scores.json 是否符合契约。"""
    spec = TaskSpec.from_json(task)
    cs = ComponentScores.from_json(scores)
    cs.ensure_valid(spec)
    typer.echo(f"OK：{scores}（method={cs.method}，{len(cs.component_scores)} 个组件）")


@app.command()
def evaluate(
    task: str = typer.Argument(..., help="task.json 路径"),
    attribution_graph: str = typer.Option(..., help="归因图 scores.json"),
    activation_patching: str = typer.Option(..., help="激活修补 scores.json"),
    integrated_gradients: str = typer.Option(..., help="内部积分梯度 scores.json"),
    k: int = typer.Option(10, help="top-k"),
    out: str = typer.Option("results", help="输出目录"),
) -> None:
    """读入三份 scores.json，输出一致性矩阵。"""
    result = run_evaluation(
        task,
        {
            "attribution_graph": attribution_graph,
            "activation_patching": activation_patching,
            "integrated_gradients": integrated_gradients,
        },
        k=k,
        out_dir=out,
    )
    typer.echo(f"Jaccard 重叠（top-{k}）：")
    typer.echo(result["jaccard_topk"].to_string())
    typer.echo("\nSpearman 秩相关：")
    typer.echo(result["spearman"].to_string())


if __name__ == "__main__":
    app()
