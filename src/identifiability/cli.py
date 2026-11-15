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
from typing import Optional

import typer

from identifiability.contract import ComponentScores, TaskSpec
from identifiability.data.ioi import make_task as build_task
from identifiability.data.splits import split_prompts_by_count
from identifiability.pipeline import run_evaluation

app = typer.Typer(help="回路可辨识性项目 CLI", no_args_is_help=True)


@app.command()
def make_task(
    config: Optional[str] = typer.Option(None, "--config", help="YAML 配置（可含 model_name/n/seed/out/transcoders）"),
    out: Optional[str] = typer.Option(None, help="输出路径（覆盖 config）"),
    model_name: Optional[str] = typer.Option(None, help="模型名（覆盖 config）"),
    n: Optional[int] = typer.Option(None, help="生成的 prompt 数量（覆盖 config）"),
    seed: Optional[int] = typer.Option(None, help="随机种子（覆盖 config）"),
) -> None:
    """生成 task.json（输入契约文件，发给 A/B/C）。可用 --config 走 YAML。"""
    from identifiability.config import load_yaml

    cfg = load_yaml(config) if config else {}
    out = out or cfg.get("out", "task.json")
    model_name = model_name or cfg.get("model_name", "google/gemma-2-2b")
    n = n if n is not None else int(cfg.get("n", 100))
    seed = seed if seed is not None else int(cfg.get("seed", 0))
    transcoders = cfg.get("transcoders")

    kwargs = dict(model_name=model_name, n=n, seed=seed, out_path=out)
    if transcoders is not None:
        kwargs["transcoders"] = transcoders

    spec = build_task(**kwargs)
    typer.echo(f"已生成 {out}：{len(spec.prompts)} 个 prompt，{len(spec.layers)} 层")


@app.command()
def split(
    task: Optional[str] = typer.Argument(None, help="输入 task.json 路径（可由 --config 提供）"),
    config: Optional[str] = typer.Option(None, "--config", help="YAML 配置（task/discovery/validation/test/seed/out_dir）"),
    discovery: Optional[int] = typer.Option(None, help="discovery（A/B/C 归因集）条数，覆盖 config"),
    validation: Optional[int] = typer.Option(None, help="validation（可选调参集）条数，覆盖 config"),
    test: Optional[int] = typer.Option(None, help="test（D 私有消融集）条数，覆盖 config"),
    seed: Optional[int] = typer.Option(None, help="随机种子，覆盖 config"),
    out_dir: Optional[str] = typer.Option(None, help="输出目录，覆盖 config"),
) -> None:
    """把 task.json 切成 discovery/validation/test 三份子任务，供 A/B/C 归因与 D 消融。"""
    from identifiability.config import load_yaml

    cfg = load_yaml(config) if config else {}
    task = task or cfg.get("task")
    if not task:
        typer.echo("需要 task 路径：命令行传，或用 --config 指定含 task 字段的 YAML", err=True)
        raise typer.Exit(code=1)

    discovery = discovery if discovery is not None else int(cfg.get("discovery", 100))
    validation = validation if validation is not None else int(cfg.get("validation", 0))
    test = test if test is not None else int(cfg.get("test", 100))
    seed = seed if seed is not None else int(cfg.get("seed", 0))
    out_dir = out_dir or cfg.get("out_dir") or str(Path(task).parent)

    spec = TaskSpec.from_json(task)
    d, v, t = split_prompts_by_count(
        spec.prompts, discovery=discovery, validation=validation, test=test, seed=seed
    )

    stem = Path(task).stem
    for suffix, prompts in (("discovery", d), ("validation", v), ("test", t)):
        if not prompts:
            continue
        sub = TaskSpec(
            task=spec.task,
            model_name=spec.model_name,
            transcoders=spec.transcoders,
            metric=spec.metric,
            schema_version=spec.schema_version,
            layers=spec.layers,
            token_positions=spec.token_positions,
            prompts=prompts,
        )
        path = Path(out_dir) / f"{stem}_{suffix}.json"
        sub.to_json(path)
        typer.echo(f"{path}（{len(prompts)} 条）")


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
