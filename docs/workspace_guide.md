# Workspace 使用说明

## 统一 YAML 入口

在仓库根目录执行：

```bash
uv run --no-sync identifiability workspace
```

**参数设置位置：[configs/workspace.yaml](../configs/workspace.yaml)。**在其中设置 `input_dir`、`methods`、`conditions`、`output.root` 和自定义的 `output.name`。默认 `mode: evaluate_existing` 读取现有结果；不会加载模型。每次创建 `results/multilingual_workspace/<名称>_<UTC分钟>/`，重名时自动增加序号，避免覆盖。

结果目录的 `fixed_language/<条件>/` 有每个 layer×token 的分数长表、组件排序、Top-k overlap 和逐组件分歧；`fixed_method/<方法>/` 有 EN、ZH、ZH-EN-name 的角色分布、layer×role 分数和跨条件排序。B 的 attention head、26 层 MLP end 和 79 对定向实验分别标记分数口径。

若把 `mode` 改为 `run_methods`，同一命令会按 YAML 中 `methods` 的顺序逐个方法、逐个语言条件执行，前一个完成后才开始下一个。A 调用现有 `run_full.py`，B/C 调用单方法 runner。当前本机 `.venv` 缺少 `circuit_tracer`，默认 `models/gemma-2-2b` 也不存在；重跑模型前需准备依赖及模型路径。只评估已有 JSON 无须这些资源。

最新统一结果：[abc_multilingual_20261201T0249Z](../results/multilingual_workspace/abc_multilingual_20261201T0249Z/README.md)。指标范围与结论见[多语言评估方案](multilingual_evaluation_plan.md)。B 的 ZH-EN-name 定向实验只有末位 token、MLP 23–25 层的带符号效应，与 26 层重要性排名分开保存。

## 目录

| 目录 | 用途 |
|---|---|
| `artifacts/` | 保留各方法的原始分数和实验产物。`crosslingual/method_b/` 含 pilot、followup、heldout 和 ZH-EN-name 补实验；`method_c/` 含 IG 多语言结果；`run_en/`、`run_zh/`、`run_zh_enname/` 含 A 的结果。 |
| `configs/` | YAML 输入路径与评估/运行参数；`workspace.yaml` 是统一入口。 |
| `data/` | 原始流程使用的项目数据。冻结的三语言 A 任务与角色映射位于 `src/identifiability/data/crosslingual/ab_v1/`。 |
| `docs/` | 评估方案、使用说明及清理记录。 |
| `results/` | 按时间戳生成的评估报告、旧实验归档与本地恢复备份。新结果在 `results/multilingual_workspace/`；通常被 Git 忽略。 |
| `scripts/` | 可执行的 runner 和评估脚本；历史的一次性脚本保存在 `results/legacy_experiments/`。 |
| `src/identifiability/` | Python 包核心代码，含方法实现、数据结构、通用评估逻辑。 |
| `tests/` | 数据契约、方法和评估逻辑的检查。 |
| `third_party/` | `circuit-tracer` 的 Git submodule 指针；当前缺少 `.gitmodules` URL 映射，工作树源码未检出。 |
| `vendor/` | 本地 `circuit-tracer` wheel；尚未接入 uv 自动安装，评估现有 JSON 不依赖它。 |

## 数据解释边界

A、B、C 的现有任务样本并非完全相同。方法间 Top-k Jaccard、Spearman、Kendall 只能作描述性比较。B 的 26 层 end 排序和 79 对定向修补结果不可混为一个指标；后者的配对置信区间来自原始统计 JSON，当前归档没有逐对原始文件，不能从这个 JSON 重算 bootstrap。

当前 `integration/multilingual-yaml` 分支仍处于未完成合并状态。本次修改没有提交或推送。
