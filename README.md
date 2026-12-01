# Identifiability of Neural Circuit Explanations

本项目在 Gemma 2 2B 的 IOI（Indirect Object Identification）任务上，比较三种寻找神经回路的方法：归因图（A）、激活修补（B）和内部积分梯度（C）。评估重点是关键组件的 Top-k 重叠、整体排序一致性，以及 EN、ZH、ZH-EN-name 三个语言条件下的语义角色分数分布。现有结果的输入和分数口径说明见[多语言评估方案](docs/multilingual_evaluation_plan.md)。

## 运行

在仓库根目录、已准备好项目 Python 环境后执行统一入口：

```bash
uv run --no-sync identifiability workspace
```

**参数设置位置：[configs/workspace.yaml](configs/workspace.yaml)。**配置 `input_dir`、`methods`、`conditions`、`output.root` 和 `output.name`。默认 `mode: evaluate_existing` 读取已有 JSON 生成评估结果，不加载模型。改为 `mode: run_methods` 时，按 YAML 中选定的 A、B、C 顺序逐个运行，每个方法的语言条件也依次运行；这需要相应的模型与方法依赖。

每次运行会创建带 UTC 分钟时间戳的输出目录；同名时自动追加序号，不覆盖已有结果。默认输出位于 `results/multilingual_workspace/`：

| 输出位置 | 内容 |
|---|---|
| `fixed_language/<条件>/` | 逐个 layer×token 组件的分数、方法间 Top-k 重叠与排序指标、逐组件分歧。 |
| `fixed_method/<方法>/` | 跨 EN、ZH、ZH-EN-name 的角色分布、逐层角色分数与跨条件排序。 |
| `manifest.json`、`config_used.yaml` | 输入文件哈希、运行配置与来源记录。 |

B 的 attention head、26 层 MLP end 分数和 ZH-EN-name 定向修补统计在输出中分别标明分数定义；具体可比范围见[评估方案](docs/multilingual_evaluation_plan.md)。更多执行细节见[Workspace 使用说明](docs/workspace_guide.md)。

## 文件与目录

| 路径 | 内容 |
|---|---|
| `artifacts/` | 已有方法结果。`crosslingual/run_*` 是归因图结果；`crosslingual/method_b/` 保存激活修补的 EN/ZH 批次与 ZH-EN-name 补实验；`crosslingual/method_c/` 保存积分梯度的多语言结果。 |
| `configs/` | YAML 配置；`workspace.yaml` 是统一入口，`methods/`、`runs/` 保存其他方法和运行配置。 |
| `src/identifiability/` | Python 包核心实现，包括数据契约、三种方法、评估逻辑和 CLI。`data/crosslingual/ab_v1/` 保存冻结的三语言任务与角色映射。 |
| `scripts/` | 方法运行和现有结果评估所用的脚本；统一入口通过包内 CLI 调用这些实现。 |
| `data/` | 原始流程使用的项目数据。 |
| `results/` | 按时间戳生成的评估和实验输出，以及本地旧实验归档与恢复备份；通常被 Git 忽略，少量供文档引用的评估快照已归档。 |
| `docs/` | 评估方案、工作区使用说明和清理记录。 |
| `tests/` | 数据契约、方法和评估逻辑的检查。 |
| `third_party/`、`vendor/` | `circuit-tracer` 的 Git 源码指针和本地 wheel；现有 JSON 评估不依赖它们，重新运行归因图时需要准备该依赖。 |
| `pyproject.toml`、`uv.lock`、`.python-version` | 项目依赖、锁定版本与 Python 版本设置。 |

数据契约的字段定义见[CONTRACT.md](CONTRACT.md)。
