# Identifiability of Neural Circuit Explanations

> 在**同一个预训练模型、同一个任务、同一批输入**上，把三种「找回路」方法（归因图 / 激活修补 / 内部积分梯度）并排跑一遍，用**重叠度、排序一致性、受控干预**三个量，回答一个机械可解释性里的核心难题：**多个都能通过因果验证的候选回路，到底一不一致？谁更可信？**（identifiability）

---

## 目录

1. [项目一句话](#项目一句话)
2. [研究问题与目标](#研究问题与目标)
3. [三种方法速览](#三种方法速览)
4. [技术选型总览](#技术选型总览)
5. [代码框架设计](#代码框架设计)
6. [包管理器选择](#包管理器选择)

> ⚠️ **四人协作必读**：三种方法的输入/输出格式约定见 **[`CONTRACT.md`](CONTRACT.md)**。A/B/C 对每份冻结的 `TaskSpec` 各交一份合规的 `scores.json`；D 只消费通过校验的结果。跨语言交接规范见下文。
7. [虚拟环境初次启动（Step by Step）](#虚拟环境初次启动step-by-step)
8. [依赖清单](#依赖清单)
9. [快速上手：跑通一条 pipeline](#快速上手跑通一条-pipeline)
10. [节点粒度对齐（统一单位）](#节点粒度对齐统一单位)
11. [数据与模型下载](#数据与模型下载)
12. [团队分工 → 代码模块映射](#团队分工--代码模块映射)
13. [可交付物](#可交付物)
14. [已知风险与坑](#已知风险与坑)
15. [小组协作规范（跨语言扩展前必读）](#小组协作规范跨语言扩展前必读)

---

## 项目一句话

比较三种 circuit discovery 方法，量化它们找到的回路有多少重叠、排序是否一致、消融后谁更能解释行为，从而把「identifiability 是方法论担忧」变成**一个可复现的数字**。

---

## 研究问题与目标

| 编号 | 问题 | 对应指标 |
|---|---|---|
| **RQ1（一致性）** | 三种方法找到的关键节点/边，两两重叠多少？ | Jaccard 重叠 |
| **RQ2（分歧来源）** | 分歧来自哪？偏好 attention 还是 MLP？混入间接效应？ | 方法间偏好分析 |
| **RQ3（谁更可信）** | 谁的 top-k 回路消融后最能解释行为（因果有效性最高）？ | 消融 accuracy drop / loss increase |

**核心假设（H1/H2）**：三方法只有部分重叠（尤其 attention vs MLP 权重分配分歧最大）；归因图在因果有效性上优于纯梯度归因。

---

## 三种方法速览

| 方法 | 实现工具 | 组件打分方式 | 哲学 |
|---|---|---|---|
| **归因图（Attribution graphs）** | `circuit-tracer` + 预训练 transcoder | 聚合后的特征贡献 | 在可解释副本上做透明追踪 |
| **激活修补（Activation patching）** | `TransformerLens` 组件干预 | 实测干预效应 | 因果实验（金标准） |
| **内部积分梯度（Internal IG）** | `EAP-IG` @ node 级 | 内部归因分数 | 相关性 / 灵敏度分析 |

> 统一单位：**`MLP 层 × token 位置`**。归因图的 CLT 特征映射回它「写入」的那一层 MLP；激活修补直接在该粒度 patch；EAP-IG 也在该粒度聚合。详见 [节点粒度对齐](#节点粒度对齐统一单位)。

---

## 技术选型总览

| 项 | 选择 | 说明 |
|---|---|---|
| 模型 | **Gemma 2 2B** | 带 GemmaScope 预训练 transcoder，直接跑归因图 |
| 任务 | **IOI（Indirect Object Identification）** | 机制已被摸清，有黄金回路可对照 |
| 归因图 | `circuit-tracer` + `sae_lens`（transcoder 字典） | 方法一 |
| 激活修补 | `transformer_lens` | 方法二 |
| 梯度归因 | `EAP-IG`（自实现，hook + 积分梯度） | 方法三 |
| 一致性 | `scipy`（Spearman/Kendall）+ 自写 Jaccard | 评估 |
| 配置/CLI | `hydra`（或 `pydantic`+`typer`） | 复现配置 |

> **给组员的建议**：不要自己训练 SAE/CLT（要 GPU、易翻车），全部用现成字典 + 现成库。90% 的工作是「跑实验 + 统一框架 + 写分析」。

---

## 代码框架设计

### 设计原则

1. **三方法共用一个接口**：所有方法都产出统一的 `ComponentScores`，evaluator 不关心方法内部差异。
2. **对齐是独立模块**：节点粒度映射（feature → MLP 层 × token 位置）单独一层，是项目最核心的工程工作量。
3. **配置驱动复现**：checkpoint、prompt 对、top-k、组件范围全部进配置文件，保证四人可复现。

### 目录结构

```
Identifiability of Neural Circuit Explanations/
├── README.md                      # 本文件
├── pyproject.toml                 # 项目元数据 + 依赖（uv 管理）
├── uv.lock                        # 锁文件（提交进 git，保证环境一致）
├── .python-version                # 固定 Python 3.11
├── .gitignore                     # 忽略 .venv/ results/ data/ 大模型权重
│
├── configs/                       # 实验配置
│   ├── base.yaml                  # 公共默认（模型、top-k、随机种子）
│   └── ioi_gemma2b.yaml           # IOI + Gemma 2 2B 主实验
│
│
├── src/identifiability/           # 主包
│   ├── __init__.py
│   ├── config.py                  # 配置 dataclass（对齐 configs/*.yaml）
│   │
│   ├── data/
│   │   ├── ioi.py                 # 加载/构建 IOI clean↔corrupted prompt 对
│   │   └── splits.py              # discovery / validation / test 三段切分
│   │
│   ├── model/
│   │   ├── loader.py              # 加载 Gemma 2 2B（TransformerLens / HF）
│   │   └── transcoders.py         # 加载 GemmaScope transcoder 字典（sae_lens）
│   │
│   ├── methods/                   # ★ 三种方法，各自一个文件
│   │   ├── base.py                # CircuitMethod 抽象基类 + ComponentScores
│   │   ├── attribution_graph.py   # 方法一：circuit-tracer
│   │   ├── activation_patching.py # 方法二：TransformerLens 干预
│   │   └── integrated_gradients.py# 方法三：EAP-IG @ node 级
│   │
│   ├── alignment/                 # ★ 统一节点粒度
│   │   └── granularity.py         # feature → (MLP layer, token pos) 映射
│   │
│   ├── eval/                      # ★ evaluator（D 负责）
│   │   ├── overlap.py             # Jaccard + Spearman/Kendall
│   │   ├── causal_validity.py     # 消融 on/off → accuracy drop
│   │   └── golden_circuit.py      # （可选）黄金回路 precision/recall
│   │
│   ├── pipeline.py                # 编排：跑三方法 → 对齐 → 评估
│   └── cli.py                     # 命令行入口（typer/click）
│
├── scripts/                       # 可运行脚本
│   ├── run_discovery.py           # 只跑「找回路」，缓存 ComponentScores
│   ├── run_eval.py                # 只跑「评估」，读缓存
│   └── run_all.py                 # 端到端
│
├── notebooks/                     # 探索性 demo（第 1 周复现各库自带 demo）
├── results/                       # 输出：矩阵、曲线、回路图（git 忽略）
└── tests/                         # 单元测试（对齐映射、指标函数）
```

### 关键抽象

```python
# ComponentScores：三种方法统一的产出物
# key = (mlp_layer, token_position)，value = 重要性分数
ComponentScores = {
    "scores":  dict[tuple[int, int], float],
    "method":  str,              # "attribution_graph" | "activation_patching" | "integrated_gradients"
    "meta":    dict,             # 模型、prompt、replacement-model error 等
}

# CircuitMethod：三种方法必须实现的接口
class CircuitMethod(ABC):
    def score(self, prompts: list[PromptPair]) -> ComponentScores: ...
```

### 数据流

```
IOI prompt 对
   │
   ├─► methods/attribution_graph   ──► ComponentScores
   ├─► methods/activation_patching ──► ComponentScores
   └─► methods/integrated_gradients──► ComponentScores
              │  （三个都对齐到同一个 key 空间）
              ▼
        alignment/granularity   （feature → MLP 层 × token 位置）
              ▼
        eval/overlap      → Jaccard / Spearman / Kendall
        eval/causal_validity → 消融 accuracy drop
        eval/golden_circuit  →（可选）precision / recall
              ▼
        results/  （矩阵、曲线、回路图、报告）
```

---

## 协作接口（输入输出格式）

> **这是四人协作最关键的一份约定**：方法实现者（A/B/C）各写一个方法，评估者（D）统一收结果——双方**只通过两个 JSON 文件交接**，互不依赖对方代码、互不共享环境。

- 完整规范与字段说明：**`CONTRACT.md`**（必读，本项目的「接口文档」，内含完整 JSON 字段示例）。
- 代码层唯一事实来源：`src/identifiability/contract.py`（`TaskSpec` / `PromptPair` / `ComponentScores` + 校验函数）。

| 文件 | 谁产生 | 谁消费 | 内容 |
|---|---|---|---|
| `task.json`（输入） | D | A/B/C | 模型/transcoder、组件范围 `(MLP 层 × token 位置)`、clean↔corrupted prompt 对 |
| `scores.json`（输出） | A/B/C | D | 统一单位的 `(layer, token_position) → 重要性分数` |

校验命令：

```bash
uv run python scripts/validate_scores.py path/to/scores.json path/to/task.json
```

---

## 包管理器选择

**主选：`uv`（Astral）** —— 一个工具同时管 Python 版本、虚拟环境、依赖与锁文件。

为什么用它而不是 pip/conda：

| 需求 | uv 的表现 |
|---|---|
| 依赖栈难缠（torch + transformer-lens + sae-lens + circuit-tracer） | `uv.lock` 锁死所有版本，四人环境完全一致 |
| 装包速度 | 比 pip/conda 快一个数量级 |
| Python 版本固定 | `.python-version` 锁 3.11，`uv` 自动装对版本 |
| 加依赖 | `uv add <pkg>` 一条命令，自动更新 `pyproject.toml` + 锁文件 |

**备选：conda / mamba** —— 当在 **Linux + NVIDIA GPU** 上跑、PyTorch CUDA 轮子装不上时，用 `mamba` 装 `pytorch-cuda` 更省心。日常（尤其本机是 macOS / Apple Silicon）用 uv 就够。

**Python 版本固定为 3.11**：`transformer_lens`、`sae_lens`、`circuit-tracer`、`nnsight` 等 mech-interp 生态对 3.12+ 支持滞后，3.11 是当前兼容性最好的选择。

---

## 虚拟环境初次启动（Step by Step）

### 0. 一次性安装 uv

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
# 重开终端让 uv 生效，或手动 source
source ~/.local/bin/env   # 仅当 ~/.local/bin 不在 PATH 时
```

验证：

```bash
uv --version
```

### 1. 进入项目目录

```bash
cd <path-to-repo>            # 项目根目录（git clone / 解压后的位置）
```

### 2. 建虚拟环境 + 装依赖

```bash
# uv 会读 .python-version（3.11）、pyproject.toml 与 uv.lock
# 自动创建 .venv 并装齐所有依赖
uv sync
```

> 第一次 `uv sync` 会下载 PyTorch（约 1–2 GB）与 Gemma 相关依赖，**耐心等待**，建议挂代理/走镜像。
> 如需开发依赖（测试、lint）一并装：`uv sync --all-extras` 或 `uv sync --dev`。

### 3. 激活环境

```bash
source .venv/bin/activate
```

> 用 uv 时其实**不必手动激活**，可直接 `uv run python ...`。激活只是为了习惯上能用裸 `python`。

### 4. 冒烟测试（确认环境 OK）

```bash
python -c "import torch, transformer_lens, sae_lens; print('torch', torch.__version__); print('cuda/mps', torch.cuda.is_available(), torch.backends.mps.is_available())"
```

- Apple Silicon：应看到 `mps True`。
- Linux GPU：应看到 `cuda True`。

### 5. 日常加依赖

```bash
uv add numpy pandas scipy       # 自动改 pyproject.toml + 锁文件
uv remove <pkg>                 # 移除
uv lock                         # 重新生成锁文件
```

### 6. 换机器复现环境

```bash
git clone <repo>
cd <repo>
uv sync            # 锁文件保证装出一模一样的环境
```

---

## 依赖清单

运行时核心依赖（会自动写进 `pyproject.toml`）：

| 包 | 用途 | 备注 |
|---|---|---|
| `torch` | 张量/自动微分 | 本机走 MPS，Linux 走 CUDA |
| `transformers` | 加载 Gemma 2 2B | HuggingFace |
| `transformer_lens` | 方法二（hook / patch / ablate） | Neel Nanda 出品 |
| `sae_lens` | 加载 GemmaScope transcoder 字典 | 方法一的地基 |
| `circuit-tracer` | 方法一（归因图） | 需 git 安装，见下 |
| `nnsight` | circuit-tracer 的执行后端 | 注意本地 vs NDIF 模式 |
| `einops` | 张量重排 | 几乎所有库的硬依赖 |
| `numpy` / `pandas` | 数值与表格 | |
| `scipy` | Spearman / Kendall 秩相关 | 评估指标 |
| `matplotlib` / `seaborn` | 一致性矩阵、干预曲线、回路图 | |
| `datasets` | 加载 IOI 数据 | |
| `typer`（或 `click`）+ `pyyaml` | CLI + 配置 | |
| `hydra-core`（可选） | 配置管理 | 二选一 |

**`circuit-tracer` 的特殊安装**（git 依赖，通常不发布到 PyPI）：

```bash
uv add "circuit-tracer @ git+https://github.com/Caerii/circuit-tracer"
# 若还需要 Anthropic 官方 attribution-graphs 仓库，按其 README 另行安装
```

> ⚠️ `circuit-tracer` / `nnsight` 有**本地后端**与 **NDIF（远程）**两种运行模式。本地模式无需联网、无需 API key，但需要装好 transcoder 权重；NDIF 模式需要账号。**第一周务必先把本地模式跑通一个最小 demo**，否则方法一会被卡住。

---

## 快速上手：跑通一条 pipeline

```bash
# 跑全部三方法 + 评估（读 configs/ioi_gemma2b.yaml）
uv run python scripts/run_all.py --config configs/ioi_gemma2b.yaml

# 分步执行（推荐：先缓存打分结果，再反复调评估）
uv run python scripts/run_discovery.py --config configs/ioi_gemma2b.yaml   # 产出 ComponentScores 缓存
uv run python scripts/run_eval.py --config configs/ioi_gemma2b.yaml       # 读缓存，算 Jaccard/Spearman/消融
```

典型输出（`results/` 下）：

- `overlap_matrix.json` —— 三方法两两 Jaccard 矩阵
- `ranking_correlation.json` —— Spearman / Kendall 秩相关
- `intervention_curves.png` —— 三方法 top-k 回路消融后的 accuracy drop 曲线
- `circuit_diagrams.png` —— 三方法各自的回路图
- `report.md` —— RQ1–RQ3 结论 + identifiability 回应

---

## 节点粒度对齐（统一单位）

三种方法天然在不同粒度上说话，**必须先对齐再比较**。本项目的统一单位定为：

> **`(MLP 层, token 位置)`**

对齐规则（`alignment/granularity.py`）：

| 方法 | 原始粒度 | 映射到统一单位 |
|---|---|---|
| 归因图 | CLT **feature** | feature → 它「写入」的那一层 MLP 的 token 位置 |
| 激活修补 | `(layer, mlp_out)` | 直接就是 |
| EAP-IG | node 级（MLP 输出） | 直接就是 |

> 同时记录 **replacement model error**（替换模型与原始模型的输出差异），它衡量归因图近似的可信度，是 RQ2 分歧来源分析的关键变量。
>
> **建议做两层比较**：① 粗粒度（MLP 层 × token 位置）保证三者可比；② 归因图专属的 feature 粒度，展示其额外可解释能力（可选）。

---

## 数据与模型下载

- **Gemma 2 2B**：HuggingFace `google/gemma-2-2b`，需登录 HF 并同意许可（gated model）。
  ```bash
  huggingface-cli login
  # 首次加载会自动下载
  ```
- **GemmaScope transcoder**：经 `sae_lens` 从 `google/gemma-scope-2b-pt-res` 加载。
- **IOI 数据**：由 `src/identifiability/data/ioi.py` 按标准 IOI 格式（名字 × 模板 × 地点/物品）**确定性生成** clean/corrupted prompt 对，或经 `load_full_ioi()` 读入官方数据集 JSON。fact recall 补充任务不做。

---

## 团队分工 → 代码模块映射

| 成员 | 职责 | 对应模块 |
|---|---|---|
| A | 运行归因图 | `scripts/run_full.py` + `scripts/graph_io.py`（`methods/attribution_graph.py` 目前仍是接口占位） |
| B | 实现激活修补 | `methods/activation_patching.py` |
| C | 实现内部 IG | `methods/integrated_gradients.py` |
| D | 构建 evaluator | `alignment/` + `eval/` + `pipeline.py` |

> A–C 只需保证各自 `CircuitMethod.score()` 返回统一的 `ComponentScores`；D 的对齐 + 评估层因此能完全解耦地开发。A–C 需配合 D 做干预验证（differing-circuit on/off 实验）。

---

## 可交付物

1. 一致性对比表：三方法两两 Jaccard + Spearman/Kendall 秩相关。
2. 因果有效性对比图：三方法 top-k 回路消融后的 accuracy drop。
3. （可选）黄金回路召回报告：precision / recall。
4. 一份分析报告：回答 RQ1–RQ3，回应 identifiability 问题，并给出「该信哪个方法」的实践建议。

---

## YAML 驱动的一致性评估

每种方法的分数文件单独配置在 `configs/methods/`，总配置 `configs/compare_discovery.yaml` 选择 task、top-k 和输出目录。路径均相对于仓库根目录。

```bash
uv run identifiability evaluate --config configs/compare_discovery.yaml
```

此命令消费已经生成的 `scores.json`，不会重新运行需要模型权重或 GPU 的方法。输出包括每个 k 的 Jaccard 矩阵、Spearman/Kendall 矩阵、pairwise disagreement、top-k consensus、边界并列摘要和 `run_manifest.json`。当前 discovery 配置引用本机 `results/consistency_ioi_discovery/` 中的归档输入；该目录被 Git 忽略。

单独运行一种方法使用 `configs/runs/` 下的配置，例如：

```bash
uv run identifiability run-method --config configs/runs/integrated_gradients_discovery.yaml
```

单方法 runner 当前支持激活修补和 IG。每次运行会在 `results/method_runs/` 下创建独立目录，目录名与分数文件名包含方法、run name 和 UTC 分钟时间戳；同一分钟重复运行时会追加序号，不覆盖已有结果。归因图的单方法 runner 暂未接入。

---

## 已知风险与坑

| 风险 | 对策 |
|---|---|
| 三方法节点定义不对齐 | 统一到 `(MLP 层, token 位置)`，映射规则写进论文 |
| `circuit-tracer` 安装/NDIF 依赖复杂 | 第一周先跑通**本地模式**最小 demo |
| Gemma 2B 内存不足（<16GB RAM 机器） | 降为 GPT-2-small，或减少批大小 / 用 bf16 |
| 梯度归因阈值难定 | 统一用 top-k 而非绝对阈值，比较同规模回路 |
| 消融低估（Hydra / self-repair 效应） | 用 attribution patching 先粗筛，再对 top-k 精 patch |
| replacement model 近似不准 | 记录其 error，与金标准（激活修补）对照 |

---

*本 README 由 `1903_Proposal_回路一致性.md` 与 `AIE1903_Proposal .docx` 综合而成，代码框架按 `.docx` 定稿版的「Gemma 2 2B + IOI + 统一 MLP 层×token 位置」设计。*


---
## 小组协作规范（跨语言扩展前必读）

本节约定后续跨语言实验的任务、文件交接与审查方式。现有英文 IOI 基线的本地副本归档在 `results/consistency_ioi_discovery/`（该目录由 `.gitignore` 忽略，不随仓库提交）；跨语言实验作为独立批次，不覆盖这些本地输入与分析结果。字段定义以 [CONTRACT.md](CONTRACT.md) 和 `src/identifiability/contract.py` 为准；本节只规定如何使用这些字段。

### 1. 任务边界与共同基线

- 主问题：在同一个 `google/gemma-2-2b` 模型上，中英文**语义配对的 IOI** 是否依赖相同的 MLP 层与语义位置。fact recall 是另一任务；若开展，单独建立任务文件、结果与报告，不与 IOI 分数混算。
- 当前 Method B 基线使用 [answer-aligned 复现说明](docs/activation_patching.md)及本地归档中的 `02_ready/scores_activation_patching_aligned.json`。旧的绝对位置结果只保留在归档中，不进入最终比较。
- 固定模型权重、tokenizer、hook (`blocks.{layer}.hook_mlp_out`)、dtype、评分目标和随机种子；任何一项改变都标为新实验，不沿用旧结果名称。
- 先冻结中英文提示与 discovery / held-out 划分，再看回路分数。调试样本与最终报告样本的 ID 必须分开；不得根据最终一致性结果挑选提示或 top-k。

### 2. 数据与位置对齐

D 维护两份语言专用的 `TaskSpec` JSON；两份都使用 `task: "ioi"`、相同模型和组件范围。A/B/C 读取同一版本的任务文件，不各自生成或修改提示。每个语义配对样本在中英文文件中使用相同 `PromptPair.id`，clean/corrupted 的人物角色、事件、正确答案与干扰答案一一对应；翻译不得改变 IOI 关系。答案候选须符合当前 Method B 的单 token 约束，且每个语言内部的 clean/corrupted 编码长度相同。

| 字段/记录 | 统一约定 |
|---|---|
| `id` | 同一语义实例的中英文 ID 相同；实验划分和模板版本另记元数据。 |
| `answer_token` / `incorrect_answer_token` | 两语言使用相同的答案候选及正误方向；保存实际 token ID 供核验。 |
| `answer_position` | 记录实际读取 logits 的位置；如现有 answer-relative 实现使用逻辑位置，须先统一 `TaskSpec`、实现和验证器的语义，再发布任务文件。 |
| `token_positions` | 不把中英文相同的原始 token 下标视为同一语义位置。第一阶段仅比较答案预测前的最后一个提示位置；扩展位置需附语义片段到 token span 的映射表。 |

任务文件发布前，D 与至少一位方法负责人共同审阅样本表，检查翻译、BOS/空格、分词、答案位置、padding 和 clean/corrupted 长度。另报告中英文各自及共同满足行为条件的样本数；共同子集只用于机制比较，原始全集的行为结果也须保留。

### 3. 结果文件与评分口径

- A/B/C 对**每种语言、每个划分**分别提交一份符合 `ComponentScores` 的非负汇总分数；文件名建议为 `scores_<method>_<language>_<split>.json`，例如 `scores_activation_patching_zh_discovery.json`。每份结果只对应一个任务文件，不把两种语言合成一个 `scores.json`。
- `method_params` 至少记录任务文件路径、语言、划分、split seed、prompt 数量及有序 ID 的 SHA-256、模型标识与权重版本、dtype、hook、位置对齐方式、patch 方向、聚合公式和代码 commit SHA。方法 A 另记录 replacement-model error。
- 当前 Method B 的正式分数是“clean 输入中换入 corrupted MLP 输出后，clean logit difference 变化的绝对值，再跨提示取均值”。跨语言分析需要的逐样本、**带符号** clean/corrupted/patched logit difference 另存明细文件；不得塞进只允许非负分数的 `ComponentScores`，也不得静默改变旧分数定义。
- D 只比较相同模型、任务、样本 ID、划分、评分目标与对齐语义的结果。先报告最终提示位置的 26 层比较，再扩展到已审核的语义位置；报告 Top-k Jaccard、排名相关和语言内分半稳定性，并注明共同子集大小。因果干预使用留出样本及随机位置对照。
- 每张图表保留生成脚本、输入文件清单、指标定义和样本数。报告中的“共享”默认指共享**MLP 层/语义位置**，不直接推断细粒度电路相同。

### 4. 负责人、交接与审查

| 角色 | 交付与交接 |
|---|---|
| D（数据与评估） | 冻结中英文配对数据、划分和语义位置表；发布任务文件与校验记录；消费 A/B/C 结果并完成一致性、分半稳定性和干预汇总。 |
| A（归因图） | 在冻结任务上输出语言专用分数和替换模型误差；说明 feature 到统一 MLP 单位的映射。 |
| B（激活修补） | 复用 answer-aligned 基线，输出语言专用正式分数和逐样本带符号明细；核验最终提示位置的语义。 |
| C（内部 IG） | 使用与 A/B 相同的任务文件、目标 logit difference 和统一单位；说明 baseline、积分步数和聚合规则。 |

每次交接附一份简短运行记录：输入文件与 hash、配置/命令、代码 commit、模型版本、通过的校验、输出路径、样本数和已知失败样本。共享契约、任务数据、位置映射或评分公式的修改先由受影响的负责人审阅，再更新对应文档与验证代码；不能只改 README 或只改 JSON。

代码与结果在各自分支提交，分支名使用 `data/`、`method-a/`、`method-b/`、`method-c/`、`eval/` 前缀。合并请求写明研究问题、输入/输出、与基线的差异、复现命令和验证结果，并由至少一名非作者组员审阅后合并。不要提交模型权重、访问令牌、个人缓存或无法复现的临时结果。

### 5. 交付前检查

1. `TaskSpec` 校验通过，配对 ID、候选答案、划分和模型一致；中英翻译及语义 span 经过人工抽查。
2. 每份正式分数运行 `uv run python scripts/validate_scores.py <scores.json> <task.json>`；338 个位置仅属于原英文 IOI 基线，新任务以其实际组件范围为准。
3. 汇总分数、逐样本明细、图表及文字报告使用同一批输入，并记录缺失或被排除样本的原因。
4. 复现命令与运行环境写入对应分析目录的 `RUN.md`；另一位组员按记录能够重跑至少一个小样本检查。
