# 多语言方法一致性评估方案

## 当前执行版本：直接评估现有结果（2026-11-30）

按最新决定，本次接受三种方法的数据不同，直接运行现有结果的描述性评估。下文关于冻结数据、重跑 B/C 的内容保留为后续统一数据时的方案，不是本次执行的前置条件。

统一入口配置：[workspace.yaml](../configs/workspace.yaml)。从项目根目录运行：

```bash
uv run --no-sync identifiability workspace
```

`mode: evaluate_existing` 只读取 JSON 分数和角色映射，使用 numpy/scipy/PyYAML，不加载模型。配置可设置输入目录、A/B/C 方法选择与顺序、条件、输出目录名；输出采用 UTC 分钟时间戳，同一分钟重复执行增加序号。`mode: run_methods` 则顺序调用所选方法的现有实现，需要先准备模型及依赖。

本次实际执行范围：

- 固定条件：在 EN、ZH、ZH-EN-name 内分别计算 A/C 的 MLP 层×位置排名、Top-k overlap、独有组件和排名分歧。样本不同的影响和方法差异无法从这些指标中分离，报告按描述性结果解释。
- A/B、B/C：当前 B 是 attention head，A/C 是 MLP 层×位置；报告列为 `incompatible_component_units`，不把不同组件类型做交集，也不把缺失比较当成零重叠。
- 固定方法：A/C 的分数投影到六个语义角色，输出跨条件角色分布、总变差距离及 layer×role 排名比较。投影前检查全部 prompt 的角色位置一致；不一致时要求逐样本分数，不使用第一条角色位置代替全部样本。
- B：输出各条件 Top-10 头在 `io/s1/s2/end` 上的绝对 recovery 分布，同时保存带符号均值。各条件选择的头不同，这只是已选择头的分布；`place/object` 未测量，标为缺失。同时计算全部 208 个头的跨条件排名与重叠。
- B 的 26 层 MLP end 分数按 `pilot`、`followup`、`heldout` 三批分别在 EN、ZH 比较 A/B/C。新取得的 ZH-EN-name MLP 结果另作 79 对样本、23–25 层的定向修补分析；它的指标口径不同，不混入 26 层 Top-k 矩阵。end-only 数据不能生成 B 的六角色分布。
- 所有结果保留输入路径、SHA-256、配置和脚本哈希，不计算配对显著性检验。

统一结果：[abc_multilingual_20261201T0249Z](../results/multilingual_workspace/abc_multilingual_20261201T0249Z/README.md)，分别在 `fixed_language/` 和 `fixed_method/` 下保存逐 layer×token 分数、排序、重叠、分歧与角色分布。原详细报告仍可查看：[三语言主评估](../results/crosslingual_evaluation/20261201T0111Z/report.md)、[B MLP 补充评估](../results/crosslingual_evaluation/20261201T0225Z/report.md)。结果目录沿用仓库 `results/` 的忽略规则。

### 已补齐的现有结果评估与结论

新增 runner：[evaluate_method_b_mlp_end.py](../scripts/evaluate_method_b_mlp_end.py)，配置：[evaluate_method_b_mlp_end.yaml](../configs/evaluate_method_b_mlp_end.yaml)。它读取 A/C 的现有全位置结果，按各任务的答案位置提取 `end`，并把 B 的单个 answer-relative 位置作为 `end`，在 26 个 `(layer, end)` 组件上计算 Top-k Jaccard、共同层数、Spearman、Kendall tau-b 和逐层排名分歧。pilot/followup/heldout 单独计算。B 的 EN/ZH 输入与 A/C 不同，所有方法间结果都是描述性排序比较。补充评估使用 Top-5/10/20；全位置评估继续使用 Top-10/20/50。

| 条件 | B 批次 | A/B Spearman | A/B Top-10 Jaccard（共同层） | B/C Spearman | B/C Top-10 Jaccard（共同层） |
|---|---|---:|---:|---:|---:|
| EN | pilot | 0.7968 | 0.8182（9） | 0.8085 | 0.6667（8） |
| EN | followup | 0.8317 | 0.6667（8） | 0.8135 | 0.8182（9） |
| EN | heldout | 0.8301 | 0.8182（9） | 0.9098 | 1.0000（10） |
| ZH | pilot | 0.5267 | 0.4286（6） | 0.7170 | 0.5385（7） |
| ZH | followup | 0.6034 | 0.4286（6） | 0.7237 | 0.6667（8） |
| ZH | heldout | 0.6112 | 0.6667（8） | 0.8196 | 0.8182（9） |

A/C end-only 排名比较为 EN Spearman 0.7409、Top-10 Jaccard 0.8182（9 层）；ZH 为 0.5904、0.5385（7 层）。与完整 layer×position 的 A/C 结果不同，这是因为此处只比较答案前的 end 位置。B 自身 EN/ZH end 排名在 pilot 的 Spearman/Jaccard@10 为 0.6943/0.4286，followup 为 0.7927/0.5385，heldout 为 0.9332/0.6667。三批分别计算，不能混为一组。

现有 EN 数据的 26 层 end 排序相对接近；ZH 对 A 的 Top-10 overlap 在 pilot/followup 较低，heldout 提高。上述结果不能判断方法优劣或把差异归因于语言本身。B 的 ZH-EN-name 补实验在 79 对配对样本上，`corrupted_on_clean` 的 MLP 23–25 层均由 ZH 的正向效应转为混合姓名条件的负向效应；混合条件减 ZH 的均值依次为 −0.240、−0.328、−0.619，配对 95% 区间均不跨 0。固定 20 对生成检查没有指定答案翻转。该实验测的是带符号干预效果，不能充当 26 层的重要性排序。固定方法的三条件角色分布仍由前一份完整报告给出：A/C 六角色分布，B-head 仅四个已测角色；B-MLP 只测 end。

B 的 EN/ZH 26 层结果来源于 `31244f2`，含 pilot/followup/heldout（每语言 8/16/40 个样本）；heldout 已从清理前备份恢复。刷新远端分支后，取得 `c056e9e` 的 ZH-EN-name 执行脚本和 `bad5bd7` 的统计，归档见 [method_b 说明](../artifacts/crosslingual/method_b/README.md)。统计 JSON 只含聚合值与已计算的区间，没有原始逐对结果，评估 YAML 可重现表格与指标读取，但不能从该 JSON 重新执行原来的配对 bootstrap。

## 1. 目标与结论范围

在统一输入数据上比较三种 circuit discovery 方法：

- **A：Attribution Graph（归因图）**
- **B：Activation Patching（激活修补）**
- **C：Integrated Gradients（内部积分梯度）**

比较三个输入条件：

- `en`：英文句子框架 + 英文姓名
- `zh`：中文句子框架 + 中文姓名
- `zh_enname`：中文句子框架 + 英文姓名

评估分成两部分：

1. 固定一个语言条件，比较 A/B/C 的组件排序和重叠。
2. 固定一个方法，比较 EN、ZH、ZH-EN-name 三个条件的语义角色分数分布。

现有 A 结果保留，不要求重跑 A。为了让 A/B/C 的方法比较成立，B、C 必须在 A 实际使用的同一份任务数据上重跑。

## 2. 已知输入数据对齐情况

当前 A、B 都有 EN、ZH、ZH-EN-name 结果，但条件之间和方法之间的数据对齐程度不同：

| 条件 | 当前 A/B 数据关系 | 对评估的影响 |
|---|---|---|
| EN | A 的逐条图输入与 B 的 EN 生成器结果逐条吻合 | 可保留 A；B/C 使用 A 的 EN 任务重跑 |
| ZH | A 的逐条图输入与 B 的 ZH 生成器结果逐条吻合 | 可保留 A；B/C 使用 A 的 ZH 任务重跑 |
| ZH-EN-name | A 独立生成；B 从 EN 记录转换而来 | 现有 A/B 输入不同；B 必须使用 A 的 ZH-EN-name 任务重跑 |

EN 与 ZH 不是逐条配对的数据。相同数字后缀不代表同一组人物和替换关系。A 的 EN、ZH、ZH-EN-name 现有结果因此适用于条件内的总体比较；不能把它们当成逐样本配对实验来做配对显著性检验。

已有 `artifacts/crosslingual/method_c/tasks/` 是另一套显式配对数据，内容固定为 park/book。它与现有 A 的数据集不同。本方案保留 A 时，不把该套 C 结果混入 A/B 的共同比较；C 应改用 A 的任务重跑。

### 三个条件的实际输入示例

下面每个条件列出第 0、1 条样本。A、C 的内容直接读取现有 TaskSpec；B 的内容按当前 `11a_head_patch.py` 的 `get_recs()` 和 `common.py` 的文本生成函数还原（`n=100, seed=0`），没有运行模型。这里的 B 特指当前跨语言 **head patching 脚本的输入**，不能据此推断其他 B 脚本或历史运行使用了完全相同的数据。

原文件位置如下，链接相对于本方案文档：

| 条件 | A：现有任务文件 | C：现有任务文件 |
|---|---|---|
| EN | [task_en_single.json](../results/legacy_experiments/pre_yaml_cleanup/artifacts/crosslingual/task_en_single.json) | [task_en_paired.json](../artifacts/crosslingual/method_c/tasks/task_en_paired.json) |
| ZH | [task_zh_single.json](../results/legacy_experiments/pre_yaml_cleanup/artifacts/crosslingual/task_zh_single.json) | [task_zh_paired.json](../artifacts/crosslingual/method_c/tasks/task_zh_paired.json) |
| ZH-EN-name | [task_zh_enname_single.json](../artifacts/crosslingual/task_zh_enname_single.json) | [task_zh_enname_paired.json](../artifacts/crosslingual/method_c/tasks/task_zh_enname_paired.json) |

B 的生成入口：[11a_head_patch.py](../scripts/zh/11a_head_patch.py)；模板、词表和生成函数：[common.py](../scripts/zh/common.py)。A 的 EN/ZH 原始任务已经在历史归档中找到，且两个条件各 100 条 clean prompt 均与 A3 图中保存的输入吻合，不必从零重建这两份任务。

表中的答案用 JSON 字符串表示：`" Kate"` 开头的空格是原始答案 token 文本的一部分。正确/错误答案均对应 clean 输入的 IO/S，corrupted 文本提供替换后的输入，并不改变这里记录的目标答案。

**EN：英文框架＋英文姓名**

样本 `en_0000`：人物相同，但地点和物品不同。

| 方法 | clean | corrupted | 正确答案 | 错误答案 |
|---|---|---|---|---|
| A | When Kate and Paul went to the museum, Paul gave a note to | When John and Emma went to the museum, Emma gave a note to | `" Kate"` | `" Paul"` |
| B | When Kate and Paul went to the museum, Paul gave a note to | When John and Emma went to the museum, Emma gave a note to | `" Kate"` | `" Paul"` |
| C | When Kate and Paul went to the park, Paul gave a book to | When John and Emma went to the park, Emma gave a book to | `" Kate"` | `" Paul"` |

样本 `en_0001`：人物、地点、corrupted 替换关系和答案也出现差异。

| 方法 | clean | corrupted | 正确答案 | 错误答案 |
|---|---|---|---|---|
| A | When Kate and Jack went to the cafe, Jack gave a book to | When Ben and Paul went to the cafe, Paul gave a book to | `" Kate"` | `" Jack"` |
| B | When Kate and Jack went to the cafe, Jack gave a book to | When Ben and Paul went to the cafe, Paul gave a book to | `" Kate"` | `" Jack"` |
| C | When Lily and Mike went to the park, Mike gave a book to | When Kate and Jack went to the park, Jack gave a book to | `" Lily"` | `" Mike"` |

这两个例子中 A/B 相同，C 不同。输入 ID 相同不能代替文本核验。

**ZH：中文框架＋中文姓名**

样本 `zh_0000`：三者完全相同，仅查看第一条容易误判整份数据相同。

| 方法 | clean | corrupted | 正确答案 | 错误答案 |
|---|---|---|---|---|
| A | 当明和丽去了公园，丽把一本书给了 | 当芳和勇去了公园，勇把一本书给了 | `"明"` | `"丽"` |
| B | 当明和丽去了公园，丽把一本书给了 | 当芳和勇去了公园，勇把一本书给了 | `"明"` | `"丽"` |
| C | 当明和丽去了公园，丽把一本书给了 | 当芳和勇去了公园，勇把一本书给了 | `"明"` | `"丽"` |

样本 `zh_0001`：地点和物品仍相同，但人物、替换关系和正确答案不同。

| 方法 | clean | corrupted | 正确答案 | 错误答案 |
|---|---|---|---|---|
| A | 当艳和雪去了公园，雪把一本书给了 | 当明和磊去了公园，磊把一本书给了 | `"艳"` | `"雪"` |
| B | 当艳和雪去了公园，雪把一本书给了 | 当明和磊去了公园，磊把一本书给了 | `"艳"` | `"雪"` |
| C | 当峰和雪去了公园，雪把一本书给了 | 当明和艳去了公园，艳把一本书给了 | `"峰"` | `"雪"` |

**ZH-EN-name：中文框架＋英文姓名**

样本 `zh_enname_0000`：三者也完全相同。

| 方法 | clean | corrupted | 正确答案 | 错误答案 |
|---|---|---|---|---|
| A | 当Kate和Paul去了公园，Paul把一本书给了 | 当John和Emma去了公园，Emma把一本书给了 | `" Kate"` | `" Paul"` |
| B | 当Kate和Paul去了公园，Paul把一本书给了 | 当John和Emma去了公园，Emma把一本书给了 | `" Kate"` | `" Paul"` |
| C | 当Kate和Paul去了公园，Paul把一本书给了 | 当John和Emma去了公园，Emma把一本书给了 | `" Kate"` | `" Paul"` |

样本 `zh_enname_0001`：三者的人物组合和替换关系均不同。

| 方法 | clean | corrupted | 正确答案 | 错误答案 |
|---|---|---|---|---|
| A | 当Jack和Mike去了公园，Mike把一本书给了 | 当Kate和Anna去了公园，Anna把一本书给了 | `" Jack"` | `" Mike"` |
| B | 当Kate和Jack去了公园，Jack把一本书给了 | 当Ben和Paul去了公园，Paul把一本书给了 | `" Kate"` | `" Jack"` |
| C | 当Lily和Mike去了公园，Mike把一本书给了 | 当Kate和Jack去了公园，Jack把一本书给了 | `" Lily"` | `" Mike"` |

将这一条与 `en_0001` 对照：B 保留英文记录中的 Kate/Jack 和 Ben/Paul，但地点从 cafe 改成公园；C 保留自己的 Lily/Mike 和 Kate/Jack，同时使用 park/公园、book/书。A 的 ZH-EN-name 记录则独立抽样，人物组合与 A 的 `en_0001` 不同。这说明“都包含 ZH-EN-name 条件”不等于“使用相同输入”，也不等于“与 EN 严格语义配对”。

这些是用于展示差异的实际样本，不是完整数据集的一致性统计。正式评估仍需核对全部输入，而不能只比较前两条或 prompt ID。

### 数据冻结要求

为每个条件冻结 A 实际使用的任务文件，至少包含：

- 有序 `prompt_id`、clean prompt、corrupted prompt、正确与错误答案 token；
- 模型、任务指标、层和 token-position 范围；
- tokenizer 生成的角色位置映射；
- 文件 SHA-256、prompt ID SHA-256、数据来源和生成参数。

EN/ZH 的原始 TaskSpec 已在上述历史归档目录中找到，优先直接使用，并保留与 A3 attribution graph 输入文本的核验记录。ZH-EN-name 优先使用 A 对应的任务文件，并核验其 prompt ID 与 A 的结果行一致。冻结之后，B、C 不得自行抽样或重新生成数据。

建议将任务与角色映射集中放在一个目录，例如：

```text
src/identifiability/data/crosslingual/ab_v1/
├── task_en.json
├── task_zh.json
├── task_zh_enname.json
├── roles_en.json
├── roles_zh.json
├── roles_zh_enname.json
└── manifest.json
```

这是一个版本化数据集的三个语言条件，不是三份互不相关的数据集。`manifest.json` 记录各条件文件哈希和样本数量。旧版 method C 配对数据仍作为独立历史实验保留，不复制到这套数据集中。

## 3. ZH-EN-name 对照的解释

ZH-EN-name 是控制条件：保留中文句子框架，将姓名换成英文姓名。每个 ZH-EN-name prompt 应与对应 EN/ZH 样本共享同一 `pair_id`、IO/S 角色分配和 clean/corrupted 替换关系；地点与物品应固定为同一语义内容的翻译，例如 park/book 与 公园/书。

按方法分别比较：

- **EN vs ZH**：英文条件与中文条件的总体差异。
- **EN vs ZH-EN-name**：英文姓名保持一致时，英文框架换成中文框架后的差异。
- **ZH vs ZH-EN-name**：中文框架保持一致时，姓名形式改变后的差异。

当前冻结的 A 数据不保证三个条件共用同一 `pair_id`。因此，按现有 A 结果执行时，ZH-EN-name 分析只能解释为条件级的描述性对照；不能声称它是严格的逐样本因果分解。要获得严格的配对结论，需要将三种条件重建为共享 pair ID 的数据，并在该数据上重跑 A。

此外，现有英文姓名和中文姓名列表不是逐字翻译的一组姓名。因此 ZH 与 ZH-EN-name 的差异代表姓名语言形式、词汇身份及其 token 化的综合影响，不能单独解释为纯粹的文字系统影响。

## 4. 单位对齐与分数口径

### 条件内方法比较

三种主方法统一比较到 `(MLP layer, token_position)`：

- A 的 attribution graph 结果已映射到该粒度。
- B 使用主 Activation Patching 的 MLP 层×token 位置 `ComponentScores`。
- C 使用 Internal IG 的 MLP 层×token 位置 `ComponentScores`。

同一条件内的三个方法必须使用同一个 TaskSpec、模型、metric、组件范围和位置对齐策略。对缺失组件按零分处理，并使用同一个组件集合计算排名指标。

注意：`artifacts/crosslingual/head_scores_*.json` 是 `(layer, attention head)` 粒度的探索性结果，不是主流程的 `(MLP layer, token_position)` 激活修补分数。它们不能直接进入 A/B/C 主 overlap 表；如需保留，可另做 head-level 附录分析。

### 跨条件语义角色比较

EN、ZH 与 ZH-EN-name 的 token 数和 tokenization 不同，不能直接把相同绝对 `token_position` 当成相同语义位置。跨条件比较先用角色映射将位置归到：

`io`, `s1`, `s2`, `place`, `object`, `end`

再按 `(layer, role)` 汇总。建议预先固定为角色内 token-position 分数的均值，并同时保留各角色包含的位置数量，避免长词或多 token 角色仅因 token 数较多而得到更大总分。

## 5. 指标与结果解释

### 方法一致性

在每个条件中分别比较 A/B、A/C、B/C：

- **Top-k Jaccard**：`|TopK(A) ∩ TopK(B)| / |TopK(A) ∪ TopK(B)|`，报告 `k = 10, 20, 50`。
- **Spearman**：全组件共同排名的秩相关，衡量整体排序是否相似。
- **Kendall tau-b**：衡量成对排序一致性，并处理排名 ties。
- **共同组件数**：Top-k 的交集大小，用来补充 Jaccard 的比例值。
- **分歧清单**：列出各方法独有的 Top-k 组件及其排名差。

报告每个条件的完整方法间矩阵，并分别给出三种指标。不要把不同方法的原始分数大小直接横向比较：A、B、C 的分数定义不同，主要解释重叠与排序。

### 跨条件差异

对每种方法分别生成 EN–ZH、EN–ZH-EN-name、ZH–ZH-EN-name 的 `(layer, role)` 排名相关和角色分布图表。使用当前 A 数据时，这些属于条件级描述性结果；不做依赖共同 `pair_id` 的配对 bootstrap 或置换检验。

若以后采用共享 `pair_id` 的正式配对数据，并保存逐 prompt 的组件分数，再按 pair ID 做配对 bootstrap，报告 95% 区间。仅有聚合后的 `scores.json` 时，不计算配对不确定性区间。

## 6. 最终执行流程

### 第一步：冻结 A 输入

1. 找齐 EN、ZH、ZH-EN-name 的 A 输入任务和角色位置映射。
2. EN、ZH 若需重建，逐条核对 A3 图输入，确保样本、顺序和 prompt ID 一致。
3. 写入数据目录和 manifest，计算任务文件及 prompt ID 的 SHA-256。
4. 将 A 已有 `scores_attribution_graph.json` 路径和该任务的 hash 记入 manifest。

### 第二步：为 B、C 准备 YAML

为 B、C 的三个条件分别准备运行配置，共六次方法运行。当前单方法 runner 接受 `task_file`，因此每个配置直接指向上一步冻结的对应 TaskSpec；运行器未来支持多语言数据入口后，再改为 YAML 中选择 `multilingual`、数据路径和 condition。

示意配置：

```yaml
run_name: ioi_crosslingual_en
method: activation_patching
task_file: src/identifiability/data/crosslingual/ab_v1/task_en.json
output_root: results/method_runs

params:
  model_path: models/gemma-2-2b
  dtype: bfloat16
  position_alignment: absolute
```

IG 配置使用同一个 `task_file`，设置对应的 IG 参数。每次运行生成独立、有时间戳的输出目录，保留配置副本、分数文件和运行 manifest。

运行命令形式：

```bash
uv run identifiability run-method --config configs/runs/<method>_<condition>.yaml
```

对三个条件分别运行 B、C。A 不运行。

### 第三步：校验方法输出

每份 B/C 分数都用同一个条件的 TaskSpec 校验。确认：

- `method`、模型名和 metric 正确；
- task hash 与 manifest 中的冻结输入 hash 一致；
- prompt ID hash、样本数量和顺序一致；
- `(layer, token_position)` 范围、position alignment 和缺失值处理一致；
- 分数有效且非负，B/C 每个条件的输出均能通过 contract 校验。

任一项不一致，先修正或重跑该方法，不进入比较。

### 第四步：按条件运行方法一致性评估

为 `en`、`zh`、`zh_enname` 各准备一份评估 YAML：该 YAML 指向该条件的 TaskSpec，以及 A、B、C 三个分数文件。启用严格 prompt hash 检查，配置 Top-k 和缺失分数处理。

当前评估命令形式：

```bash
uv run identifiability evaluate --config configs/compare_<condition>.yaml
```

最终每个条件输出：Top-k Jaccard 矩阵、共同组件数、Spearman 矩阵、Kendall 矩阵和分歧组件清单。三份结果汇总为一份跨条件报告。

### 第五步：生成跨条件角色分析

对 A、B、C 分别将分数映射至 `(layer, role)`，比较 EN、ZH、ZH-EN-name 三个条件。报告三组条件对照的角色层级分数/排名变化，并明确注明旧 A 数据的条件间样本不是配对数据。

## 7. 运行时间与资源预期

现有 C 完整运行记录中，100 个 prompt、30 个积分步约用 532 秒；三个条件粗略约 27 分钟，另加模型加载时间。机器和设备不同会改变实际耗时。

当前主 B 实现会对每个 prompt 的每个 layer-position 分别进行干预前向。若使用 26 层和 13–15 个位置，100 个 prompt 约需每个条件 3.4万–3.9万次干预前向；B 可能是主要耗时来源。正式完整运行前，应确认 YAML 的组件范围是预期范围，不要意外用全范围做试跑。

## 8. 结果目录建议

```text
results/crosslingual_evaluation/<run_timestamp>/
├── manifest.json
├── en/
│   ├── method_consistency.json
│   └── disagreement.csv
├── zh/
│   ├── method_consistency.json
│   └── disagreement.csv
├── zh_enname/
│   ├── method_consistency.json
│   └── disagreement.csv
└── cross_condition_role_analysis/
    ├── role_metrics.csv
    └── summary.md
```

最终报告要同时注明数据集版本、每个条件的 TaskSpec 哈希、方法运行 ID、模型与关键参数、指标定义，以及哪些跨条件结论属于非配对描述性比较。

## 9. 本方案的边界

本方案优先复用现有 A，因而牺牲了现有 A 条件间的逐样本配对推断。它仍能回答“同一个条件下，三种方法找到的组件是否一致”，也能描述三条件的角色层级结果差异。若研究结论必须把 EN/ZH 的差异解释为严格的语言因果效应，则需要共享配对数据，并在该数据上重跑 A、B、C 三种方法。
