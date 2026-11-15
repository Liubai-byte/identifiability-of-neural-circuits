# 协作接口契约（输入 / 输出格式）

> 本文档是**四人协作的唯一交接标准**。方法实现者（A/B/C）各自只产出一份 `scores.json`，评估者（D）只消费它；双方互不依赖对方代码、互不共享环境、互不约定「口头」格式。
>
> 代码层面的同一套定义在 `src/identifiability/contract.py`，任何一方的读写、校验都以它为准，**不要自己另写一份解析逻辑**。

---

## 1. 总览：两个文件

| 文件 | 方向 | 谁产生 | 谁消费 |
|---|---|---|---|
| `task.json` | 输入 | D | A / B / C |
| `scores.json` | 输出 | A / B / C | D |

```text
D ──(task.json，同一份)──► A ──► scores_ag.json ─┐
                          B ──► scores_ap.json ──┼──► D 校验 + 对齐 + 评估
                          C ──► scores_ig.json ─┘
```

- `task.json` 只产生一次，三人拿到**完全相同**的一份（保证「同一模型、同一任务、同一批输入」）。
- 每个人产出**一份** `scores.json`，命名建议 `scores_<方法名>.json`。

---

## 2. 统一单位（最重要的一条）

三种方法天然在不同粒度上说话，为公平比较，**统一打分单位固定为**：

> **`(MLP 层, token 位置)`**，记作 `(layer, token_position)`

- `layer`：Transformer 的层索引（Gemma 2 2B 为 `0..25`），对应**该层 MLP 的输出**。
- `token_position`：prompt 里的 token 位置（`0` 基）。

方法一（归因图）在 **CLT feature** 粒度，必须把 feature 贡献**映射回它「写入」的 MLP 层**，再按 token 位置聚合；方法二、三本来就工作在 node 级，直接对齐即可。

---

## 3. 输入：`task.json`

D 用 `src/identifiability/data/ioi.py` 生成（字段示例见下文 JSON）。

```json
{
  "schema_version": "1.0",
  "task": "ioi",
  "model_name": "google/gemma-2-2b",
  "transcoders": "google/gemma-scope-2b-pt-res",
  "metric": "logit_diff",
  "component_scope": {
    "unit": "mlp_layer_token",
    "layers": [0, 1, 2, "…", 25],
    "token_positions": [0, 1, 2, "…", 13]
  },
  "prompts": [
    {
      "id": "ioi_0001",
      "clean": "When Mary and John went to the store, John gave a drink to",
      "corrupted": "When Alice and Bob went to the store, Bob gave a drink to",
      "answer_token": " Mary",
      "incorrect_answer_token": " John",
      "answer_position": 13
    }
  ]
}
```

### 字段说明

| 字段 | 类型 | 含义 |
|---|---|---|
| `schema_version` | string | 契约版本，固定 `"1.0"` |
| `task` | string | `"ioi"` 或 `"fact_recall"` |
| `model_name` | string | HuggingFace 模型名，三人必须一致 |
| `transcoders` | string\|null | transcoder 字典名（方法一用；方法二/三可忽略） |
| `metric` | string | 目标量，固定 `"logit_diff"`（见 §6） |
| `component_scope.unit` | string | 固定 `"mlp_layer_token"` |
| `component_scope.layers` | int[] | 需要打分的**层索引**（闭区间、递增） |
| `component_scope.token_positions` | int[] | 需要打分的 token 位置 |
| `prompts[]` | array | 所有 clean↔corrupted prompt 对 |
| `prompts[].id` | string | 唯一 id |
| `prompts[].clean` | string | 干净 prompt（**原始文本**，未分词） |
| `prompts[].corrupted` | string | 污染 prompt（只改名字等，使答案翻转） |
| `prompts[].answer_token` | string | 正确下一个 token（**含前导空格**，如 `" Mary"`） |
| `prompts[].incorrect_answer_token` | string | 用于 logit_diff 的「错误答案」token |
| `prompts[].answer_position` | int | 读 logit 的 token 位置（`0` 基，通常在 `token_positions` 里） |

> **约定**：`clean` / `corrupted` 给的是**原始字符串**，token 化由每个方法内部自行完成（各自的库会用自己的 tokenizer），但 `answer_position` 必须按 D 给的 `token_positions` 来对齐。

---

## 4. 输出：`scores.json`

A / B / C 各自产出（字段示例见下文 JSON）。

```json
{
  "schema_version": "1.0",
  "method": "activation_patching",
  "task": "ioi",
  "model_name": "google/gemma-2-2b",
  "unit": "mlp_layer_token",
  "metric": "logit_diff",
  "created_at": "2026-10-19T00:00:00+00:00",
  "method_params": {
    "patching_type": "resample_ablation"
  },
  "component_scores": [
    {"layer": 1, "token_position": 13, "score": 0.83},
    {"layer": 2, "token_position": 13, "score": 0.41},
    {"layer": 0, "token_position": 12, "score": 0.05}
  ]
}
```

### 字段说明

| 字段 | 类型 | 含义 |
|---|---|---|
| `schema_version` | string | `"1.0"` |
| `method` | string | 三者之一：`attribution_graph` / `activation_patching` / `integrated_gradients` |
| `task` | string | 与 `task.json` 一致 |
| `model_name` | string | 与 `task.json` 一致 |
| `unit` | string | `"mlp_layer_token"` |
| `metric` | string | `"logit_diff"` |
| `created_at` | string | ISO8601 时间戳（可机器生成） |
| `method_params` | object | **方法专属超参**，用于复现（自由填写，如 `patching_type`、`baseline`、`replacement_model_error` 等） |
| `component_scores[]` | array | 打分列表 |
| `component_scores[].layer` | int | 见 §2 |
| `component_scores[].token_position` | int | 见 §2 |
| `component_scores[].score` | number | **重要性分数**，见 §5 |

---

## 5. `score` 的语义约定（务必遵守）

1. **`score >= 0`，越大越重要。**
   - 若你的方法天然产出**带符号**的值（如归因可为负、patch 后目标量反而上升），请上报**绝对值**（重要性）。负号信息如需保留，放进 `method_params`，但 `score` 字段本身必须是 `>= 0` 的重要性。
2. **`score` 是对整批 prompt 的聚合值**（通常取平均）。每方法交**一份** `scores.json`，不要一个 prompt 一份。
3. **缺失的 `(layer, token_position)` 视为重要性 `0`。**
   - 评估层（D）会自动把分数对齐到完整网格、缺失补 0（`alignment/granularity.py`）。所以「没写到这个组件」就等价于「认为它不重要」。
   - **建议**：尽量把 `component_scope` 范围内的每个 `(layer, token)` 都写出来（哪怕写 0），避免歧义；但不强制，漏写会被当 0 处理。
4. **数值必须有限**（非 NaN / 非 Inf），D 会校验。

---

## 6. `logit_diff` 是什么（统一的目标量）

三种方法打的都是「这个组件对 `logit_diff` 的贡献 / 影响」：

```text
logit_diff = logit(answer_token) - logit(incorrect_answer_token)   （在 answer_position 处）
```

- 方法一/三：算出该组件对 `logit_diff` 的**归因**（贡献量），取绝对值。
- 方法二：patch 该组件后 `logit_diff` 的**变化量**，取绝对值。

只要三种方法都对着同一个 `logit_diff` 打分，它们的分数就具备可比性。

---

## 7. 校验规则（D 收文件时机器自动检查）

用 `contract.py` 的 `ComponentScores.validate(task)` 或命令行：

```bash
uv run python scripts/validate_scores.py scores.json task.json
```

会检查（不满足即报错，请修好再交）：

- `method` ∈ {`attribution_graph`, `activation_patching`, `integrated_gradients`}
- `unit == "mlp_layer_token"`、`metric == "logit_diff"`
- `model_name`、`task` 与 `task.json` 一致
- 每个 `layer` 在 `component_scope.layers` 内、每个 `token_position` 在 `component_scope.token_positions` 内
- 无重复的 `(layer, token_position)`
- 每个 `score` 是有限数且 `>= 0`

> D 收到文件后，先跑一遍校验，**通过才进入评估**。请提交前自己先跑一遍。

---

## 8. 完整工作流

### D 侧（第 1 步）

```bash
uv sync                          # 安装环境（一次）
uv run identifiability make-task --out task.json
# 把 task.json 发给 A / B / C
```

### A / B / C 侧（各自环境，独立开发）

1. 拿到 `task.json`。
2. 在 `src/identifiability/methods/<自己的方法>.py` 里实现 `score()`（骨架已写好）。
3. 跑出自己的结果并落盘：

```python
from identifiability.contract import ComponentScores, TaskSpec
from identifiability.methods.activation_patching import ActivationPatching

task = TaskSpec.from_json("task.json")
result = ActivationPatching().score(task)   # 你的实现
result.ensure_valid(task)                    # 自查：不通过会抛错
result.to_json("scores_activation_patching.json")
```

### D 侧（收结果 + 评估）

```bash
uv run identifiability validate scores_activation_patching.json task.json   # 校验
uv run identifiability evaluate task.json \
    --attribution-graph scores_attribution_graph.json \
    --activation-patching scores_activation_patching.json \
    --integrated-gradients scores_integrated_gradients.json \
    --k 10
# 输出 results/jaccard_topk.json、spearman.json、kendall.json
```

---

## 9. 常见错误（FAQ）

| 问题 | 正确做法 |
|---|---|
| 我把归因图 feature 直接当 node 交了 | 先映射回 feature **写入的 MLP 层**，再聚合到 `(layer, token_position)` |
| 我的分数是带负号的 | 取绝对值上报，`score >= 0` |
| 我只交了「非零」的组件 | 可以，但缺失会被当 0；建议显式写全 `component_scope` 范围 |
| 我的 `answer_position` 和 D 对不上 | 以 `task.json` 的 `token_positions` 为准，别自己重新数 |
| `model_name` 我写成了别的别名 | 必须与 `task.json` 的 `model_name` **字符串完全一致** |

---

## 10. 版本

- `schema_version = "1.0"`，若字段有变，改 `contract.py` 里的 `SCHEMA_VERSION` 并**在群里同步**，四人一起升级。
