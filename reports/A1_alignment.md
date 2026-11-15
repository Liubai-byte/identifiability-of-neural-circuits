# A1：transcoder 与对齐核查

- 方法：A（attribution graphs / circuit-tracer）
- 模型：`google/gemma-2-2b`（bf16）
- 生成时间：2026-10-20
- 机器可读结果：`artifacts/A1_transcoders.json`、`artifacts/A1.2_experiment.json`

## A1.1 可用的预训练 transcoder（实测枚举）

| repo_id | gated | sha（前 8 位） | model_kind | 每层 feature | d_model | 读取 hook | 写入 hook | 层覆盖 |
|---|---|---|---|---|---|---|---|---|
| `google/gemma-scope-2b-pt-transcoders` | false | `50eec2f2` | per-layer（无 config.yaml，按目录推断） | 16k | 2304 | — | — | 0..25 |
| `mntss/gemma-scope-transcoders` | false | `9250a2d4` | `transcoder_set`（per-layer） | 16k | 2304 | `ln2.hook_normalized` | `hook_mlp_out` | 0..25 |
| `mwhanna/gemma-scope-transcoders` | false | `bd577315` | `transcoder_set`（per-layer） | **16384** | **2304** | `ln2.hook_normalized` | `hook_mlp_out` | 0..25 |
| `mntss/clt-gemma-2-2b-426k` | false | `b1e9ab37` | `cross_layer_transcoder`（CLT） | **16384** | **2304** | `hook_resid_mid` | `hook_mlp_out` | 0..25 |
| `mntss/clt-gemma-2-2b-2.5M` | false | `637a2f8b` | `cross_layer_transcoder`（CLT） | 98304 | 2304 | `hook_resid_mid` | `hook_mlp_out` | 0..25 |

> 体积（实测）：CLT 426k ≈ **28.5 GB**；CLT 2.5M ≈ **170.8 GB**（本机不可用）；PLT（mwhanna）≈ **7.9 GB**。
> 每层 feature 数 = 从 `W_enc` 实测张量形状反推，非臆测。

## A1.2 判定 per-layer vs CLT（实验证明 ✅）

实验：加载单层权重，扰动「读层 L」的输入向量，观察哪些输出层变化（`scripts/a1_2_experiment.py`，L=5）。

| 类型 | W_dec 形状 | 输出层数 | 扰动后变化的输出层数 | 判定 |
|---|---|---|---|---|
| CLT 426k | `[16384, 21, 2304]` | 21（=26−5） | **21** | **跨层**（读第 5 层、写 5..25） |
| PLT（mwhanna） | `[16384, 2304]` | 1 | **1** | **单层**（读第 5 层、写第 5 层） |

## A1.3 读取层 → 写入层 表

| transcoder 类型 | 读取层集合 | 写入层 |
|---|---|---|
| per-layer（PLT） | `{L}`（pre-MLP RMSNorm 后，`ln2.hook_normalized`） | `{L}`（该层 MLP 输出） |
| cross-layer（CLT） | `{L}`（mid residual，`hook_resid_mid`） | `{L, L+1, …, 25}`（该层及全部后续层 MLP 输出） |

**CLT 的写入是一对多**：读第 L 层的 feature，其解码器 `W_dec[L]` 形状 `[d_transcoder, 26−L, d_model]`，
写入 L..25 共 26−L 层。已由 A1.2 实验证实。

## A1.4 覆盖

- 两套均覆盖 **0..25 连续 26 层**，无缺层，覆盖全部 MLP 子层。

## 关键结论 / 待人工决定

1. **CLT 是「一读多写」**：feature 读第 L 层、写 L..25 全部后续层 → 把 feature 归到「哪个 MLP 层」
   是一对多映射。这是任务书 §10 问题 2，必须由人工定（`configs/units.yaml` 的 `layer.primary: write_layer`
   在 CLT 下不是唯一值）。
2. **规模**：2.5M CLT（170GB）本机不可用；本阶段用 426k CLT（28.5GB，lazy 加载内存 ~2GB）。
3. A1 全部完成（A1.1 枚举 / A1.2 实验 / A1.3 映射表 / A1.4 覆盖）。
