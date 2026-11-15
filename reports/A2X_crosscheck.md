# A2X：替换模型 logits 交叉验证

- 目的：判定 `a2_fidelity.py` 手写 hook 是否有与规模无关的 bug
- 模型：`google/gemma-2-2b` + `mntss/clt-gemma-2-2b-426k`（纯 CPU，bf16）
- 产物：`artifacts/A2X_crosscheck.json`

## 数字（3 条样本）

| example | logit_diff direct | logit_diff 手写 | max\|Δlogit\| | err_ratio |
|---|---|---|---|---|
| ioi_0000 | **+3.250** | **−1.312** | 27.44 | 0.459 |
| ioi_0001 | **+4.125** | **−9.031** | 20.13 | 0.461 |
| ioi_0002 | **+4.625** | **−3.312** | 27.25 | 0.477 |

同输入重建对比（手写稀疏逻辑 vs 官方 `compute_attribution_components`）：

| 指标 | 值 | 相对（recon 量级 78） |
|---|---|---|
| max delta | 1.99 | 2.5% |
| mean delta（非 BOS） | 0.40 | 0.5% |

## 结论（三选一之外的真相，需修正 A2X 的前提）

### 1. `direct`（ReplacementModel 普通前向）**不是**替换模型，而是**原始模型**

- `logit_diff direct = +3.25/+4.125/+4.625`，与 A2 的 `logit_diff_orig` **完全一致**，符号为正（正确指向 IO）。
- 根因：`TransformerLensReplacementModel` 前向**并不真正替换 MLP**。`_configure_skip_connection` 的
  `add_skip_connection` 钩子返回 `skip + (acts − skip).detach()`，其中 `skip_transcoder=False` → `skip=0`，
  于是前向值 = `acts.detach()` = **原始 MLP 输出**（仅切断梯度，供归因 backward 用）。
- 即：circuit-tracer 的 "replacement" 是**归因层面**的分解（transcoder 重建 + error 节点），**不是前向替换**。

### 2. `handwritten`（手写 hook）才是真正的「替换模型」

- `logit_diff 手写 = −1.3/−9.0/−3.3`，符号翻转（指向 S），与 A2 的 `logit_diff_repl` 一致。
- dense 版（A2）与稀疏版（A2X）结果一致（差 <0.15，浮点/稀疏化误差），说明手写逻辑稳定。

### 3. 手写重建逻辑**正确**（无规模无关 bug）

- 同输入下，手写重建 vs 官方重建差异 max 1.99 / mean 0.40，相对 0.5%–2.5%，是 **bf16 浮点精度**，非逻辑错误。

## 对任务书三选一的回答

- 判定框架 X/Y/Z 的前提「`model(input_ids)` 就是正确替换模型」**不成立**——它返回的是原始模型。
- 实质结论是 **Y 的核心**：手写 hook **没错**，**46% 误差、logit_diff 符号翻转、argmax 0/3 是真实发现**，
  不是脚本 bug。
- 修正后的准确表述：字面「把 MLP 换成 transcoder 重建」确实会损失 ~46% 并翻转 IOI 答案；
  这正好解释了 circuit-tracer 为什么必须把 **error 显式建模为节点**（而不是丢弃）。

## 遗留观察（待后续验证，非本次范围）

- 若 2.5M 也得到与 426k 相近的 err_ratio，那是一个独立的观察，需单独确认 2.5M 的加载/重建流程；
  但 A2X 已排除「手写逻辑有规模无关 bug」这一解释。
