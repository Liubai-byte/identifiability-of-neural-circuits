# A2：replacement model 保真度

- 方法：A（attribution graphs / circuit-tracer）
- 模型：`google/gemma-2-2b`（bf16）；transcoder：`mntss/clt-gemma-2-2b-426k`
- 样本：3 条 IOI clean prompt；机器可读：`artifacts/A2_fidelity.csv`

## 数字（原样，未取整美化）

| example | n_pos | mean_err_ratio | max\|Δlogit\| | mean\|Δlogit\| | argmax 一致 | logit_diff 原 | logit_diff 替换 | Δ(logit_diff) |
|---|---|---|---|---|---|---|---|---|
| ioi_0000 | 15 | **0.459** | 27.25 | 7.34 | **否** | +3.25 | **−1.44** | −4.69 |
| ioi_0001 | 15 | **0.461** | 20.25 | 3.81 | **否** | +4.13 | **−9.00** | −13.13 |
| ioi_0002 | 15 | **0.477** | 27.38 | 6.09 | **否** | +4.63 | **−3.13** | −7.75 |

- A2.4：`final_logit_softcapping = 30.0`（`cfg.output_logits_soft_cap`，两侧一致）。

## ⚠️ 醒目：误差占比与目标贡献同量级，且**翻转了 IOI 答案**

1. **error 占比 ≈ 46%**（`||mlp_out − reconstruction|| / ||mlp_out||`）。这是 A2.3 定义的「误差节点占输出贡献的比例」的直接读数，
   **与 reconstruction 本身（≈54%）同量级**——按任务书要求必须醒目标出。
2. **argmax 一致率 = 0/3**：替换模型的 top-1 预测在三例中**全部**与原模型不同。
3. **logit_diff 符号翻转**：原模型三条均为正（正确指向 IO 名），替换模型三条**全变负**（指向 S 名）。
   即「MLP → transcoder 重建」这个替换，把 IOI 的正确答案丢掉了。

## 结论（供人工判断，我不替你们定）

- 426k CLT 的**重建误差太大（~46%）**，不足以无损保留 IOI 电路；这是 426k 与 2.5M 之间的本质差距
  （2.5M 每层 feature 数约 6 倍，重建误差应显著更低）。
- 注意：circuit-tracer 的归因方法**本身把 error 显式建模为节点**（不丢弃），所以 A3 的归因图仍然可用，
  但其中「error 节点」会占很大比重。这不违反任务书 §9 第 3 条（error 不静默丢弃），但结论解读时必须把它算进去。
- **这是继续往下跑之前必须让人类知道的点**（任务书 §9 第 10 条）。
