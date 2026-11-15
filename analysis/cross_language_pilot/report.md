# 中英文 IOI 配对试运行（探索性）

## 范围

- 模型：google/gemma-2-2b；GPU：RTX 5090；模型缓存位于仓库外。
- 数据：冻结 task_discovery.json 中按既定顺序找到的前 8 个合格样本。中英文本使用相同 ID、人物角色和事件。此批用于验证流程，不作为独立验证集。
- 方法：Method B，逐层替换 blocks.{layer}.hook_mlp_out，在两种语言各自答案位置对齐。英文位置 12，中文位置 13。分数是 clean 输入替入 corrupted MLP 输出后 logit difference 变化的绝对值，再跨提示取均值。
- 代码与输入：scripts/prepare_cross_language_pilot.py、scripts/run_cross_language_pilot.py、task_en_discovery.json、task_zh_discovery.json。模型、任务哈希与参数见 run_metadata.json。

## 流程验证

- GPU 与模型加载、单次生成均成功，见 smoke_test.log。
- 8 对提示在各语言内部的 clean/corrupted token 长度相等；中英文答案均为单 token；审计见 sample_audit.json。
- 两种语言的 8 个 clean logit difference 均为正。中位数：英文 3.4375，中文 4.5；corrupted 中位数分别为 -0.625、-1.4375。
- 初次运行因中文位置误设为 12，被 TaskSpec 校验阻止，见 pilot_run_attempt1.log。修正为根据各语言样本答案位置生成后，两种语言各完成 26 层计算，见 pilot_run.log。

## 描述性比较

| 指标 | 值 |
| --- | ---: |
| 26 层分数 Spearman 秩相关 | 0.6943 |
| Top-5 Jaccard | 0.2500（共同层 22、25） |
| Top-10 Jaccard | 0.4286（共同层 19、20、22、23、24、25） |
| 英文 Top-5 层 | 25、22、20、17、18 |
| 中文 Top-5 层 | 25、23、19、16、22 |

这些值来自同一批 8 对探索样本。层之间并非独立观测，因此不把常规 Spearman p 值解释为跨语言一致性的显著性证据。绝对值聚合只衡量敏感度，不能说明修补使答案更好或更差。正式结论需要与探索样本分开的批次、逐样本带符号的 clean/corrupted/patched 记录、语言内分半稳定性和随机位置对照。
