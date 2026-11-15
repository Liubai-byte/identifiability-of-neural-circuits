# 中英文 IOI 留出集：激活修补层级对比

## 范围与数据冻结

本报告比较同一 Gemma 2 2B 模型、同一 IOI 语义任务在英文和中文提示下的 MLP 层敏感度。使用 `task.json` 的随机种子 0 洗牌序列中索引 100:200 的原定 `test` 部分；前 100 条 ID 与已冻结的 `task_discovery.json` 一致。按预先写定的模板和分词条件筛得 40 对样本；同一对的 ID、人物关系、正确/错误答案语义一致。筛选未使用留出集模型输出。完整任务、样本审计和 SHA256 见本目录的 `task_*_test.json`、`sample_audit.json` 与 `run_metadata.json`。其余 60 条不满足本轮双语模板及 token 条件，结论只覆盖这 40 对。

环境为现有学校 GPU 容器的 CUDA 0、`bfloat16`、本地缓存的 `google/gemma-2-2b`。没有重新下载或提交模型权重。模型快照路径、任务哈希、运行时提交号在 `run_metadata.json`。

## 方法与校验

每种语言对每一对 clean/corrupted 提示，取最后一个输入 token 位置的「正确答案 token logit − 错误答案 token logit」作为 margin。把 corrupted 的 `blocks.{layer}.hook_mlp_out` 在答案相对末位注入 clean，逐层遍历 26 个 MLP 层；层分数为 40 条样本上 `abs(clean margin − patched margin)` 的平均值。方向是 **corrupted → clean**，因此分数是敏感度，不能直接解释成恢复率或正确性下降。

随机位置对照使用同一 corrupted 来源与同一层，在每条样本内固定抽取一个非末位位置注入 clean；随机种子由 `SHA256(id + language)` 决定。逐样本带符号 margin 和随机位置结果在 `signed_diagnostics_*_test.json`。两个语言的 26 层汇总分数都与独立重算完全一致，最大误差为 0；`validate_scores.py` 也通过。

`TaskSpec` 中英文的 `answer_position` 是各自任务的逻辑位置（英文 12、中文 13）；TransformerLens 分词后的实际末位索引可能受 BOS 和词粒度影响。评分器按 `answer_relative` 取真实末位。本报告只在共同的 **层号** 上比较，不把不同语言的 token 索引当成相同位置。

## 留出集结果

| 指标 | 结果 |
| --- | ---: |
| 每种语言样本 | 40 对 |
| clean margin > 0 | 英文 40/40；中文 40/40 |
| corrupted margin < 0 | 英文 16/40；中文 18/40 |
| 两种语言均 corrupted margin < 0 | 4/40 对 |
| 26 层分数 Spearman | 0.9332 |
| 26 层分数 Kendall tau | 0.8050 |
| Top-3 层 Jaccard | 0.2000（共有 25 层） |
| Top-5 层 Jaccard | 0.4286（共有 17、24、25 层） |
| Top-10 层 Jaccard | 0.6667 |

英文 Top-5 为 25、24、22、17、20 层；中文为 25、17、23、24、18 层。整体排序一致，但尖端层集合存在明显差异。按预定顺序拆成前后各 20 对，英文两个半样本 Top-5 共有 25、24、22、17 四层；中文共有 25、17 两层，说明中文 Top-5 在这个样本量下更不稳定。

各语言自身 Top-5 上，末位注入的平均绝对 margin 变化分别是英文 0.2075、中文 0.2306；固定随机非末位注入分别为 0.0319、0.0425。这个位置对照支持末位效应较大，但它不是随机层或随机模型的完整零假设。

带符号明细限制了因果结论：两种语言分数最高的 25 层，平均 `clean − patched` 分别为英文 −0.1000、中文 −0.0984；英文只有 14/40、中文只有 13/40 条为正。这说明其高绝对分数经常来自 margin **增加**，不能称作稳定地破坏正确答案的共同关键层。

## 解释与限制

本轮可以确认：在这 40 对冻结双语提示上，MLP 层的**整体绝对敏感度排序**高度相近；Top-5 的精确层选择与干预方向没有同等强度的一致性证据。尤其 corrupted 提示并未在大多数样本上把答案偏好翻转，两种语言同时翻转的只有 4 对，所以不能把本轮分数称为 clean/corrupted 行为恢复效果，也不能据此断言存在共享的语言无关 IOI 因果回路。

其他边界：仅一个模型、一个任务家族、一种中文模板、MLP 输出层级与末位注入；中英文答案 token ID 和序列长度不同；40 对样本来自筛选后的留出集。报告中的排序相关是描述性统计，层与层以及样本与样本并非独立检验单位，不报告常规 p 值。若继续研究，应先改善 corrupted 行为翻转比例，再增加模板、名字和模型，并测试方向一致的修补与跨语言迁移。

## 复现

从项目根目录、现有 `.venv` 与已缓存模型运行：

```bash
.venv/bin/python scripts/prepare_cross_language_heldout.py
.venv/bin/python scripts/run_cross_language_heldout.py
.venv/bin/python scripts/run_cross_language_diagnostics.py
.venv/bin/python scripts/validate_scores.py analysis/cross_language_heldout/scores_activation_patching_en_test.json analysis/cross_language_heldout/task_en_test.json
.venv/bin/python scripts/validate_scores.py analysis/cross_language_heldout/scores_activation_patching_zh_test.json analysis/cross_language_heldout/task_zh_test.json
.venv/bin/python scripts/summarize_cross_language_heldout.py
```

机器运行日志为 `heldout_run.log` 和 `diagnostics_run.log`；精确数值、Top-k 集合与半样本结果以 `summary.json` 为准。此报告对应分支 `experiment/cross-language-consistency`，不包含其他方法的跨语言结论。
