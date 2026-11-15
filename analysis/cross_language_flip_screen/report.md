# 新增双语样本与干预的原始行为筛选

## 样本与方法

预注册提交 7425061 在运行本批模型之前固定了原始 task.json 随机种子 0 洗牌后索引 200:300 的候选范围。模板和 tokenizer 条件留下 63 对英文、中文语义配对的提示；与先前 40 对 heldout ID 不重叠。clean 保留原提示，corrupted 只把最后一句的递交者 B 改为 A，因此正确接收者从 A 变为 B，两位候选人仍出现在提示里。两个语言均只评估未修补的 Gemma 2 2B，未读取新批次激活修补分数。

预注册主指标是最后输入 token 处 logit(A)-logit(B)：clean > 0 且 corrupted < 0 记为翻转。补充指标是贪心下一 token 是否在 clean 中为 A、corrupted 中为 B。后者在预注册后作为核查加入，不能冒充预注册主指标。

## 全部 63 对候选的结果

| 指标 | 英文 | 中文 | 双语同时 |
| --- | ---: | ---: | ---: |
| 双候选偏好翻转 | 63/63 (100%) | 62/63 (98.4%) | 62/63 (98.4%) |
| 贪心下一 token 从 A 变为 B | 36/63 (57.1%) | 54/63 (85.7%) | 33/63 (52.4%) |

中文唯一未达到预注册主指标的是 ioi_0428：clean margin 为 -0.375，corrupted margin 为 -3.5625。其余 62 对构成 behavior_valid 子集。更严格的 33 对构成 greedy_valid 子集；这 33 对在两种语言里原始贪心答案都确实从 A 变为 B。后续机制实验若使用子集，必须说明它经过原始行为筛选，并同时报告完整 63 对的基线率。

双候选偏好翻转不等于自由生成答案翻转：尤其英文只有 36/63 条的贪心答案恰好从 A 变为 B。筛选后子集的 100% 成功率是筛选定义，不代表新提示在总体上的成功率。当前结果证明这一批干预比此前换掉两个人名的方式更适合检验 A/B 答案偏好，但尚未评估激活修补或跨语言因果机制。

## 文件与复现

- task_en_test.json、task_zh_test.json：冻结的完整 63 对候选。
- baseline_en_test.json、baseline_zh_test.json：逐样本 margin、候选 token ID、贪心 token ID。
- task_en_behavior_valid.json、task_zh_behavior_valid.json：预注册主指标双语同时通过的 62 对。
- task_en_greedy_valid.json、task_zh_greedy_valid.json：补充核查双语同时通过的 33 对。
- screen_summary.json：计数、比率、全部所选和排除 ID，以及基线文件 SHA256。
- sample_audit.json、screen_run_metadata.json、screen_run.log：样本审计、运行参数和日志。

在现有 GPU 容器、项目根目录和已缓存模型下运行：

    .venv/bin/python scripts/prepare_cross_language_flip_screen.py
    .venv/bin/python scripts/run_cross_language_flip_screen.py
    .venv/bin/python scripts/summarize_cross_language_flip_screen.py
