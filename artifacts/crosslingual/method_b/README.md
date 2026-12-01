# B 跨语言 MLP 分数归档

从本地远程跟踪分支 `origin/experiment/cross-language-consistency` 导入，来源提交：`31244f20d01bd19107a7ac1f5a70746e4f82a212`。

| 目录 | 每种语言样本数 | 划分 | 覆盖 |
|---|---:|---|---|
| pilot/ | 8 | discovery | EN、ZH；每种语言 26 层 × 1 个末位位置 |
| followup/ | 16 | discovery | EN、ZH；每种语言 26 层 × 1 个末位位置 |
| heldout/ | 40 | test | EN、ZH；每种语言 26 层 × 1 个末位位置 |

heldout 曾在清理中被移除，现已按要求从清理前备份恢复，且作为独立 test 批次评估。

每个目录包含两个 scores 文件、两个 task 文件、两个 baseline 文件，以及原始 run_metadata.json。所有导入文件保留源字节；manifest.json 记录源路径、SHA-256 和输入任务哈希核对信息。原元数据中的模型路径属于原运行机器，不是当前机器的新运行记录。

pilot、followup 和 heldout 是不同批次，不能合并为一个平均分。本地分别评估三批，见 [Method B end-position comparison](../../../results/crosslingual_evaluation/20261201T0225Z/report.md)。

- [pilot 英文分数](pilot/scores_activation_patching_en_discovery.json)
- [pilot 中文分数](pilot/scores_activation_patching_zh_discovery.json)
- [followup 英文分数](followup/scores_activation_patching_en_discovery.json)
- [followup 中文分数](followup/scores_activation_patching_zh_discovery.json)
- [heldout 英文分数](heldout/scores_activation_patching_en_test.json)
- [heldout 中文分数](heldout/scores_activation_patching_zh_test.json)

分数单位是 `mlp_layer_token`，hook 为 `blocks.{layer}.hook_mlp_out`。EN 的逻辑 token_position 为 12，ZH 为 13；由于 position_alignment 是 answer_relative 且只选择一个逻辑位置，二者均指实际输入序列末位，即预测答案前的位置，不是答案 token 本身。

这些分数可以和 A/C 的 end 位置在 26 个层上进行描述性比较。不能把 B 未测量的位置填零扩展成完整 layer×position 网格；不能据此获得 io/s1/s2/place/object 的角色分布。A/C 与本批次的数据不同，应保留该说明。

刷新分支后，另取得 [ZH-EN-name MLP 统计](zh_enname/zh_enname_mlp_summary.json)和[原报告](zh_enname/zh_enname_mlp_report.md)，来源为 `c056e9e` 的执行脚本及 `bad5bd7` 的统计提交。这个实验使用 79 个配对样本、MLP 23–25 层和末位 token，记录修补前后的候选答案 logit 差变化及区间。它不是 26 层的非负 `ComponentScores` 排名文件，不能直接放入上面的 Top-k overlap 矩阵。执行与汇总代码仍可从原分支提交恢复；根目录的重复脚本已移除。

主评估配置 [evaluate_existing_multilingual.yaml](../../../configs/evaluate_existing_multilingual.yaml) 仍使用 B 的 208-head 分数，以完成 B 的 head-level 角色分布分析。[evaluate_method_b_mlp_end.yaml](../../../configs/evaluate_method_b_mlp_end.yaml) 则分别评估 pilot、followup、heldout 的 `(layer, end)` 排序，并单列 ZH-EN-name 定向修补实验。只测 end 的 MLP 数据仍不能生成 `io/s1/s2/place/object/end` 六角色分布。
