# 方法 B（Activation Patching）文件导航

本页是仓库中方法 B 文件的入口。方法 B 使用激活修补；不同阶段的样本、供体和分数定义有差异，阅读结果时先确认所属批次。

## 从哪里开始

| 想找的内容 | 先读 | 再看 |
| --- | --- | --- |
| 三方法比较中的最初方法 B 基线 | [对齐基线复现说明](analysis/activation_patching_aligned/RUN.md) | [正式分数](scores_activation_patching_aligned.json)、[分析图表](analysis/activation_patching_aligned/report.md)、[方法实现](src/identifiability/methods/activation_patching.py) |
| 79 对题的 EN／ZH／中文句子＋英文名完整 MLP 扫描 | [79 对扫描报告](analysis/method_b_full_grid_79/report_zh.md) | [复现说明](analysis/method_b_full_grid_79/RUN.md)、该目录下三份 `scores_activation_patching_*_full.json` 和三份 `signed_effects_*.jsonl` |
| 统一 100 对题的三条件全网格扫描和位点选择 | [位点选择报告](analysis/method_b_paired100/site_selection_report_zh.md) | [冻结输入](analysis/method_b_paired100/input/)、[三份扫描分数](analysis/method_b_paired100/results/)、[运行脚本](scripts/run_method_b_paired100.py) |
| 100 对题的 L25／END 定点实验、内容供体和组件对照 | [定点实验报告](analysis/method_b_paired100/role_swap_100_report_zh.md) | `analysis/method_b_paired100/results/role_swap_{primary,content,specificity}_100.jsonl`、同目录的 `run_role_swap_100.py` 与 `run_role_swap_content_100.py` |
| 最近的 100 对题“姓名写法 × 题中角色”实验 | [四条件直接报告](analysis/method_b_paired100/role_swap_mixed_100_report_zh.md) | [逐题数据](analysis/method_b_paired100/results/role_swap_mixed_100.jsonl)、[统计汇总](analysis/method_b_paired100/results/role_swap_mixed_100_summary.json)、[运行脚本](analysis/method_b_paired100/run_role_swap_mixed_100.py) |
| 提供给三方法比较负责人的 100 对角色对齐分数 | [交接说明](analysis/method_b_paired100/handoff/README.md) | 同目录的 `scores_by_role_5.json`、`scores_by_role_6_query_addendum.json` 和 `handoff_manifest.json` |
| 较早的跨语言机制追查 | [中文姓名换英文名报告](analysis/cross_language_mechanism_confirm/zh_enname_mlp_report.md) | [内容匹配与独立样本报告](analysis/cross_language_mechanism_confirm/confirmation_report_zh.md)、[组件路径报告](analysis/cross_language_mechanism_confirm/component_path_report.md) |

## 批次与指标

- **最初的对齐基线**使用 `task_discovery.json` 中的 100 个提示对。三方法比较所用的方法 B 文件是根目录的 `scores_activation_patching_aligned.json`；旧的 `scores_activation_patching.json` 使用另一套位置坐标，详见基线复现说明。
- **79 对全网格扫描**使用冻结的 79 个 ID，输出的是 EN、ZH、中文句子配英文名的绝对 token 坐标分数。该批不能当作后续 paired100 的同批复现。
- **paired100 扫描**使用 `analysis/method_b_paired100/input/` 中冻结的 100 对题。三条件全网格结果是 `results/scores_activation_patching_{en,zh,zh_enname}.json`；分数表示平均绝对干预幅度。位点选择报告再用其他题供体作对照。
- **paired100 的角色互换定点实验**使用同一批 100 对题，比较本题角色互换供体与三个其他题供体。`role_swap_100_report_zh.md` 汇总三种语言条件、内容和组件对照；`role_swap_mixed_100_report_zh.md` 汇总中文句子中四种姓名写法与角色条件。这里报告的是带方向的候选 logit 差，不能与全网格的非负重要性分数直接相减。
- 这些修补实验测量的是**候选姓名分数**。是否发生完整回答翻转，要看单独的生成检查；报告中的解释边界应随结论一起引用。

## 新对话快速定位

先告诉新对话当前分支和实验批次，再提供具体入口。例如：

> 请查看仓库 `Liubai-byte/1903_project` 的 `experiment/cross-language-consistency` 分支。先读根目录 `METHOD_B_GUIDE.md`。我关心方法 B 最近的 100 对“姓名写法 × 角色”实验：先读 `analysis/method_b_paired100/role_swap_mixed_100_report_zh.md`，再核对 `analysis/method_b_paired100/results/role_swap_mixed_100_summary.json` 和逐题 JSONL。请不要把它与最初的 discovery100 或 79 对题结果混为同一批实验。

本地仓库中可用以下命令列出方法 B 文件：

```bash
git ls-files 'analysis/method_b_paired100/*' 'analysis/method_b_full_grid_79/*' 'analysis/activation_patching_aligned/*' 'scripts/*method_b*' 'src/identifiability/methods/activation_patching.py'
```
