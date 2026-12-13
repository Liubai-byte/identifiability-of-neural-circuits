# L17/P2 复核方案（2026-12-13）

## 已核对的事实

- 旧英文 discovery 扫描使用 100 对题。`P2` 是 13 个答案相对位置中的编号，运行时映射到提示的倒数第 11 个 token；`L17/P2` 的平均绝对分差变化为 0.52875。旧题的 clean/corrupted 同时更换了两个人名。
- 后续冻结的 79 对题使用角色互换：两个人名不变，仅更换句中重复出现的施事人。这 79 对与旧 100 对没有 ID 重叠。
- 79 对的三条件完整绝对位置扫描已经完成。把每题的旧 `P2` 映射为 `sequence_length - 11` 后，L17 在 EN、ZH、中文句子＋英文姓名各 79 题的修补效应均精确为 0。因此无需为这三组、这个既定 actor-swap 操作重做相同的全扫描。
- 旧扫描分数是 `mean(abs(clean_margin - patched_margin))`；后续内容检查使用目标供体减三个其他题供体的带符号差。两种数值不可直接比较。

## 要检验的问题

L17/P2 的旧高分是否主要由更换句中姓名产生？在相同接收题、相同样本和相同指标下，比较“只换姓名”和“只换角色”两种 donor 操作。

## GPU 运行前的预检

1. 固定 `content_language_manifest.json` 的 79 个 source ID，不按新效果筛题；接收方统一用各条件的 clean 提示。
2. 从每个 clean 提示构造两种 donor：原 actor-swap corrupted；保持角色关系、但同时替换两个人名的 name-replacement corrupted。英文 replacement 姓名从旧 discovery 用过的姓名池中预先选定，并避免与原姓名及三个对照题姓名重叠。
3. 用 Gemma tokenizer 核对 clean/donor 的 token 长度、P2 对应的实际 token、姓名边界以及两个候选答案的 token ID。只比较确有同一功能位置的题；任何排除必须记录 ID 和理由，不能按修补效果决定。
4. 为每种 donor 操作预先固定三个其他题对照，优先沿用现有 actor-swap 对照；name-replacement 对照需按相同替换规则单独构造，并在看结果前固定。

## 最小定点运行

- 模型、精度和 hook：沿用 Gemma 2 2B、bfloat16、`blocks.17.hook_mlp_out`；同时测试 L17/END 与 L25/END，作为与现有末位实验的同批比较。
- 位置：旧 `P2 = sequence_length - 11`；END 为每条提示最后一个输入 token。不要把旧 P2 当作绝对位置 2。
- 对每个 source ID、语言条件、donor 操作、层位和对照，保存未修补及修补后两个候选姓名的 raw logits、log probabilities、分差、实际 token 位置、donor ID 和候选 token ID。
- 核心比较：同一 source ID 内的目标供体效果减三个其他题供体的平均效果；分别报告正确姓名、竞争姓名和二者分差的带符号变化，按 ID 配对 bootstrap 95% 区间。先报告 EN；若 name-replacement 在 L17/P2 产生明确的额外效应，再扩展 ZH 与混合姓名。
- 先用 2 个 ID 做烟雾测试，核对缓存向量、位置和输出；正式输出另存新文件，不覆盖已有结果。

## 解释边界

- 若只换姓名在 L17/P2 有效、只换角色仍为 0，说明旧最高点对姓名替换敏感；不能由此称其为 IOI 角色运算的关键点。
- 若两种操作都有效，检查它们是否落在同一 token 角色、同一候选分数分解上，再谈共同机制。
- 若新构造的姓名替换也为 0，需核对旧 100 对模板、姓名选取、tokenization 与样本差异；不能仅据此判定旧扫描错误。
- 这仍是基于旧扫描最高点的探索性复核。若要作确认性结论，应另设独立样本和预先固定的比较指标。

## 现有依据

- `analysis/activation_patching_aligned/report.md` 和 `RUN.md`
- `analysis/method_b_full_grid_79/report_zh.md` 及三份 `signed_effects_activation_patching_*_full.jsonl`
- `analysis/cross_language_mechanism_confirm/zh_enname_mlp_report.md`
- `scripts/run_candidate_logit_split.py`、`scripts/run_candidate_logit_reverse.py`
