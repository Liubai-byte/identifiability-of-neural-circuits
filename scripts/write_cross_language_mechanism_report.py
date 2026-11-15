"""Render the frozen confirmation summary as a Chinese report."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'analysis/cross_language_mechanism_confirm'
summary = json.loads((ROOT / 'confirmation_summary.json').read_text())
conditions = ['mlp25_last', 'mlp24_last', 'mlp23_last', 'mlp25_minus2', 'mlp25_minus4', 'attn25_last', 'resid25_last']
labels = {'mlp25_last':'第25层 MLP，最后 token（主检验）', 'mlp24_last':'第24层 MLP，最后 token', 'mlp23_last':'第23层 MLP，最后 token', 'mlp25_minus2':'第25层 MLP，倒数第2个 token', 'mlp25_minus4':'第25层 MLP，倒数第4个 token', 'attn25_last':'第25层注意力输出，最后 token', 'resid25_last':'第25层残差流，最后 token'}
def fmt(r):
    return f"{r['mean']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
def excludes_zero(r):
    a,b=r['ci95']
    return a > 0 or b < 0
main=summary['conditions']['original']['mlp25_last']
framed=summary['conditions']['framed']['mlp25_last']
passed = (excludes_zero(main['language_difference_en_minus_zh']) and
          excludes_zero(main['en']['target_minus_control']) and
          excludes_zero(main['zh']['target_minus_control']) and
          main['en']['target_minus_control']['mean'] * main['zh']['target_minus_control']['mean'] < 0)
lines = [
'# 内容匹配对照与独立样本复现报告', '',
'## 设计', '',
'79 对中英文源样本在查看本轮修补结果前冻结，与原有 40 对和上一轮 29 对互斥；三批都来自同一 task.json 题型分布，不能称为外部数据集复现。筛选只依据提示、未修补的候选答案分数与贪心首 token。每个目标供体匹配三个其他样本供体：token 长度相同，未修补 clean/corrupt 候选答案优势接近，且答案名称对不同。方法与主检验在 control_addendum.md 中预先记录。', '',
'Y = 未修补 clean 候选优势 − 修补后 clean 候选优势；正值表示 clean 候选优势下降。E = 目标修补的 Y − 三个匹配对照的平均 Y。D = E(英文) − E(中文)。95% 区间按源样本对进行 5000 次配对 bootstrap（种子 20261115）；单位为候选答案 logit 差。', '',
'预定门槛：原始模板第25层 MLP 最后 token 的 D 区间排除 0，而且英文、中文 E 各自区间均排除 0、方向相反；随后还必须检查模板与位置/层/组件特异性。以下其他条件为事先指定的诊断分析，未做多重比较校正。', '',
'## 主检验：原始模板，第25层 MLP 最后 token', '',
'| 指标 | 均值 [95% CI] |', '|---|---:|',
'| 英文目标修补 Y | '+fmt(main['en']['target_effect'])+' |',
'| 英文匹配对照 Y | '+fmt(main['en']['matched_control_effect'])+' |',
'| 英文额外效果 E | '+fmt(main['en']['target_minus_control'])+' |',
'| 中文目标修补 Y | '+fmt(main['zh']['target_effect'])+' |',
'| 中文匹配对照 Y | '+fmt(main['zh']['matched_control_effect'])+' |',
'| 中文额外效果 E | '+fmt(main['zh']['target_minus_control'])+' |',
'| 语言差 D | '+fmt(main['language_difference_en_minus_zh'])+' |', '',
'中文目标修补本身使 clean 候选优势下降，但匹配对照也有同方向作用；扣除对照后，中文额外效果区间跨 0。英文的目标修补使 clean 候选优势上升，扣除对照后仍稳定。语言差区间排除 0，并在加前缀模板下同向（'+fmt(framed['language_difference_en_minus_zh'])+'）；但中文单独的额外效果未达到预定门槛。', '',
'## 预设的稳健性与特异性检查', '',
'表中只列 E 和 D；各条件的目标/对照 Y 及其区间见 confirmation_summary.json。', ''
]
for template in ['original','framed']:
    lines += ['### '+('原始模板' if template=='original' else '加前缀模板'), '', '| 条件 | 英文 E | 中文 E | D |', '|---|---:|---:|---:|']
    for condition in conditions:
        r=summary['conditions'][template][condition]
        lines.append('| '+labels[condition]+' | '+fmt(r['en']['target_minus_control'])+' | '+fmt(r['zh']['target_minus_control'])+' | '+fmt(r['language_difference_en_minus_zh'])+' |')
    lines.append('')
lines += [
'第23层 MLP 在两个模板下也有相同方向的语言差，而且两种语言的 E 区间都排除 0。故第25层的现象并非层特异。第24层方向相近，但单语言区间在原始模板下跨 0。',
'在第25层 MLP 的倒数第2、第4个 token 修补时，E 精确为 0。这与最后一层较早位置的 MLP 输出无法再经同层后续注意力影响最后位置的候选分数相符，因此只是结构性的负对照，不能单独证明内容定位。',
'第25层注意力输出和残差流也有明显效果；注意力对照的方向与 MLP 不同，残差流干预范围更广。这些检查不支持“只有指定的第25层 MLP 内容通路才产生差异”。', '',
'## 行为核对与结论', '',
'原始模板 79 对都满足候选分数和贪心首 token 翻转；完整回答的严格判定是英文 79/79、中文 66/79，另外 13 对中文回答含糊。加前缀模板只核对候选分数翻转 79/79，没有审计完整生成回答。修补指标是候选答案优势变化，不等于完整回答翻转。', '',
('预定主检验门槛已满足，但仍须限制到本模型、本题型与这些控制条件。' if passed else '预定主检验门槛未满足：中文 E 的置信区间包含 0。'),
'可报告为：在独立冻结的样本中，第25层目标修补与匹配对照之间的英中差值稳定复现；英文额外效果稳定，中文额外效果仍不确定；相邻层也出现类似差值。因此这是内容匹配对照下的跨语言现象，尚不足以声称找到专属的跨语言机制或电路。', '',
'局限：独立样本仍取自同一题型和数据分布；匹配只覆盖已测量的长度与答案优势，无法控制所有语义特征；中文完整回答有 13 对含糊；次级比较未经多重比较校正。', '',
'## 复现文件', '',
'- 数据与冻结规则：control_addendum.md、framed_control_manifest.json、task_en_selected.json、task_zh_selected.json。',
'- 原始逐样本记录：patch_primary_*.jsonl 与 patch_specificity_*.jsonl（不含 smoke1 文件）。',
'- 汇总命令：python scripts/summarize_cross_language_mechanism_confirm.py；报告命令：python scripts/write_cross_language_mechanism_report.py。',
'- 机器可读汇总：confirmation_summary.json；逐样本配对表：confirmation_per_pair.csv。', ''
]
(ROOT/'confirmation_report_zh.md').write_text(chr(10).join(lines))
print('wrote report; primary gate passed:', passed)
