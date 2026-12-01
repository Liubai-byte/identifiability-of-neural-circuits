# 现有多语言结果评估

本次只读取现有结果，未重跑归因。不同方法的数据不同，全部结论均为描述性；不报告配对检验或因果效应。

## 固定条件：方法间组件排序与重叠

A/C 使用已有 MLP layer×token position 分数。A 的 CLT read-layer 映射与 B/C 的实际 MLP hook 并非严格等价；此处沿用已有映射。A/B、B/C 因组件类型不同而不计算重叠，不能把 N/A 解读为零重叠。

| 条件 | 方法对 | 状态 | Spearman | Kendall tau-b |
|---|---|---|---:|---:|
| en | A/B | incompatible_component_units | N/A | N/A |
| en | A/C | descriptive_different_inputs_allowed | 0.8158 | 0.6394 |
| en | B/C | incompatible_component_units | N/A | N/A |
| zh | A/B | incompatible_component_units | N/A | N/A |
| zh | A/C | descriptive_different_inputs_allowed | 0.7520 | 0.5887 |
| zh | B/C | incompatible_component_units | N/A | N/A |
| zh_enname | A/B | incompatible_component_units | N/A | N/A |
| zh_enname | A/C | descriptive_different_inputs_allowed | 0.7120 | 0.5523 |
| zh_enname | B/C | incompatible_component_units | N/A | N/A |

| 条件 | 方法对 | k | Jaccard | 共同组件数 | disagreement=1−J |
|---|---|---:|---:|---:|---:|
| en | A/C | 10 | 0.2500 | 4 | 0.7500 |
| en | A/C | 20 | 0.2500 | 8 | 0.7500 |
| en | A/C | 50 | 0.4925 | 33 | 0.5075 |
| zh | A/C | 10 | 0.2500 | 4 | 0.7500 |
| zh | A/C | 20 | 0.3793 | 11 | 0.6207 |
| zh | A/C | 50 | 0.4286 | 30 | 0.5714 |
| zh_enname | A/C | 10 | 0.2500 | 4 | 0.7500 |
| zh_enname | A/C | 20 | 0.2121 | 7 | 0.7879 |
| zh_enname | A/C | 50 | 0.3699 | 27 | 0.6301 |

## 固定方法：角色分数分布

A/C：角色内 token 分数取均值，再跨层取均值；在六个角色内归一化。B：仅对各条件选出的 Top-10 头，取各角色 recovery 的绝对值均值，再在四个已测角色内归一化。B 的 place/object 未测量；其分布受各条件头选择不同的影响，不能代表全部 208 个头。负 recovery 的方向保存在 JSON/CSV 中。

| 方法 | 条件 | io | s1 | s2 | place | object | end |
|---|---|---:|---:|---:|---:|---:|---:|
| A | en | 0.2768 | 0.1502 | 0.1233 | 0.0825 | 0.0759 | 0.2913 |
| A | zh | 0.2647 | 0.1869 | 0.1156 | 0.0597 | 0.0771 | 0.2962 |
| A | zh_enname | 0.2516 | 0.1652 | 0.1196 | 0.0626 | 0.0795 | 0.3214 |
| B | en | 0.2116 | 0.1118 | 0.0886 | N/A | N/A | 0.5880 |
| B | zh | 0.0140 | 0.0101 | 0.0073 | N/A | N/A | 0.9686 |
| B | zh_enname | 0.2548 | 0.1188 | 0.0574 | N/A | N/A | 0.5690 |
| C | en | 0.3484 | 0.3402 | 0.2044 | 0.0069 | 0.0055 | 0.0946 |
| C | zh | 0.3976 | 0.2775 | 0.1976 | 0.0119 | 0.0144 | 0.1010 |
| C | zh_enname | 0.4125 | 0.3223 | 0.1761 | 0.0052 | 0.0063 | 0.0776 |

| 方法 | 条件对 | 角色分布总变差距离 TVD |
|---|---|---:|
| A | en/zh | 0.0427 |
| A | en/zh_enname | 0.0487 |
| A | zh/zh_enname | 0.0347 |
| B | en/zh | 0.3806 |
| B | en/zh_enname | 0.0502 |
| B | zh/zh_enname | 0.3996 |
| C | en/zh | 0.0695 |
| C | en/zh_enname | 0.0649 |
| C | zh/zh_enname | 0.0598 |

TVD = 0.5 × 各角色归一化份额差的绝对值之和；0 表示分布相同，1 表示完全分离。B 的 TVD 仅描述选定头的四角色分布。

## 跨条件组件比较（辅助）

A/C 比较 layer×role；B 比较全部 208 个 layer×head，按带符号 recovery 降序排序。此表不同方法使用的组件空间不同，数值不作方法优劣排名。

| 方法 | 条件对 | 组件单位 | Spearman | Kendall tau-b | Top-10 Jaccard |
|---|---|---|---:|---:|---:|
| A | en/zh | mlp_layer_role | 0.8899 | 0.7306 | 0.4286 |
| A | en/zh_enname | mlp_layer_role | 0.9328 | 0.7911 | 0.6667 |
| A | zh/zh_enname | mlp_layer_role | 0.9292 | 0.7935 | 0.4286 |
| B | en/zh | attention_head | -0.1713 | -0.1293 | 0.1111 |
| B | en/zh_enname | attention_head | 0.5326 | 0.4142 | 0.6667 |
| B | zh/zh_enname | attention_head | -0.1727 | -0.1139 | 0.0000 |
| C | en/zh | mlp_layer_role | 0.8293 | 0.6464 | 0.5385 |
| C | en/zh_enname | mlp_layer_role | 0.8773 | 0.7065 | 0.8182 |
| C | zh/zh_enname | mlp_layer_role | 0.8215 | 0.6482 | 0.5385 |

## 口径与来源

- Top-k 分数相同时按组件坐标排序；边界 ties 数量和完整排名差保存在 metrics.json。Spearman/Kendall 使用平均秩和 tau-b；常量向量返回 null。
- 完整网格必须相同才计算组件重叠；未测量的 head/role 不补零。
- A/C 保留各自的原始聚合口径，不比较原始数值大小；本报告没有重新定义或重算原始归因分数。
- EN 的 B 输入明确使用 head_scores_en.json；另一个 head_scores_en_bf16.json 未混入。历史 head 文件未完整记录模型和精度，来源以文件哈希为准。
- 输入文件、任务及角色文件的路径和 SHA-256 保存在 manifest.json。A 的任务来源由归档恢复，不能把后补的哈希当作原运行已经记录的证明。
- 所有条件的输入均按原样使用；没有因为样本不同而过滤，也没有把相同 ID 当作相同文本。

详细分歧组件、Top-k 交集、独有组件与完整排名差见 metrics.json。role_distributions.csv 保留归一化前的分数与 B 的带符号均值；semantic_scores.csv 保留 A/C 的 layer×role 分数。
