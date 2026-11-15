# Proposal 5：三种「找回路」方法在同一个任务上是否一致

> **课程大作业 README** · 机械可解释性（Mechanistic Interpretability）方向
> 主题：比较与评估不同的可解释性方法（circuit discovery methods）
> 一句话概括：在**完全相同**的模型、任务、数据下，把「归因图」「激活修补」「梯度归因」三种主流"找回路"方法并排跑一遍，量化它们找到的回路到底一不一致、谁更可信——从而给机械可解释性里公认的 **identifiability（可辨识性）** 难题一个具体、可复现的答案。

---

## 目录

0. [选题定位：我在 XAI 的哪一块（含 B1/B2 详解）](#positioning)
1. [项目背景：为什么"找回路"这件事本身有争议](#1-项目背景)
2. [核心研究问题（RQ）与假设](#2-研究问题与假设)
3. [三种「找回路」方法详解](#3-三种找回路方法详解)
4. [研究方法与实验设计](#4-研究方法与实验设计)
5. [数据、模型与工具](#5-数据模型与工具)
6. [基线、评估指标](#6-基线与评估指标)
7. [预期贡献](#7-预期贡献)
8. [风险与对策](#8-风险与对策)
9. [参考文献（含 identifiability 专项补充）](#9-参考文献)
10. [专业名词解释（小白友好版）](#10-专业名词解释)
11. [推荐时间线与可交付物](#11-推荐时间线与可交付物)
12. [附录：为什么一个向量能"藏"一个意思](#vector-meaning)

---

<a name="positioning"></a>
## 0. 选题定位：我在 XAI 的哪一块（含 B1/B2 详解）

> 这一节回答"这个项目在可解释性（XAI）大图里的位置"，顺便讲清两个最容易混的点：**B1（面向输入输出的解释）vs B2（面向模型内部的解释）**，以及 B2 内部的**两个子问题**各自什么意思。

### 0.1 一句话定位

本项目属于 XAI 里的 **「机械可解释性 / 面向模型内部机制的解释」** 分支，更精确是这一支下的 **「回路发现方法」的「比较与评估」** 子方向。

- **研究对象**：三种"找回路"方法是否一致、谁更可信（identifiability）。
- **不是**：给某个预测解释"哪个输入词重要"（那是 B1 的事）。
- **IG 的角色**：它是从 B1（特征归因）借来当"对照组"的工具——这个"身份错位"正是本项目的卖点之一。

### 0.2 XAI 的完整切分（坐标系）

你最初说的"面向预测/用户 vs 面向模型内部"是一条正确的坐标轴（"解释对象"轴）。完整的切分长这样：

```
XAI / 可解释性
│
├─ A. 内在可解释性（Intrinsic / 玻璃箱）
│      用"本身透明"的模型：决策树、线性回归、可设计的注意力
│
└─ B. 事后解释（Post-hoc，针对黑箱，LLM 都在这）
     │
     ├─ B1. 面向「输入 → 输出」的解释（human-facing / 应用层）
     │     ├─ 特征归因 Feature Attribution：LIME、SHAP、IG、Grad-CAM、saliency
     │     ├─ 反事实/示例 Counterfactual & Example-based
     │     └─ 代理模型/规则 Surrogate & Rule-based
     │
     └─ B2. 面向「模型内部机制」的解释（Mechanistic Interpretability）
           ├─ 表征/特征层：SAE、探针 probing、logit lens
           └─ 回路/因果层：回路发现 circuit discovery
                 └─ 方法间的比较与评估  ← 本项目在这里
```

### 0.3 B1 和 B2 到底差在哪（结合案例）

用一个贯穿的例子：**"法国的首都是 ___" → 模型输出"巴黎"**。

**B1 的做法（不打开模型）：** 只问"这条预测里，哪个**输入词**贡献最大"。IG / SHAP 会算出来大概这样：

- "法国" 贡献 0.7，"首都" 贡献 0.3，"的""是" ≈ 0。

结论："因为输入里有'法国'和'首都'。" —— 它站在**输入和输出两端**，完全不看模型内部长什么样。这就像只记录"喂了什么、吐了什么"，不问"肚子里怎么消化"。

**B2 的做法（打开模型）：** 拆开模型内部，问里面**发生了什么计算**。这正是本项目的战场。它又分两个子问题（下一节详讲）：

- 表征层：模型内部"藏"了哪些概念（比如有没有一个内部方向专门表示"法国"）。
- 回路层：哪个组件、通过什么计算，导致了"巴黎"这个输出。

**两者的核心区别一张表：**

| | B1（面向输入→输出） | B2（面向模型内部） |
|---|---|---|
| 解释的对象 | 输入特征（词、像素） | 内部组件（attention head、MLP 神经元、特征方向） |
| 依据 | 相关性 / 敏感度（梯度大不大） | 因果（干预后行为变不变） |
| 粒度 | 单个预测（local） | 内部机制（这台机器"怎么工作"） |
| 目的 | 让人看懂、做审计 | 科学地搞清真实机制 |
| 典型方法 | LIME、SHAP、IG、Grad-CAM | SAE、probe、回路发现、激活修补 |

**一句话记**：B1 回答"哪个输入词害的"，B2 回答"模型脑子里哪根线在算"。

### 0.4 B2 内部的两个子问题，具体是什么意思（用神经网络内部结构解释）

先认识一下 Transformer 的"零件"（以 GPT 这类模型为例）：

| 零件 | 是什么 | 干什么 |
|---|---|---|
| **词嵌入 Token embedding** | 把每个词变成一个向量 | 输入的起点 |
| **残差流 Residual stream** | 贯穿所有层的"公共黑板"（一个向量） | 每层都往上写、也从上读 |
| **注意力头 Attention head** | 每层有多个 head | 决定"当前 token 该看哪些其它 token"，并把信息搬运过来 |
| **MLP（前馈层）** | 每层的一个小神经网络（两套权重 + 非线性） | 对残差流做非线性变换，常被理解成"知识查表/记忆" |
| **层归一化 LayerNorm** | 数值缩放 | 稳定训练 |
| **反嵌入 Unembedding** | 最后一层的一个矩阵 | 把最后的向量变成"每个词的概率" |

**子问题一："模型内部藏着哪些概念"（表征层）**

一个 token 走到第 8 层时，残差流里是一个 768 维（或更大）的向量，就是 768 个数字。问题来了：这个向量里，"法国"这个概念在不在？

- 概念不是整齐地存在"第 3 个数字 = 法国"这种位置，而是藏在**方向（direction）**里：768 维空间里有一根特定的"箭头"，向量在这根箭头上的投影（点积）越大，就表示"法国"的成分越多。
- **探针（probe）**：冻结这些向量，训练一个最简单的线性分类器，看它能不能从 768 个数字里"读出"这是不是在说法国。读得出来 → 说明"法国"确实线性地藏在这一层。
- **SAE**：把这个向量分解成几千个稀疏特征，每个特征 = 一根方向 + 一个强度。可能会找到一个特征"点亮"时，恰好对应"巴黎是法国首都"这个事实。

所以"藏哪些概念"= **做一次仓库清点**：模型内部到底存了哪些知识/概念，各自散落在哪一层、哪个方向上。它回答的是"**有什么**"。

**子问题二："哪个组件、通过什么计算，导致了这个行为"（回路层）**

光知道"法国这个概念存在"不够，还要知道"巴黎"这个答案是怎么**算出来**的。这就要顺着残差流，追踪一条因果链。对"法国的首都是 ___"，一个（简化但合理的）回路可能是：

1. **第 1 层某个 attention head**：从最后一个位置"回看"到"法国"这个词，把"法国"的信息搬进残差流的末位（一个"实体搬运"head）。
2. **第 5 层的 MLP**：它的神经元做了一次"查表"——看到残差流里同时有"法国"+"首都"，就往上写一个表示"巴黎"的向量（这是"知识/事实回忆"发生的地方）。
3. **第 10 层某个 attention head**：把"巴黎"信息从当前位置拷贝/放大到最终答案位置。
4. **反嵌入矩阵**：从最终位置的向量里读出"巴黎"方向，于是"巴黎"这个词的概率最高。

这一串 `{L1 的 head, L5 的 MLP, L10 的 head, …}` 加上它们之间的信息流，就是一条**回路**。它回答的是"**怎么用**"：哪个组件、在什么时候、做了哪步计算、把什么信息传给了谁、最后怎么变成"巴黎"。

**两个子问题的关系（一个类比）：**

- 表征层 = **仓库清点**：打开仓库，数一数有哪些零件（有哪些特征/概念）。
- 回路层 = **流水线**：看装配线上，这些零件怎么被一道道工序（attention / MLP）加工、传递、组装成成品。

> 本项目的三种方法（归因图、激活修补、梯度归因）产出的都是**回路**（一组组件 + 边），所以本项目严格属于 **B2 的"回路/因果层"**。表征层的工具（SAE / CLT）在这里只是**基建**——归因图就得先靠 CLT 把 MLP 换成可解释的特征，才能往下算。

### 0.5 XAI 其他块分别是干嘛的（相对你的项目）

| 分支 | 回答的问题 | 典型方法 | 主要用途 |
|---|---|---|---|
| **A 内在可解释性** | "能不能直接用透明的模型，省得解释？" | 决策树、线性模型、稀疏注意力 | 高风险场景（医疗、金融）宁可牺牲精度换透明 |
| **B1 特征归因** | "这条预测里，哪个输入词/像素最起作用？" | LIME、SHAP、IG、Grad-CAM | 用户信任、debug、合规审计 |
| **B1 反事实/示例** | "输入改成什么样，结果就变了？/ 哪个训练样本最像它？" | counterfactual、prototype、influence | 给用户"我该怎么改"的可操作建议 |
| **B1 代理/规则** | "能不能用简单规则近似这个黑箱？" | 可解释代理模型 | 粗略理解整体行为 |
| **B2 表征/特征层** | "模型内部'藏着'哪些概念？" | SAE、probing、logit lens | 找到可命名的内部概念 |
| **B2 回路/因果层** | "哪个组件、通过什么计算，导致了这个行为？" | 回路发现（归因图、激活修补） | 安全、对齐、能力研究、故障定位 |
| **B2 比较与评估（你）** | "这些'找回路'工具自己可靠吗？" | 多方法一致性 + 消融 | 给社区"该信哪个工具"的证据 |

**两条线的气质区别（介绍选题时有用）：**
- **B1 是"面向人"的**：目标是让外行/用户/审计者"看懂"，常用相关性、启发式，好坏看"人觉得合不合理"。
- **B2 是"面向科学"的**：目标是搞清模型**真实**的因果机制，好坏看"能不能通过干预/消融的证伪检验"，不在乎人类看着是否舒服。

本项目属于 B2，而且更进一步——它在**用 B2 的标准（因果有效性）去检验"哪个工具能真的揭示 B2 的机制"**。

---

<a name="1-项目背景"></a>
## 1. 项目背景：为什么「找回路」这件事本身有争议

### 1.1 机械可解释性想做什么

深度学习模型（尤其大语言模型 LLM）内部有几十亿个参数、成千上万个组件（attention head、MLP 神经元、特征），它们协同计算才得到最终输出。**机械可解释性（Mechanistic Interpretability）** 的目标，是把神经网络当成一块电路板，逆向工程出"模型完成某个任务时，到底是哪一小撮组件、通过怎样的信息流动、做了什么计算"。

这个"一小撮组件 + 它们之间的连线"就叫 **回路（circuit）**。找到回路，是机械可解释性的核心目标，因为它意味着你能**真正理解**（而不只是描述）模型为什么给出某个答案，进而能预测、能干预、能定位 failure mode。

### 1.2 找回路的方法百花齐放，但口径不一

过去几年，社区发明了多种"找回路"的方法，主流的有三类：

| 方法 | 一句话 | 哲学 |
|---|---|---|
| **归因图 / Circuit Tracing** | 把 MLP 换成可解释部件后，直接算每个组件对输出的"贡献图" | 在近似模型上做透明追踪 |
| **激活修补 / Activation Patching** | 把某个组件换成另一输入的输出，看答案跟着谁变 | 做"手术式"因果实验 |
| **梯度归因 / Integrated Gradients、Attention Rollout** | 算梯度或注意力流，给每个组件打"重要性分数" | 相关性 / 灵敏度分析 |

这三种方法各有拥趸、各有论文，但它们**很少在严格相同的设定下被并排比较过**。这带来一个尴尬的问题：如果一个方法说"这条回路是答案的关键"，另一个方法说"不，是那条"，我们该信谁？

### 1.3 核心难题：identifiability（可辨识性）问题

这是本项目的理论支点，也是它最有价值的地方。

**可辨识性（identifiability）** 这个词有两层含义，两层都直接击中机械可解释性的要害：

1. **统计/因果意义上的 identifiability（Pearl 传统）**：从观测数据能否**唯一**地反推出背后的机制/参数。如果两个不同的内部机制会产生完全相同的外部行为，那么只看行为就**永远无法区分**它们。

2. **机械可解释性意义上的 identifiability（本领域用法）**：同一个任务，可能存在**多种相互竞争、但都能通过现有因果检验的解释（回路）**。也就是说，"找到一条能通过消融检验的回路"不等于"找到了那条唯一的、真实的回路"。

一个经典类比：

> 数字 `12` 可以是 `3 × 4`，也可以是 `2 × 6`。如果你只能看到"结果是 12"，你分不清它内部到底是哪套乘法算出来的——甚至可能是 `6 + 6`。**行为（输出）不变，内部机制（回路）却可以有多种同样自洽的解释。**

Anthropic 自己在归因图论文里就坦诚：归因图只是"部分揭示"内部结构，是一个**解释透镜（lens）**，而不是 ground truth。学界对此已有共识，但**极少有人给出一个量化的、可复现的证据**——到底这几种方法分歧有多大？分歧发生在哪？谁更接近真实机制？

### 1.4 为什么这个项目"值得做、且能做"

- **新颖点**：把 identifiability 从"大家都同意的方法论担忧"变成一个**具体数字**——比如"三种方法找到的回路两两 Jaccard 重叠只有 0.3"。
- **可做性**：三种方法都有现成实现（`circuit-tracer`、TransformerLens、`captum` 等），**不需要训练任何模型或字典**，工作重心放在"统一评估框架"上，风险低、可控。
- **实用价值**：给社区一个"在这个任务上该信哪个方法"的实践建议。

---

<a name="2-研究问题与假设"></a>
## 2. 核心研究问题（RQ）与假设

### 研究问题

- **RQ1（一致性）**：在固定任务上，归因图、激活修补、梯度归因三种方法找到的"关键节点/边"，两两之间重叠多少？
- **RQ2（分歧来源）**：如果它们不一致，分歧来自哪里？例如：是不是一种方法偏爱 attention head，另一种偏爱 MLP 特征？是不是一种捕捉**直接效应**、另一种混入了**间接效应**？
- **RQ3（谁更可信）**：谁的 top-k 回路在被消融后最能解释行为（因果有效性最高）？

### 假设

- **H1**：三种方法在"重要节点"上只有**部分重叠，远不到一致**，尤其在 attention vs MLP 的权重分配上分歧最大。
- **H2**：归因图（因为做了替换模型线性化 + 因果追踪）在因果有效性上**优于**纯梯度归因（后者本质是相关性，可能把"只被读出、但没被用到"的信息误判为关键）。

---

<a name="3-三种找回路方法详解"></a>
## 3. 三种「找回路」方法详解

> 这一节是"方法论"部分的核心，把三种方法**在机械可解释性语境下到底怎么工作**讲清楚，以及它们为什么天然会给出不同的答案。

### 3.1 方法一：归因图（Circuit Tracing / Attribution Graph）

**出处**：Anthropic 的 *Circuit Tracing*（Ameisen et al., 2025）。

**核心思路**：Transformer 里最"看不懂"的是 MLP 层——它把一堆激活做非线性变换，很难拆成人类能命名的概念。归因图的做法是**先换零件，再算账**：

1. **搭替换模型（replacement model）**：用**跨层转码器（Cross-Layer Transcoder, CLT）** 把每一层的 MLP 替换成一个可解释的稀疏特征分解。CLT 把 MLP 这个"函数"拆成许多单义特征（feature），每个特征大致对应一个可命名的概念。
2. **冻结让连接变线性**：把 attention 的权重模式、层归一化（layer norm）等"冻结"住，使整个模型的计算近似变成**线性的**。线性意味着可以干净地算出"每个特征对最终输出的**直接效应（direct effect）**"。
3. **算图 + 剪枝**：于是能得到一张有向图——节点是特征/attention head，边是"特征 A 的输出流向了特征 B"。边有权重，把权重低于阈值的边剪掉，剩下的就是**归因图**。

**产物**：一张 adjacency matrix（邻接矩阵），取 top-k 条边即可得到一个"回路候选"。

**优点**：能在特征粒度上给出可读、可命名、跨层的解释；是当前最先进的回路发现工具之一。
**缺点**：依赖 CLT 近似的质量；归因图本身是"一种解释透镜"，Anthropic 也承认它不是 ground truth。

### 3.2 方法二：激活修补（Activation Patching）

**出处**：根植于 Pearl 的**因果中介分析（causal mediation analysis）**；在 mech interp 里由 TransformerLens 等工具普及，是"找回路"的黄金标准。

**核心思路**：不猜测，直接做"手术"。核心是**反事实干预（counterfactual intervention）**：

1. 准备一对输入：**干净 prompt**（clean，如"Mary 给 John 一个苹果"）和**污染 prompt**（corrupted，如把名字换成无关的"Alice 给 Bob 一个苹果"）。
2. 先正常跑一遍干净 prompt，把每一层每个组件的激活值缓存下来。
3. 再正常跑一遍污染 prompt，也缓存激活值。
4. **逐组件打补丁**：重新跑干净 prompt，但在某个特定组件（如第 5 层第 3 个 attention head）处，把它的激活值**换成污染 run 里对应的激活值**。观察最终答案改变多少（logit difference / accuracy drop）。
5. 改变越大，说明这个组件**因果上越关键**。

**产物**：一个"组件重要性"的排序（每个节点/边对应一个因果效应分数），取 top-k 即得回路。

**优点**：真正的因果操作，是其他方法要对照的"金标准"。
**缺点**：① 计算贵——每个组件要一次前向传播；② 有已知陷阱（见 3.4 的 Hydra effect）；③ 对"节点粒度"敏感。

### 3.3 方法三：梯度归因（Integrated Gradients / Attention Rollout）

**出处**：Sundararajan et al. (2017) 的 **Integrated Gradients**；Vig & Belinkov (2019) 与 Abnar & Zuidema (2020) 的**注意力可视化 / attention rollout**。

**核心思路**：用"模型对输入的敏感度"或"注意力权重的传播"来近似重要性。

- **Integrated Gradients（积分梯度）**：从"空输入/基线"到"真实输入"沿一条直线，把梯度一路累加（积分），得到每个输入分量对输出的贡献。它有公理化保证（满足若干"好的归因该满足"的性质，如完备性、敏感性）。
- **Attention Rollout（注意力流）**：把各层的注意力矩阵连乘/加权，得到一个"token 之间的信息流"图，近似刻画信息从输入一路流向输出的路径。可以进一步聚合到 attention head 粒度。

**产物**：同样是一个"组件重要性"排序，取 top-k 即得回路。

**优点**：快、便宜、易实现（`captum` 等库现成）。
**缺点**：本质是**相关性**而非因果——梯度高只说明"模型对这个组件敏感"，不保证"模型真的用它做了这个决策"。这是它最可能被 H2 打脸的地方。

### 3.4 为什么三种方法天然会分歧：一张对照表

| 维度 | 归因图 | 激活修补 | 梯度归因 |
|---|---|---|---|
| 看的是什么 | 特征/节点的直接效应 | 反事实的因果效应 | 梯度/注意力的灵敏度 |
| 哲学 | 在可解释副本上追踪 | 因果实验 | 相关性分析 |
| 天然偏好的组件 | MLP 特征（CLT 拆解的对象） | 看干预哪个变化大（attention 常被高估） | 梯度大的组件（attention head 常高） |
| 是否能区分**直接 vs 间接效应** | 能（线性化后算直接效应） | 能（edge patching 可分离） | 难（混在一起） |
| 计算成本 | 中 | 高 | 低 |
| 已知陷阱 | 依赖 CLT 近似质量 | 自修复（Hydra effect） | 相关≠因果 |

> **注意一个关键的"口径不对齐"问题**：归因图天然在**特征粒度**（CLT feature）上说话，激活修补常在**attention head / MLP 层**粒度上说话，梯度归因又常聚合到**head**。要把三者公平比较，**必须先统一"节点粒度"**（见 §4.4 的映射规则），这正是本项目"统一评估框架"的核心工作量之一。

---

<a name="4-研究方法与实验设计"></a>
## 4. 研究方法与实验设计

### 4.1 固定任务与模型（"严格控制变量"的关键）

- **任务（首选）**：**IOI（Indirect Object Identification，间接宾语识别）**。例如："When Mary and John went to the store, John gave a drink to ___"，模型要预测 **Mary**。
  - 选它的原因：它的机制已被社区反复研究过，存在公认的**黄金回路（golden circuit）**——由 name mover head、S-inhibition head、induction head 等构成（Wang et al., 2022）。这个"参照真值"让我们能客观评价三种方法谁更准。
- **任务（备选/补充）**：**fact recall（事实回忆）**，如"埃菲尔铁塔在哪"。用来证明结论可推广到 IOI 之外，避免"IOI 已被做烂"的批评。
- **模型**：**GPT-2-small**（IOI 的黄金标准，无数现成结果可对照）或 **Gemma-2-2b**（有 GemmaScope 现成 SAE/transcoder 字典，便于跑归因图）。

### 4.2 实验流程

1. **准备数据**：取 IOI 数据集（现成）或自建 fact recall prompt 集，统一为同一批 prompt。
2. **三种方法各产出一个"回路"**（同一批 prompt、同一模型）：
   - 归因图：用 `circuit-tracer` 生成每个 prompt 的邻接矩阵，取 top-k 边。
   - 激活修补：用 TransformerLens 逐节点/逐边 patch，按因果效应排序取 top-k。
   - 梯度归因：用 `captum` 算 integrated gradients，或算 attention rollout，取 top-k。
3. **一致性度量**：把三者的节点集/边集两两算 **Jaccard 重叠**，并算节点级别的 **rank 相关**（Spearman / Kendall）。
4. **因果有效性检验**：对每种方法的 top-k 回路做消融（ablation），量化"删掉这条回路后行为变化多大"，作为谁更可信的**客观判据**。
5. **（可选）召回检验**：用 IOI 黄金回路当"答案"，算每种方法找回它的 precision / recall。

### 4.3 伪代码（整体框架）

```python
# 统一评估框架示意（伪代码，不保证可运行）
methods = {
    "attribution_graph": run_circuit_tracer(model, prompts),
    "activation_patching": run_activation_patching(model, prompts),
    "gradient_attribution": run_integrated_gradients(model, prompts),
}

# 每个方法输出：{(node_or_edge): importance_score}
circuits = {name: top_k(scores, k=K) for name, scores in methods.items()}

# 一致性
for a, b in combinations(circuits, 2):
    jaccard[a][b] = len(circuits[a] & circuits[b]) / len(circuits[a] | circuits[b])
    spearman[a][b] = rank_correlation(scores[a], scores[b])

# 因果有效性（客观判据）
for name, circ in circuits.items():
    drop[name] = behavior(model.ablated(remove=circ), prompts) - behavior(model, prompts)

# 召回黄金回路（可选，针对 IOI）
for name, circ in circuits.items():
    precision[name], recall[name] = evaluate_against_golden_circuit(circ, GOLDEN_IOI_CIRCUIT)
```

### 4.4 关键工程细节：节点粒度对齐

三种方法的"节点"天然不在同一粒度上。为保证公平，需在论文里**明确说明映射规则**，例如统一映射到 **`(layer, attention_head)` 或 `(layer, MLP)` 粒度**：

- 归因图的 CLT 特征 → 映射回它所在的 MLP 层（或保留到特征粒度做一组额外比较）。
- 激活修补 → 直接在 `(layer, head)` / `(layer, mlp)` 粒度跑。
- 梯度归因 → 聚合到同样的 `(layer, head)` / `(layer, mlp)`。

> 建议**做两层比较**：一层在"粗粒度"（head/MLP 层）保证三者可比；一层在"归因图专属的特征粒度"展示它的额外能力。

---

<a name="5-数据模型与工具"></a>
## 5. 数据、模型与工具

| 资源 | 是什么 | 用在哪 |
|---|---|---|
| **IOI 数据集** | Indirect Object Identification，回路研究的黄金任务 | 主任务 |
| **fact recall prompt 集** | 自建的事实回忆题目 | 补充任务（推广性） |
| **GPT-2-small** | 小开源模型，IOI 研究黄金标准 | 主模型 |
| **Gemma-2-2b** | 有 GemmaScope 现成字典 | 主/备模型 |
| [`circuit-tracer`](https://github.com/Caerii/circuit-tracer) | Anthropic 开源的回路追踪库 | 方法一（归因图） |
| **TransformerLens** | 开源 mech interp 工具包（hook/patch/ablate） | 方法二（激活修补） |
| **captum / 自实现 IG** | 归因库（Integrated Gradients 等） | 方法三（梯度归因） |
| **GemmaScope** | Gemma-2 全层 SAE/transcoder 字典（现成） | 方法一依赖 |
| **Neuronpedia** | 特征可视化/标注平台 | 辅助理解 |

**给小白的建议**：不要自己训练 SAE/CLT（要 GPU、易翻车）。全部用现成字典 + 现成库，你 90% 的工作是"跑实验 + 统一框架 + 写分析"，而不是搭基建。

---

<a name="6-基线与评估指标"></a>
## 6. 基线与评估指标

### 基线（Baselines）

- **随机基线**：随机抽一组节点/边做消融，证明"因果有效性"这个指标不是随便都高（否则指标本身没区分度）。
- **黄金回路参照**：用 IOI 已有文献报道的黄金回路（induction heads、name mover heads 等）作为"参照真值"，看三种方法各自能不能把它找回来。

### 评估指标

- **一致性**：
  - 节点/边集合的 **Jaccard 重叠**：`J(A,B) = |A∩B| / |A∪B|`。
  - **秩相关**：Spearman ρ / Kendall τ（比较重要性排序是否一致）。
- **因果有效性**：
  - 消融后行为变化：**accuracy drop / loss increase**（越大说明这条回路越关键、越可信）。
- **（可选）召回**：
  - 每种方法找回"黄金回路"的 **precision / recall**。

---

<a name="7-预期贡献"></a>
## 7. 预期贡献

1. 一个**"多方法一致性"的量化结果**，直接回应 identifiability 问题——把"方法有分歧"这个泛泛的说法，落成"分歧到底多大、分歧在哪"的具体数字。
2. 给社区一个**"该信哪个方法"的实践建议**（至少在 IOI 这类任务上），例如"归因图与激活修补更接近真实机制，梯度归因适合当快速初筛"。
3. 一套**可复用的"统一评估框架"**（对齐节点粒度 + Jaccard + 因果有效性 + 黄金回路召回），后续可用于任何新出的"找回路"方法。

---

<a name="8-风险与对策"></a>
## 8. 风险与对策

| 风险 | 对策 |
|---|---|
| 三种方法的"节点"定义不对齐（一个看 MLP 特征、一个看 attention head） | 统一到 `(layer, head)` / `(layer, mlp)` 粒度，论文里明确写出映射规则 |
| 梯度归因的阈值难定 | 用一致的"top-k"而非绝对阈值，比较同规模回路 |
| IOI 已被做烂，新意不足 | 用 fact recall 或推理任务做第二个任务，证明结论可推广 |
| 归因图依赖 CLT 近似质量，可能不准 | 与激活修补（金标准）对照，若二者高度一致，反而说明归因图可信 |
| 激活修补计算量大 | 用 **attribution patching**（梯度近似 patch，Syed et al. 2023）先粗筛，再对 top-k 精 patch |

---

<a name="9-参考文献"></a>
## 9. 参考文献（含 identifiability 专项补充）

> 分五组：① 回路/因果基础；② 三种方法各自的出处；③ **identifiability / 方法可靠性专项（本项目重点补充）**；④ 任务与数据；⑤ 综述/框架。加粗的是与 identifiability 直接相关的关键文献。

### ① 回路与因果基础

- Elhage, N., et al. *A Mathematical Framework for Transformer Circuits.* 2021. —— 理解 attention 与 MLP 分工、残差流的数学基础。
- Elhage, N., et al. *Toy Models of Superposition.* 2022. —— 叠加（superposition）现象与多义性的理论来源。
- Olsson, C., et al. *In-context Learning and Induction Heads.* 2022. —— induction head，IOI 黄金回路的关键组件。
- Pearl, J. *Causality: Models, Reasoning, and Inference.* 教科书级。 —— 因果中介分析的理论底座，activation patching 的老家。

### ② 三种方法的出处

- Ameisen, E., et al. *Circuit Tracing: Revealing Computational Graphs in Language Models.* Transformer Circuits Thread, 2025. https://transformer-circuits.pub/2025/attribution-graphs/biology.html —— 方法一（归因图）。
- Lindsey, J., et al. *On the Biology of a Large Language Model.* Transformer Circuits Thread, 2025. —— 用归因图做 fact recall 案例的范本。
- Lieberum, T., et al. *Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2.* 2024. —— 现成 SAE/transcoder 字典。
- Wang, K., et al. *Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 small.* 2022. —— IOI 黄金回路，参照真值。
- Conmy, A., et al. *Towards Automated Circuit Discovery for Mechanistic Interpretability.* (ACDC) 2023. —— 自动回路发现的代表性方法。
- Sundararajan, M., et al. *Axiomatic Attribution for Deep Networks.* (Integrated Gradients) 2017. —— 方法三（积分梯度）。
- Vig, J., & Belinkov, Y. *Analyzing the Structure of Attention in a Transformer Language Model.* 2019. —— 注意力可视化早期工作。
- Abnar, S., & Zuidema, W. *Quantifying Attention Flow in Transformers.* 2020. —— attention rollout 的标准出处。
- Chefer, H., et al. *Transformer Interpretability Beyond Attention Visualization.* 2021. —— attention rollout 的改进/替代方案。

### ③ identifiability / 方法可靠性专项（**本项目重点补充**）

- **Geiger, A., Potts, C., & Wu, Z. *Causal Abstraction: A Theoretical Foundation for Mechanistic Interpretability.* 2023/2024 (arXiv:2301.04709).** —— 用"因果抽象 + interchange intervention"给出"一个高层因果模型何时是神经网络的有效抽象"的严格判据，直接形式化了 identifiability 问题。本项目最核心的理论参考文献。
- **Makelov, A., Lange, G., & Nanda, N. *Is This the Subspace You Are Looking For? An Interpretability Illusion for Subspace Activation Patching.* ICLR 2024.** —— 证明 subspace patching 存在"可解释性幻觉"：不同子空间能给出同样看似成立的 patching 结果，patching 无法唯一锁定相关子空间。直接支持"方法不唯一、不可唯一辨识"的论点。
- **McGrath, T., et al. *The Hydra Effect: Emergent Self-repair in Language Model Computations.* 2023.** —— 消融后模型会发生"自修复"，其他组件补偿被删组件，导致消融低估某些组件的因果作用、回路发现被误导。是"因果有效性指标"必须小心的陷阱。
- **Syed, A., Rager, C., & Conmy, A. *Attribution Patching Outperforms Automated Circuit Discovery.* NeurIPS 2023 Workshop.** —— 直接比较"attribution patching"与自动回路发现（ACDC），是**方法间并排比较**的先例和本项目的直接灵感来源。
- **Kramár, J., et al. *AtP*: An efficient and scalable method for localizing LLM behaviour to components.* ICML 2024.** —— attribution patching 的进阶实现，可当激活修补的加速器。
- **Friedman, D., et al. *Interpretability Illusions in the Generalization of Simplified Models.* 2024 (arXiv:2312.03656).** —— 简化模型/玩具模型上的回路可能不泛化，造成"可解释性幻觉"，是 identifiability 的又一侧面（找到的回路未必是真实机制）。
- **Kindermans, P.-J., et al. *The (Un)reliability of Saliency Methods.* 2017.** —— 经典的"显著性/梯度归因方法不可靠"证据，说明梯度归因的结论要谨慎对待。
- **Jacovi, A., & Goldberg, Y. *Towards Faithfully Interpretable NLP Systems.* 2020.** —— 定义"faithful（忠实）的解释"，是评价"方法找到的回路是否真实"的概念框架。
- **Marks, S., et al. *Sparse Feature Circuits: Discovering and Editing Interpretable Causal Graphs in Language Models.* 2024.** —— 特征级回路，可作为第四种"基准方法"或扩展，进一步丰富 identifiability 比较。

### ④ 综述 / 框架（快速上手）

- **Bereska, L., & Gavves, E. *Mechanistic Interpretability for AI Safety — A Review.* 2024 (arXiv:2404.14082).** —— 综述，涵盖回路发现、评估与 identifiability 的现状，适合写"背景"章节引用。
- Nanda, N. *Mechanistic Interpretability: A Crash Course / 各种博客与教程.* —— TransformerLens 作者，实操入门首选。

---

<a name="10-专业名词解释"></a>
## 10. 专业名词解释（小白友好版）

> 每个词给三层：**一句话直觉 → 稍微严谨的解释 → 一个类比**。按"本项目用到的重要性"排序，聚焦 Proposal 5 的相关概念。

### 10.1 基础范式

**机械可解释性（Mechanistic Interpretability）**
- 直觉：把神经网络当电路，逆向工程出"它到底怎么算出这个结果的"。
- 严谨：目标是找到模型内部**可被验证的因果机制**（哪些组件、在什么条件下、做了什么计算），而非只给一个相关性的重要性分数。
- 类比：不是"这车油耗高因为发动机大"，而是"拆开发动机，找到具体是哪个齿轮在带动它"。

**黑箱 / 白箱 / 灰箱**
- LLM 是**灰箱**：所有中间激活值都能读到，但太多、太乱、没法直接读懂。可解释性就是把灰箱"洗"得更白一点。

### 10.2 表征与特征

**激活值（Activation）**
- 模型某层"算出来的那一串数字"（一个向量），表示当前 token 在某个位置的内部状态。所有可解释性方法处理的都是这些向量。

**残差流（Residual stream）**
- 直觉：贯穿整个 Transformer 的"公共黑板"，每层都往上写、也从上读。
- 严谨：Transformer 每层的输出会加回到共享向量流上。SAE/CLT 通常就在这个流（或 MLP 输出）上训练。

**特征（Feature）vs 神经元（Neuron）**
- 特征：激活空间里的一个**有语义的方向**，如"提到了中国首都"。
- 神经元：网络里最小的标量计算单元。**单个神经元往往"一词多义"（polysemantic），不等于一个特征**——这正是要用 SAE 的原因。

**多义性 / 叠加（Polysemanticity / Superposition）**
- 多义性：一个神经元同时对好几个无关概念兴奋。
- 叠加：当概念数超过维度数时，模型把多个特征"近似正交"地叠在低维空间里。这是难以解释的根本原因，也是 SAE 存在的原因。

### 10.3 SAE / CLT（方法一的地基）

**稀疏自编码器（Sparse Autoencoder, SAE）**
- 直觉：一个"自动翻译器"，把乱糟糟的激活向量翻译成"少数几个活跃特征"的稀疏组合，再重构回去。
- 严谨：encoder-decoder 网络，投影到高维稀疏空间（只有少数特征点亮），因稀疏+重构约束，学出的方向常对应可解释概念。

**转码器 / 跨层转码器（Transcoder / Cross-Layer Transcoder, CLT）**
- 直觉：SAE 解释"一个状态"，CLT 解释"状态**怎么变**"——专门拆解 MLP 这一层做的计算，且跨层。
- 严谨：Transcoder 把 MLP 的"输入→输出"函数本身拆成稀疏特征组合；Cross-Layer 指一个特征能同时向后面好几层贡献，可追踪特征跨层传播。
- 地位：**归因图就建立在 CLT 上**，是方法一的核心部件。

**GemmaScope / Neuronpedia**
- 别人已经训好的现成字典 + 可视化/标注网站，你不用自己训。

### 10.4 因果 / 回路（本项目主角）

**回路（Circuit）**
- 直觉：模型完成某任务时"真正干活"的那一小撮组件连成的图。
- 严谨：一组组件（attention head、MLP 神经元/特征）+ 它们之间的边，足以（且有必要）解释模型在任务上的行为。

**节点 / 边（Node / Edge）**
- 节点 = 组件（某个 attention head、某个特征）；边 = 组件间的因果/信息流关系。

**归因图（Attribution graph）**
- 直觉：一个 prompt 走完模型后，自动画出的"哪些组件影响了最终答案"的因果流程图。
- 严谨：用 CLT 换掉 MLP、冻结 attention/归一化使连接线性化，算出每个特征/节点对最终 logit 的**直接效应**，连成有向图，再按阈值剪枝。

**替换模型（Replacement model）**
- 把模型里"看不懂的 MLP"换成"看得懂的 CLT"，保留 attention 等结构，得到近似但可解释的副本，在其上做透明因果追踪。

**消融（Ablation）**
- 直觉："把这个零件抠掉/关掉，看结果变不变"，变了说明它重要。
- 严谨：把组件置零/替换成均值/随机值，看准确率/loss 变化。变化越大越关键。

**激活修补（Activation patching）**
- 直觉：在两个输入之间"打补丁"——把输入 A 某层某组件输出换成输入 B 的，看答案跟着谁走。
- 严谨：消融的精细版，能定位"到底是哪个组件、哪一层、哪个时刻决定了行为"。找回路的标准工具。

**因果中介分析（Causal mediation analysis）**
- 激活修补的统计学老家：研究"原因通过哪个中介变量影响结果"。mech interp 的 patching 本质就是它的神经版本。

**自修复 / 九头蛇效应（Self-repair / Hydra effect）**
- 直觉：你砍掉一个组件，别的组件会"顶上来"补偿，让结果看起来没变——于是你误以为这个组件不重要。
- 严谨：消融诱导的分布式补偿，会使消融**低估**某些组件的因果作用，是评估因果有效性时的关键陷阱（McGrath et al. 2023）。

### 10.5 可辨识性（本项目理论核心）

**可辨识性（Identifiability）**
- 直觉："同一个现象，可能存在好几个都能自圆其说的解释"——那到底哪个才是"真的"？
- 严谨：两层含义。① 统计/因果意义（Pearl）：从数据能否**唯一**确定背后机制。② 机械可解释性意义：同一任务可能存在多种等价或近似等价、都能通过因果检验的回路解读，因此"找到回路"≠"找到唯一正确的回路"。
- 类比：`12` 可以是 `3×4`，也可以是 `2×6`，甚至 `6+6`——只看结果是 12，分不清内部是哪套机制。
- 地位：**Proposal 5 的全部意义，就是把这个"抽象担忧"量化成具体数字。**

### 10.6 归因 / 评估方法

**归因（Attribution）**
- 回答"这个输出，各有多大程度该算在哪个输入的头上"。梯度归因、注意力可视化、归因图都是归因的不同流派。

**积分梯度（Integrated Gradients）**
- 沿"空输入→真输入"直线把梯度一路累加，得到每个分量的贡献；有公理化保证。方法三的代表。

**注意力流（Attention rollout）**
- 顺着注意力权重"一层层滚"，看信息最终流向哪里；把各层注意力矩阵连乘/加权，得到 token 间信息流粗略图。简单但常被批不够严格。

**直接效应 vs 间接效应（Direct / Indirect effect）**
- 直接效应：组件 A 直接作用于输出/组件 B（不经过中间件）。
- 间接效应：A 通过别的组件再影响 B。归因图与 edge patching 能分离二者，纯梯度归因很难。

### 10.7 任务 / 数据 / 度量

**IOI（Indirect Object Identification，间接宾语识别）**
- 直觉：语法题"Mary 给 John 一个苹果，____ 拿到了苹果"（答案 John）。
- 严谨：模型要做间接宾语识别，机制已被摸清（存在公认黄金回路），是可解释性社区**检验新方法的黄金任务**，也是本项目的参照真值。

**事实回忆（Fact recall）**
- 问模型一个事实（如"埃菲尔铁塔在哪"），看它从参数里回忆出来。比 IOI 更贴近真实、更新鲜的补充任务。

**黄金回路 / 参照真值（Golden circuit / Ground truth）**
- 已知的、被充分研究过的"正确答案机制"，用来客观衡量方法好坏，而不是靠"看着合理"。

**Jaccard 重叠（Jaccard overlap）**
- 两集合交集除以并集：`J(A,B)=|A∩B|/|A∪B|`。本项目用它量化两方法找到的回路有多像。

**秩相关（Spearman ρ / Kendall τ）**
- 不看重"绝对值"，只看"排序"是否一致。用来比较两种方法给组件的重要性**排序**是否一致。

**因果有效性（Causal validity）**
- 一个回路"真不真"的客观判据：删掉它之后行为变化多大。变化大 = 因果上真的关键 = 该方法更可信。

---

<a name="11-推荐时间线与可交付物"></a>
## 11. 推荐时间线与可交付物

| 阶段 | 时间 | 产出 |
|---|---|---|
| ① 环境搭建 + 复现 demo | 第 1 周 | 跑通 `circuit-tracer`、TransformerLens、IG 的自带 demo/notebook |
| ② 数据 + 单一方法跑通 | 第 2 周 | 在 IOI 上分别跑出三种方法的"回路候选" |
| ③ 统一框架 + 节点对齐 | 第 3 周 | 实现 Jaccard / 秩相关 / 消融评估脚本，对齐节点粒度 |
| ④ 完整实验 + 分析 | 第 4 周 | 一致性矩阵、因果有效性对比、黄金回路召回 |
| ⑤ 写报告 | 第 5 周 | 论文 / README / 图表 |

**最终可交付物**：
1. 一致性对比表（三方法两两 Jaccard + 秩相关）。
2. 因果有效性对比图（三方法 top-k 回路消融后的 accuracy drop）。
3. （可选）黄金回路召回报告（precision/recall）。
4. 一份分析报告，回答 RQ1–RQ3 并回应 identifiability 问题。

---

<a name="vector-meaning"></a>
## 12. 附录：为什么一个向量能"藏"一个意思

> 回答一个最常卡住的问题："向量就是一堆数字，凭什么说它藏着一个意思？是有一本大字典，每个意思都对应一个向量吗？这件事到底怎么被研究出来的？"

### 12.1 先回答："是不是有一本大字典？"

分两层，答案不一样：

- **词层面：真的有一本字典。** GPT 这类模型最开头就有一个 **embedding 表（嵌入矩阵）**，形状是 `词表大小 × 维度`，比如 5 万词 × 768 维。每一行就是一个词对应的向量。"法国" → 某一行 → 那 768 个数字。这本字典是**训练出来的**（一开始随机，后来从数据学出来），不是人编的。
- **概念层面：没有预先编好的字典，但可以"挖"出一本。** 像"法国""巴黎是法国首都"这种更细的概念，不是一行行写在表里的，而是**以"方向"的形式散布在中间层**，且很多概念挤在同一批维度里（"叠加"）。SAE 就是那个"从模型激活里把字典挖出来"的工具——挖出来的字典里，确实每个特征（≈一个概念）对应一个向量。

### 12.2 核心：向量本身不"是"意思，"位置/方向"才承载意思

向量就是一堆数字（如 768 个），单个数字没有意义；**意义来自它与其他向量的相对关系**——意思相近的词向量就近，意思远的就远。

**类比（颜色 / 经纬度）：**
- 任何颜色都能写成 `(红, 绿, 蓝)` 三个数字；"红色"不是某一个数字，而是方向 `(1, 0, 0)`。
- 一个词 = 768 个数字 = 768 维空间里的一个**点/箭头**；"法国"这个概念 = 这根空间里的一根特定**方向**。
- 一句话走到某层后的向量，往"法国方向"投影（点积）越大，就说明"法国"成分越多。

所以准确说法不是"第 3 个数字 = 法国"，而是"**768 维里有一根箭头指着'法国'**"。

### 12.3 这是怎么被研究出来的（一条证据链，按时间）

1. **词向量 word2vec（Mikolov et al., 2013）**：用"预测上下文"训练词向量，意外发现能做算术 `king − man + woman ≈ queen`。第一次证明：语义可以用向量的位置表示，且"方向"对应语义关系（"男→女"是一根方向）。
2. **情感神经元（Radford et al., OpenAI, 2017）**：在一个 LSTM 里发现一个神经元，其激活值几乎就等于句子的情感正负。第一次证明：单个神经元能"藏"一个具体意思。
3. **线性探针 Probing（Conneau et al. 2018; Tenney et al. 2019）**：不训练模型，只冻结中间层的向量，训一个线性分类器，看能否读出语法/情感/事实。读得出 → 证明这些信息以**线性方向**的形式藏在那层。这是"藏意思"最直接的证据。
4. **叠加理论（Elhage et al., *Toy Models of Superposition*, 2022）**：发现一个神经元常对好几个无关概念都兴奋（多义），并从理论上解释——当概念数 > 维度数，模型会把多个概念挤在"近似正交"的方向上。结论：概念 = 方向，不是 = 单独维度。
5. **SAE / 字典学习（Bricken et al. 2023; Cunningham et al. 2023; Templeton et al. 2024）**：训练稀疏自编码器，硬把激活向量分解成几千个特征，发现这些特征大多能对应人类能命名的概念。这就是"把字典挖出来"的实验证据。

### 12.4 一句话总结

这本"字典"不是人写的，是模型**从数据里自己学出来的**，而且学得很乱（一个方向混几个概念、几个方向叠在一起）。可解释性（尤其 SAE/CLT）做的事，就是把这本"乱字典"整理出来。所以：

- "向量藏意思" = 意思藏在**位置/方向**里，不藏在单个数字里。
- "每个意思对应一个向量" = 词层面有现成字典（embedding 表），概念层面则要靠 SAE 去"挖"出一本字典。

---

*本 README 由 `topics_proposal.md` 中的 Proposal 5 展开而成，重点补充了 identifiability 相关文献（§9 第③组）、三种方法的机制详解（§3）与专业名词解释（§10）。如需进一步展开成正式 proposal（研究问题→假设→实验设计→逐周计划），或对某个名词/某篇文献深入讲解，告诉我即可。*
