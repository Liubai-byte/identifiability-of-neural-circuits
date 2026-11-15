# 在宽恒云上跑 2.5M CLT 的操作指南（方法 A）

> 目标：把这套 `attribution_graph`（circuit-tracer + Gemma 2 2B + 跨层 transcoder）搬到**宽恒云 AI 平台**，
> 用 **2.5M feature 的 CLT** 跑 A1–A5。以下步骤完全对照宽恒云网页端的实际菜单来写。

---

## 0. 先搞清楚硬指标（决定你申请多大的卡）

| 项 | 426k CLT | **2.5M CLT** |
|---|---|---|
| 权重下载体积 | 28.5 GB | **170.8 GB** |
| 加载峰值内存/显存（lazy 模式） | ~10 GB | **~30–35 GB** |
| 建议 GPU | 24GB 显存 | **≥80GB 显存（A100 80G / H100）** |
| 需要的持久存储 | 60 GB | **≥220 GB** |

**2.5M 一个 `W_dec_0` 文件就有 11.8GB**，所以选套餐时 GPU 显存必须 ≥40GB，最好 ≥80GB。
宽恒云「资源配置」选 GPU 套餐时，**挑显存最大的那档**；如果平台最大只有 24/40GB 的卡，就退回 426k（§5 不用改）。

---

## 1. 新建存储（放代码 + 权重缓存 + 结果，持久不丢）

1. 左侧菜单 → **存储管理** → **新建存储**，等状态变「正常」。
2. 点该存储的 **【管理】** 进入存储管理页。

> ⚠️ **2.5M 的 170GB 权重一定要下到挂载存储里**，别下到环境自带磁盘（可能只有几十 GB，而且环境一删就没了）。
> 后面第 6 步会设置 `HF_HOME` 指向挂载目录。

---

## 2. 新建开发环境（进去建环境、跑代码）

1. 菜单 → **开发环境** → **新建环境**。
2. 填写：
   - **名称**：随意（如 `attribution`）；**访问密码**：设一个。
   - **镜像**：优先找 `pytorch` 系列里 **Python 3.10 / 3.11** 的版本。
     > ⚠️ 手册示例默认是 `pytorch-gpu 1.13.1-cuda11.4-py38`（Python 3.8 + torch 1.13），**太老，装不了我们的依赖**。
     > 如果没有新镜像，就用老镜像进去，第 5 步自己装 miniconda + Python 3.11（命令已给）。
   - **资源配置**：选 GPU 单卡套餐里**显存最大**的；**节点数 1**。
   - **数据存储**：勾选第 1 步建的存储，**挂载目录**填一个短名（如 `demo`）。
3. 点 **【创建】**，等状态变 **【运行中】**。

---

## 3. 进入 Notebook 的终端

点 **【Mlab】** 进入 Notebook → 启动页点 **【Terminal】** 新建终端。

之后所有命令都在这个终端里敲。挂载目录的路径通常形如 `/home/xxx/demo`（以平台实际显示为准）。

---

## 4. 克隆仓库

```bash
cd /ai/experiment                  # 进挂载目录（换成你实际的挂载目录名）
git clone https://github.com/luzt742/11.git
cd 11
```

> 仓库是**私有**的，clone 要求登录时用你自己的 GitHub 账号。

---

## 5. 建 Python 3.11 环境（镜像太老时走这条）

如果镜像已经是 Python 3.11，跳过，直接用系统 python。否则装 miniconda：

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
bash miniconda.sh -b -p $HOME/miniconda
eval "$($HOME/miniconda/bin/conda shell.bash hook)"
conda create -n a1 python=3.11 -y
conda activate a1
```

装依赖（`requirements.lock` 已把 torch/transformers/transformer-lens/nnsight 钉死）：

```bash
pip install --upgrade pip
pip install -r requirements.lock
```

> `requirements.lock` 里的 `circuit-tracer @ git+...@255d989` 会从 GitHub 装，别删。
> 如果 `pip install torch` 报 CUDA 版本不匹配，改成装对应平台的 torch（问平台客服 CUDA 版本），
> 或 `pip install torch --index-url https://download.pytorch.org/whl/cu121`。

验证：

```bash
python -c "import circuit_tracer, transformer_lens, torch; print('ok', torch.__version__, torch.cuda.is_available())"
# 最后一项必须是 True
```

---

## 6. 把权重缓存指到挂载存储 + 登录 HF

```bash
export HF_HOME=$PWD/../hf_cache        # 权重缓存放挂载存储，别放环境盘
mkdir -p $HF_HOME

huggingface-cli login                   # 粘贴你的 hf_xxx token
# 或：export HF_TOKEN="hf_你的token"
```

> 2.5M 的 170GB 会下到 `hf_cache`，这个目录在挂载存储里，环境重启/删除都不会丢。

---

## 7. 把脚本从 426k 切到 2.5M

```bash
sed -i 's/mntss\/clt-gemma-2-2b-426k/mntss\/clt-gemma-2-2b-2.5M/' scripts/a2_fidelity.py scripts/a3_single.py scripts/a5_batch.py
grep -n "CLT = " scripts/*.py      # 应全部是 mntss/clt-gemma-2-2b-2.5M
```

（如果你选的是 426k 套餐，跳过这步。）

---

## 8. 跑 A1–A5（按顺序，先小步验证）

```bash
python scripts/a1_transcoders.py --out_dir artifacts --seed 0
python scripts/a1_2_experiment.py --out_dir artifacts --seed 0 --layer 5
python scripts/a2_fidelity.py --out_dir artifacts --seed 0 --n_samples 3
python scripts/a3_single.py --out_dir artifacts --seed 0 --max_feature_nodes 100
python scripts/a4_long.py --graph_json artifacts/A3_graph_ioi_0001.json --example_id ioi_0001
python scripts/a5_batch.py --out_dir artifacts --seed 0 --n_samples 6 --max_feature_nodes 100
```

产物都在 `artifacts/`、`reports/` 下，可以直接在 Notebook 的文件管理器里下载。

---

## 9. 长时间跑批用「训练任务」（不用一直开着 Notebook）

开发环境（Notebook）关了就停。跑全量 10–200 条这种长任务，用**训练任务**：

1. 菜单 → **训练任务** → **新建任务**。
2. **启动文件**填一个脚本，例如 `run_a5.sh`：
   ```bash
   #!/bin/bash
   cd /home/xxx/demo/11   # 换成你的挂载路径
   eval "$($HOME/miniconda/bin/conda shell.bash hook)"
   conda activate a1
   export HF_HOME=/home/xxx/demo/hf_cache
   python scripts/a5_batch.py --out_dir artifacts --seed 0 --n_samples 10 --max_feature_nodes 200
   ```
3. 镜像/存储/资源配置同开发环境；**模型输出位置**填 `artifacts`。
4. 创建后状态变「训练中」，点 **【详情】** 看日志。

---

## 10. 常见坑

| 现象 | 原因 | 解法 |
|---|---|---|
| `GatedRepoError` | 没接受 gemma license 或没登录 | 去 HF 点 Accept + 重跑 `huggingface-cli login` |
| 环境盘 `No space left` | 170GB 权重下到环境自带盘了 | 设 `HF_HOME` 到挂载存储（第 6 步） |
| `CUDA out of memory` | 卡显存不够 2.5M | 换 ≥80GB 卡；或退回 426k |
| `import torch` 报 CUDA 版本错 | torch 与平台 CUDA 不匹配 | 装对应 CUDA 的 torch（第 5 步） |
| 镜像 Python 3.8 装不上依赖 | 平台默认镜像太老 | 第 5 步装 miniconda + Python 3.11 |

---

## 11. 交接给 D（评估方）

方法 A 最终交付 `scores.json`（见仓库 `1903_project-main/CONTRACT.md`）：
归因图长表（`A4_long_*.csv`）→ 聚合到 `(layer, token_position)` → 取绝对值 → 写成 `scores_attribution_graph.json`，
用 `python scripts/validate_scores.py scores.json task.json` 自检通过后再交。
