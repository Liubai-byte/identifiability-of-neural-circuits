# Method C 跨语言实验

本目录沿用项目现有跨语言实验的三条件框架和输出约定，但为 Method C 单独生成
严格配对的任务。代码和所有新产物都位于 Method C 自己的目录，不会覆盖原始任务或
Method A/B 的结果。

## 1. 生成 Method C 专用配对任务并预检

```bash
PYTHONPATH=src .venv/bin/python scripts/zh/method_c/00_build_paired_tasks.py \
  --config configs/crosslingual_ig.yaml

PYTHONPATH=src .venv/bin/python scripts/zh/method_c/00_precheck.py \
  --config configs/crosslingual_ig.yaml --check-tokenizer
```

原有 `artifacts/crosslingual/task_*_single.json` 不会被修改。之所以单独生成，是因为
旧文件的相同数字后缀并不保证 EN 与 ZH 使用相同人物组合，不能用于 paired bootstrap。

## 2. 小规模冒烟测试

```bash
PYTHONPATH=src .venv/bin/python scripts/zh/method_c/run_all.py \
  --config configs/crosslingual_ig.yaml \
  --tag smoke --limit 3 --n-steps 5
```

## 3. 正式运行

```bash
PYTHONPATH=src .venv/bin/python scripts/zh/method_c/run_all.py \
  --config configs/crosslingual_ig.yaml \
  --tag full
```

默认自动选择 CUDA、MPS 或 CPU；也可以显式追加 `--device cuda` / `--device mps`。

`01_run_ig.py` 每完成一个 prompt 就写入一个独立 JSON；中断后执行同一命令会
自动跳过已完成样本。正式 `scores_integrated_gradients.json` 只在所选样本全部完成后生成。

如果 IG 已经完成，只重新生成统计结果：

```bash
PYTHONPATH=src .venv/bin/python scripts/zh/method_c/run_all.py \
  --config configs/crosslingual_ig.yaml --tag full --skip-ig
```

## 输出

```text
artifacts/crosslingual/method_c/
├── manifest.json
├── tasks/
│   ├── task_{en,zh,zh_enname}_paired.json
│   ├── roles_{en,zh,zh_enname}_paired.json
│   └── pairing_source.json
├── runs/{en,zh,zh_enname}/{tag}/
│   ├── prompt_attributions/*.json
│   ├── prompt_attributions.jsonl
│   ├── scores_integrated_gradients.json
│   ├── prompt_semantic_attributions.csv
│   ├── semantic_scores.json
│   └── run_meta.json
├── comparisons/{tag}/
│   ├── comparison.json
│   ├── role_metrics.csv
│   ├── layer_band_metrics.csv
│   └── stability.json
└── figures/{tag}/
    ├── semantic_heatmaps.png
    ├── pairwise_scatter.png
    └── role_layer_curves.png
```
