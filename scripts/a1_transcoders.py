"""A1：枚举可用的预训练 transcoder，判定 per-layer vs CLT，核对层覆盖/对齐。

只读公开的 config.yaml 与文件列表（不下载权重、不加载模型）。加载模型做 A1.2
实测需要 HF token + 5GB 下载，见后续步骤。

用法:
    python scripts/a1_transcoders.py --out_dir artifacts --seed 0

产物:
    artifacts/A1_transcoders.json   机器可读的枚举结果
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml
from huggingface_hub import HfApi, hf_hub_download

# 候选 transcoder 源（Gemma 2 2B）
CANDIDATES = [
    "google/gemma-scope-2b-pt-transcoders",  # GemmaScope 原始 PLT（google 官方）
    "mntss/gemma-scope-transcoders",         # circuit-tracer 兼容 PLT
    "mwhanna/gemma-scope-transcoders",       # circuit-tracer 里 "gemma" 的 legacy 别名
    "mntss/clt-gemma-2-2b-426k",             # CLT（跨层）426K feature
    "mntss/clt-gemma-2-2b-2.5M",             # CLT（跨层）2.5M feature
]


def parse_layer_indices(files: list[str]) -> list[int]:
    """从文件名里抽出 layer 索引（layer_N 或 W_enc_N / W_dec_N）。"""
    idx: set[int] = set()
    for f in files:
        m = re.search(r"(?:layer_|W_enc_|W_dec_)(\d+)", f)
        if m:
            idx.add(int(m.group(1)))
    return sorted(idx)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="artifacts")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    results: list[dict] = []

    for repo in CANDIDATES:
        entry: dict = {"repo_id": repo, "status": "ok"}
        try:
            info = api.model_info(repo)
            entry["gated"] = bool(info.gated)
            entry["sha"] = info.sha
            files = [s.rfilename for s in info.siblings]
            entry["n_files"] = len(files)
            st_files = [f for f in files if f.endswith(".safetensors")]
            entry["n_safetensors"] = len(st_files)
            entry["safetensor_files_sample"] = st_files[:6]
            entry["layer_indices"] = parse_layer_indices(st_files)
            # 读 circuit-tracer 风格的 config.yaml（若存在）
            try:
                cfg_path = hf_hub_download(repo_id=repo, filename="config.yaml")
                cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
                entry["config"] = cfg
                for k in ("model_kind", "model_name", "feature_input_hook",
                          "feature_output_hook", "activation", "k", "d_model",
                          "n_layers", "n_features"):
                    if k in cfg:
                        entry[k] = cfg[k]
            except Exception as e:  # noqa: BLE001
                entry["config_error"] = f"{type(e).__name__}: {e}"
        except Exception as e:  # noqa: BLE001
            entry["status"] = "error"
            entry["error"] = f"{type(e).__name__}: {e}"
        results.append(entry)

    out_path = out_dir / "A1_transcoders.json"
    out_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # 控制台摘要
    print(f"写入 {out_path}\n")
    for e in results:
        if e["status"] != "ok":
            print(f"[{e['repo_id']}]  ERROR: {e.get('error')}")
            continue
        kind = e.get("model_kind", e.get("config_error", "(无 config.yaml)"))
        layers = e.get("layer_indices", [])
        cover = "连续 0..%d" % max(layers) if layers and layers == list(range(min(layers), max(layers) + 1)) else str(layers)
        print(f"[{e['repo_id']}]")
        print(f"    gated={e['gated']}  model_kind={kind}  n_safetensors={e['n_safetensors']}")
        print(f"    layers={cover}")
        print(f"    in_hook={e.get('feature_input_hook')}  out_hook={e.get('feature_output_hook')}")


if __name__ == "__main__":
    main()
