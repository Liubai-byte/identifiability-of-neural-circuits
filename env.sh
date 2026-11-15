# AIE1903 实验环境一键恢复：用法  source env.sh
cd "$(dirname "${BASH_SOURCE[0]}")"

# 虚拟环境
source .venv/bin/activate

# HuggingFace 缓存与镜像（CLT 426K 在 /ai/1903/hf_cache）
export HF_HOME=/ai/1903/hf_cache
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1

# 模型软链接丢失时自动重建
if [ ! -e models/gemma-2-2b/config.json ]; then
    SNAP=$(ls -d /ai/1903/hf_cache/hub/models--google--gemma-2-2b/snapshots/*/ 2>/dev/null | head -1)
    if [ -n "$SNAP" ]; then
        mkdir -p models
        ln -sfn "$SNAP" models/gemma-2-2b
        echo "已重建 models/gemma-2-2b -> $SNAP"
    else
        echo "警告：找不到 gemma-2-2b 缓存"
    fi
fi

echo "环境就绪：$(python -V)，cwd=$(pwd)"
