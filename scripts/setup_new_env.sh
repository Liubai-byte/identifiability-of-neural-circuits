#!/bin/bash
# 宽恒云新账号环境一键 setup（方法 A，Gemma 2 2B + CLT）
# 用法：
#   1) clone 代码（git clone https://github.com/luzt742/11.git && cd 11）
#   2) 把 circuit_tracer-0.5.3-py3-none-any.whl 上传到当前目录
#   3) bash scripts/setup_new_env.sh
set -e

echo "=== 1/3 建 venv + 装依赖（跳过 circuit-tracer 的 git 行）==="
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
grep -v 'circuit-tracer' requirements.lock > reqs_no_ct.txt
pip install -r reqs_no_ct.txt --ignore-installed PyYAML || true

echo "=== 2/3 修 torchvision 冲突 + 装 circuit-tracer wheel ==="
pip uninstall torchvision -y 2>/dev/null || true
pip install torchvision
pip install ./circuit_tracer-0.5.3-py3-none-any.whl

echo "=== 3/3 HF 镜像 + 缓存目录 ==="
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HOME=/ai/experiment/hf_cache   # ← 改成你的挂载存储路径
mkdir -p "$HF_HOME"

echo ""
echo "=== 验证 ==="
python -c "import circuit_tracer, transformer_lens, torch; print('ok', torch.__version__, torch.cuda.is_available())"

echo ""
echo "=== 后续手动做两件事 ==="
echo "1) 登录 HF：  hf auth login   （粘 token）"
echo "2) 把下面三行写进 ~/.bashrc 持久化（下次不用重设）："
echo "   export HF_ENDPOINT=https://hf-mirror.com"
echo "   export HF_HUB_DISABLE_XET=1"
echo "   export HF_HOME=/ai/experiment/hf_cache"
echo ""
echo "setup 完成。之后跑脚本记得显式加 --clt mntss/clt-gemma-2-2b-2.5M"
