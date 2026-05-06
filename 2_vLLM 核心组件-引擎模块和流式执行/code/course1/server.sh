#!/usr/bin/env bash
# 启动 vLLM OpenAI 兼容服务，方便用 curl 触发断点调试
#
# 使用方法：
#   bash code/course1/server.sh
#
# 改动点：
#   - MODEL    指向你本地下载好的模型目录
#   - PORT     调试时使用的端口
#   - GPU_IDS  允许使用的 GPU 编号

set -euo pipefail

MODEL=${MODEL:-"Qwen/Qwen3-1.7B"}
PORT=${PORT:-13311}
GPU_IDS=${GPU_IDS:-"0"}

export CUDA_VISIBLE_DEVICES="$GPU_IDS"

vllm serve "$MODEL" \
    --port "$PORT" \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 4096 \
    --dtype bfloat16
