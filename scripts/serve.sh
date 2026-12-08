#!/usr/bin/env bash
set -euo pipefail

PORT="${LLM_PORT:-8080}"

# Same rule as research_agent/config.py: MLX on Apple Silicon, vLLM elsewhere.
if [ -z "${LLM_BACKEND:-}" ]; then
  if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
    LLM_BACKEND=mlx
  else
    LLM_BACKEND=vllm
  fi
fi

case "${LLM_BACKEND}" in
  mlx)
    MODEL="${LLM_MODEL:-Jackrong/MLX-Qwen3.5-9B-DeepSeek-V4-Flash-4bit}"
    echo "Starting mlx_lm.server for ${MODEL} on port ${PORT}..."
    echo "(first run downloads the model, ~5 GB)"
    exec mlx_lm.server \
      --model "${MODEL}" \
      --port "${PORT}"
    ;;
  vllm)
    MODEL="${LLM_MODEL:-Jackrong/Qwen3.5-9B-DeepSeek-V4-Flash}"
    QUANTIZATION="${LLM_QUANTIZATION:-bitsandbytes}"
    MAX_LEN="${LLM_MAX_MODEL_LEN:-32768}"
    VLLM_BIN="vllm"
    [ -x .venv-vllm/bin/vllm ] && VLLM_BIN=".venv-vllm/bin/vllm"
    echo "Starting vLLM for ${MODEL} on port ${PORT}..."
    echo "(first run downloads ~19 GB of BF16 weights; the 4-bit load keeps them under 16 GB VRAM)"
    exec "${VLLM_BIN}" serve "${MODEL}" \
      --host 127.0.0.1 \
      --port "${PORT}" \
      --quantization "${QUANTIZATION}" \
      --max-model-len "${MAX_LEN}"
    ;;
  *)
    echo "Unknown LLM_BACKEND '${LLM_BACKEND}' (use mlx or vllm)" >&2
    exit 1
    ;;
esac
