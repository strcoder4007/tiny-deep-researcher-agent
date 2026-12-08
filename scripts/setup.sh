#!/usr/bin/env bash
set -euo pipefail

# Same rule as research_agent/config.py: MLX on Apple Silicon, vLLM elsewhere.
if [ -z "${LLM_BACKEND:-}" ]; then
  if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
    LLM_BACKEND=mlx
  else
    LLM_BACKEND=vllm
  fi
fi

echo "=== Installing agent dependencies ==="
pip install -r requirements.txt

echo ""
if [ "${LLM_BACKEND}" = "mlx" ]; then
  echo "=== Ensuring mlx-lm is up to date ==="
  echo "The model requires mlx-lm >= 0.31 (qwen3_5 architecture)."
  pip install --upgrade mlx-lm
else
  echo "=== Installing vLLM in its own env (.venv-vllm) ==="
  echo "vLLM pins its own torch build, so it must not share the agent env."
  if command -v uv >/dev/null 2>&1; then
    uv venv .venv-vllm
    uv pip install --python .venv-vllm/bin/python \
      vllm vllm-bnb-plugin bitsandbytes --torch-backend=auto
  else
    python -m venv .venv-vllm
    .venv-vllm/bin/pip install --upgrade pip
    .venv-vllm/bin/pip install vllm vllm-bnb-plugin bitsandbytes
  fi
  .venv-vllm/bin/vllm download-kernels ||
    echo "warning: download-kernels failed; vLLM will compile kernels at startup"
  echo "NVIDIA driver must be >= 580 for current vLLM (>= 570 with vLLM 0.32.0)."
fi

echo ""
echo "=== Setup complete ==="
echo "Start the LLM server:  bash scripts/serve.sh"
echo "Run the agent:         python -m research_agent"
