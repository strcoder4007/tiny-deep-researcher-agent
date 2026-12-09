#!/usr/bin/env bash
set -euo pipefail

PORT="${LLM_PORT:-8080}"

# Load .env exactly the way the agent does (python-dotenv), so LLM_BACKEND and
# LLM_MODEL cannot drift between the server and the client that talks to it.
if [ -f .env ] && [ -x .venv/bin/python ]; then
  eval "$(.venv/bin/python - <<'PY'
import shlex

try:
    from dotenv import dotenv_values
except Exception:
    raise SystemExit(0)

for key, value in dotenv_values(".env").items():
    if value is not None:
        print(f"export {key}={shlex.quote(value)}")
PY
)"
  PORT="${LLM_PORT:-${PORT}}"
fi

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
  llamacpp)
    # llama.cpp serves GGUF files directly; vLLM 0.35 has no GGUF loader.
    MODEL="${LLM_MODEL:-$HOME/.local/models/Qwen3.5-9B-Q4_K_M.gguf}"
    CTX="${LLM_MAX_MODEL_LEN:-32768}"
    NGL="${LLAMACPP_GPU_LAYERS:-99}"
    LLAMA_ROOT="${LLAMACPP_HOME:-$HOME/.local/llama.cpp}"

    SERVER_BIN="$(command -v llama-server || true)"
    if [ -z "${SERVER_BIN}" ]; then
      # Newest extracted release under LLAMACPP_HOME, e.g. llama-b13099/.
      SERVER_BIN="$(ls -d "${LLAMA_ROOT}"/llama-*/llama-server 2>/dev/null | sort -V | tail -1 || true)"
    fi
    if [ -z "${SERVER_BIN}" ] || [ ! -x "${SERVER_BIN}" ]; then
      echo "llama-server not found (looked on PATH and in ${LLAMA_ROOT}/llama-*/)." >&2
      echo "Install a llama.cpp build, or set LLAMACPP_HOME to its directory." >&2
      exit 1
    fi

    # Prebuilt CUDA builds need their own libcudart/libcublas: either shipped
    # next to the binaries or in the matching cudart-* directory.
    SERVER_DIR="$(dirname "${SERVER_BIN}")"
    export LD_LIBRARY_PATH="${SERVER_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    for d in "${LLAMA_ROOT}"/cudart-*; do
      if [ -d "$d" ]; then
        export LD_LIBRARY_PATH="$d:$LD_LIBRARY_PATH"
      fi
    done

    # A local .gguf is loaded with -m; anything else is treated as an HF repo
    # id and pulled by llama-server with -hf.
    if [ -f "${MODEL}" ] || [[ "${MODEL}" == *.gguf ]]; then
      MODEL_ARGS=(-m "${MODEL}")
    else
      MODEL_ARGS=(-hf "${MODEL}")
    fi

    echo "Starting llama-server for ${MODEL} on port ${PORT}..."
    echo "(serving as '${MODEL}' — no --alias, so the agent's LLM_MODEL matches)"
    # --reasoning on is always set: this is a reasoning model and its answers
    # are better with the trace enabled. llama.cpp puts the thinking in
    # reasoning_content and the answer/tool call in content, so the agent still
    # parses content normally; ReasoningChatOpenAI re-attaches the trace for
    # display. Reasoning counts against LLM_MAX_TOKENS, hence the higher cap.
    exec "${SERVER_BIN}" \
      "${MODEL_ARGS[@]}" \
      --host 127.0.0.1 \
      --port "${PORT}" \
      -c "${CTX}" \
      -ngl "${NGL}" \
      --reasoning on
    ;;
  *)
    echo "Unknown LLM_BACKEND '${LLM_BACKEND}' (use mlx, vllm or llamacpp)" >&2
    exit 1
    ;;
esac
