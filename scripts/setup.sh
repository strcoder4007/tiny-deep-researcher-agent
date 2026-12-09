#!/usr/bin/env bash
set -euo pipefail

# Load .env exactly the way the agent does, so setup.sh and serve.sh agree on
# LLM_BACKEND instead of guessing while the agent reads a different value.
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
fi

# Same rule as research_agent/config.py: MLX on Apple Silicon, vLLM elsewhere.
if [ -z "${LLM_BACKEND:-}" ]; then
  if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
    LLM_BACKEND=mlx
  else
    LLM_BACKEND=vllm
  fi
fi

# The README tells users to run `bash scripts/setup.sh` without activating
# anything, so use the venv interpreter explicitly.  A bare `pip` on Debian/
# Ubuntu is the system pip, which refuses to install ("externally-managed-
# environment", PEP 668) and would fail every retry.
PY="${PYTHON:-.venv/bin/python}"
if [ ! -x "${PY}" ]; then
  # `python` is not guaranteed on PATH (Debian/Ubuntu ship python3).
  BASE_PY="$(command -v python || command -v python3 || true)"
  if [ -z "${BASE_PY}" ]; then
    echo "No python interpreter found (need python or python3)" >&2
    exit 1
  fi
  echo "Creating virtualenv in .venv ..."
  "${BASE_PY}" -m venv .venv
  PY=.venv/bin/python
fi

# pip cannot resume a partial download, and --retries only covers connection
# setup: a TLS drop in the middle of a 400 MB wheel (SSL: RECORD_LAYER_FAILURE)
# aborts the whole install.  Finished wheels stay in pip's cache, so retrying
# the same command makes progress on each attempt.  uv is preferred where
# available: it retries stream errors and downloads in parallel.
PIP_FLAGS=(--retries 10 --timeout 120)
PIP_ATTEMPTS="${PIP_ATTEMPTS:-5}"

pip_retry() {
  local py_bin="$1"; shift
  local attempt
  for attempt in $(seq 1 "${PIP_ATTEMPTS}"); do
    if "${py_bin}" -m pip install "${PIP_FLAGS[@]}" "$@"; then
      return 0
    fi
    echo "pip attempt ${attempt} failed; retrying (cached wheels are reused)" >&2
    sleep 5
  done
  echo "pip install failed after ${PIP_ATTEMPTS} attempts: $*" >&2
  return 1
}

echo "=== Installing agent dependencies ==="
if [ "${LLM_BACKEND}" = "mlx" ]; then
  # macOS wheels have no CUDA dependencies, so nothing to pre-pin.
  pip_retry "${PY}" -r requirements.txt
else
  # This env only runs the MiniLM embedder on CPU; vLLM installs its own CUDA
  # torch into .venv-vllm below.  Pre-installing the CPU wheel stops pip from
  # pulling ~4 GB of nvidia-* wheels that the agent env never uses.
  pip_retry "${PY}" torch --index-url https://download.pytorch.org/whl/cpu
  pip_retry "${PY}" -r requirements.txt
fi

echo ""
if [ "${LLM_BACKEND}" = "mlx" ]; then
  echo "=== Ensuring mlx-lm is up to date ==="
  echo "The model requires mlx-lm >= 0.31 (qwen3_5 architecture)."
  "${PY}" -m pip install --upgrade mlx-lm
elif [ "${LLM_BACKEND}" = "llamacpp" ]; then
  echo "=== llama.cpp backend: no Python server to install ==="
  LLAMA_ROOT="${LLAMACPP_HOME:-$HOME/.local/llama.cpp}"
  if command -v llama-server >/dev/null 2>&1; then
    echo "Found llama-server on PATH: $(command -v llama-server)"
  elif ls -d "${LLAMA_ROOT}"/llama-*/llama-server >/dev/null 2>&1; then
    echo "Found llama-server in ${LLAMA_ROOT}"
  else
    echo "warning: llama-server not found on PATH or in ${LLAMA_ROOT}" >&2
    echo "  Download a prebuilt release from https://github.com/ggml-org/llama.cpp/releases" >&2
    echo "  (the 'llama-*-bin-ubuntu-cuda-*.tar.gz' plus matching 'cudart-*' archive on" >&2
    echo "  NVIDIA), extract it under ${LLAMA_ROOT}, then run scripts/serve.sh." >&2
  fi
  echo "Model: ${LLM_MODEL:-~/.local/models/Qwen3.5-9B-Q4_K_M.gguf}"
else
  echo "=== Installing vLLM in its own env (.venv-vllm) ==="
  echo "vLLM pins its own torch build, so it must not share the agent env."
  UV_BIN=""
  if command -v uv >/dev/null 2>&1; then
    UV_BIN="uv"
  elif [ -x .venv/bin/uv ]; then
    UV_BIN=".venv/bin/uv"
  fi

  if [ ! -d .venv-vllm ]; then
    if [ -n "${UV_BIN}" ]; then
      "${UV_BIN}" venv .venv-vllm
    else
      python -m venv .venv-vllm
      .venv-vllm/bin/python -m pip install --upgrade pip
    fi
  fi

  if [ -n "${UV_BIN}" ]; then
    for attempt in $(seq 1 "${PIP_ATTEMPTS}"); do
      if "${UV_BIN}" pip install --python .venv-vllm/bin/python \
        vllm vllm-bnb-plugin bitsandbytes --torch-backend=auto; then
        break
      fi
      echo "uv attempt ${attempt} failed; retrying" >&2
      sleep 5
    done
  else
    pip_retry .venv-vllm/bin/python vllm vllm-bnb-plugin bitsandbytes
  fi

  .venv-vllm/bin/vllm download-kernels ||
    echo "warning: download-kernels failed; vLLM will compile kernels at startup"
  echo "NVIDIA driver must be >= 580 for current vLLM (>= 570 with vLLM 0.32.0)."
fi

echo ""
echo "=== Verifying agent dependencies ==="
"${PY}" - <<'PY'
import importlib

mods = [
    "langchain", "langchain_text_splitters", "langchain_chroma",
    "langchain_openai", "langchain_huggingface", "chromadb",
    "sentence_transformers", "numpy", "ddgs", "trafilatura",
    "pypdf", "pydantic", "langsmith", "dotenv",
]
failed = []
for m in mods:
    try:
        importlib.import_module(m)
        print(f"  ok    {m}")
    except Exception as exc:  # noqa: BLE001 - report, do not abort the report
        failed.append(m)
        print(f"  FAIL  {m}: {exc}")

# The embedder is the only heavyweight piece; load it for real.
try:
    from langchain_huggingface import HuggingFaceEmbeddings

    emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vec = emb.embed_query("smoke test")
    print(f"  ok    embeddings ({len(vec)} dims)")
except Exception as exc:  # noqa: BLE001
    failed.append("embeddings")
    print(f"  FAIL  embeddings: {exc}")

if failed:
    raise SystemExit(f"\n{len(failed)} dependency check(s) failed: {', '.join(failed)}")
print("\nAll agent dependencies import and work.")
PY

if [ "${LLM_BACKEND}" = "vllm" ]; then
  echo ""
  echo "=== Verifying vLLM ==="
  .venv-vllm/bin/python - <<'PY'
import torch
import vllm

print(f"  ok    vllm {vllm.__version__}")
print(f"  ok    torch {torch.__version__} (cuda available: {torch.cuda.is_available()})")
if torch.cuda.is_available():
    print(f"  ok    gpu {torch.cuda.get_device_name(0)}")
else:
    raise SystemExit("CUDA is not visible to torch inside .venv-vllm")
PY
fi

echo ""
echo "=== Setup complete ==="
echo "Start the LLM server:  bash scripts/serve.sh"
echo "Run the agent:         .venv/bin/python -m research_agent"
