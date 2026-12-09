# Tiny Deep Researcher

![Tiny Deep Researcher](tiny-deep-researcher.png)

![Agent](agent.png)

General-purpose local agent with a **decorated tool registry** and a custom,
lightweight tool-calling loop (no LangGraph). The model answers questions by
calling tools — web search, page fetch, long-term memory — one JSON tool call
per turn, until it produces a final answer.

The LLM runs locally behind an **OpenAI-compatible server**: `mlx_lm.server`
on Apple Silicon, **vLLM** on Linux + NVIDIA, or **llama.cpp** (`llama-server`)
for a GGUF file. Reasoning is always on: the thinking trace stays separate from
the answer/tool call and is printed in dim text each step. Embeddings run
**in-process** via HuggingFace sentence-transformers. No cloud APIs, no Ollama.

## Prerequisites

**Apple Silicon (MLX)**

- **Apple Silicon Mac** (M1/M2/M3/M4/M5) with ~16 GB unified memory
- **Python 3.10+**
- **`mlx-lm >= 0.31`** (older releases don't support the `qwen3_5` architecture)

**Linux + NVIDIA GPU (vLLM)**

- **Linux** (native Windows is not supported; WSL2 works), **Python 3.11–3.14** for the server
- **NVIDIA GPU with compute capability ≥ 7.5** (T4, RTX 20xx and newer), 16 GB VRAM for the default 4-bit load
- **NVIDIA driver ≥ 580** for current vLLM (CUDA 13 wheels); ≥ 570 if you pin vLLM 0.32.0, the last CUDA 12.9 build. No host CUDA toolkit needed — the wheel ships its own runtime
- vLLM installs into its **own** env (`.venv-vllm`): it pins an exact torch build and would fight sentence-transformers in the agent env

**Linux + NVIDIA GPU (llama.cpp / GGUF)**

- **Linux or macOS**, any GPU (or CPU) — llama.cpp runs wherever it compiles
- A **`llama-server` binary**: either on `PATH`, or an extracted release under
  `$LLAMACPP_HOME` (default `~/.local/llama.cpp/llama-*/`)
- A **GGUF model** at `LLM_MODEL` (default
  `~/.local/models/Qwen3.5-9B-Q4_K_M.gguf`), or an HF repo id that
  `llama-server -hf` can pull
- Use this backend when vLLM cannot load the model (e.g. a GGUF-only
  conversion) or when you want the simplest single-binary server

## Quick Start

```bash
# 1. Install everything (agent deps + the right LLM server for this machine)
bash scripts/setup.sh

# 2. Start the LLM server (first run downloads the model)
bash scripts/serve.sh

# 3. In another terminal, run the agent
.venv/bin/python -m research_agent
```

`setup.sh` and `serve.sh` pick the backend the same way `config.py` does:
`mlx` on macOS arm64, `vllm` everywhere else. Override with
`LLM_BACKEND=mlx|vllm|llamacpp`.

What each server runs:

| Backend | Model | Notes |
|---|---|---|
| `mlx` | `Jackrong/MLX-Qwen3.5-9B-DeepSeek-V4-Flash-4bit` | ~5 GB, MLX-only format |
| `vllm` | `Jackrong/Qwen3.5-9B-DeepSeek-V4-Flash` | ~19 GB of BF16 weights, loaded 4-bit (`--quantization bitsandbytes`) to fit 16 GB, `--max-model-len 32768` |
| `llamacpp` | `Qwen3.5-9B-Q4_K_M.gguf` (path in `LLM_MODEL`) | single binary, `-c 32768`, GPU offload via `-ngl`, **always** `--reasoning on` |

> **Note:** the server binds the port immediately and loads the weights lazily
> on the first request — silence after "Download complete" means it's ready,
> not stuck. The first generation request pays the model-load cost.

## Run

```bash
# Interactive REPL (type or pick a query); per-step tool calls are printed
python -m research_agent
```

Reasoning is always on. The server streams the model's thinking separately from
the answer, and `llm.chat()` prints it in dim text under `[reasoning]` before
the tool call or final answer. The trace never enters the message history.
Because thinking and the answer share `LLM_MAX_TOKENS`, the default cap is 4096.

## Architecture

A custom tool-calling loop (`agent.py: run()`), no agent framework:

```
user query
   │
   ▼
┌──────────────────────── agent.run() ─────────────────────────┐
│                                                              │
│   messages = [system prompt (tool catalog), user query]      │
│                    │                                         │
│                    ▼                                         │
│              ┌──────────┐   plain text                       │
│      ┌─────► │ llm.chat │ ──────────────►  FINAL ANSWER      │
│      │       └────┬─────┘                                    │
│      │            │  {"tool": "<name>", "args": {...}}       │
│      │            ▼                                          │
│      │     TOOL_REGISTRY[name](**args)                       │
│      │       web_search · fetch_page · recall_memory ·       │
│      │       remember · final_answer (ends the loop)         │
│      │            │                                          │
│      └────────────┘  tool result appended to messages        │
│                                                              │
│   loop capped at MAX_AGENT_STEPS (default 6)                 │
└──────────────────────────────────────────────────────────────┘
                    │
                    ▼
   external world: DuckDuckGo · trafilatura · Chroma
   LLM: mlx_lm.server / vLLM / llama.cpp (OpenAI-compatible /v1, localhost:8080)
```

- **Tool registry** (`research_agent/tools/`) — decorating a function with
  `@tool` in any `tools/*.py` module is the only wiring needed; submodules
  are auto-discovered on package import. Built-in tools: `web_search`,
  `web_search_batch`, `fetch_page`, `fetch_pages`, `recall_memory`,
  `remember`, `final_answer`.
- **tools/base.py** — the original factories + helpers (`build_tools`,
  `run_ddg_search`, `fetch_url`, `_extract_json_object`, `count_tokens`, …),
  re-exported from `research_agent.tools`.
- **llm.py** — builds the system prompt from the tool catalog and parses the
  single-JSON tool call (`_extract_json_object` tolerates code fences).
- **Bad args / unknown tools** are caught and fed back to the model as the
  tool result; empty model output gets one nudge retry.
- **Topic routing** (`research_agent/sources.py` + `data/topic_sources.json`) —
  the query is matched against topic keywords, and the matching domains are
  named in the system prompt and fetched first. Adding a topic is a data edit.
- **Page-level retrieval** (`research_agent/retrieve.py`) — auto-fetched pages
  are chunked and embedded, and only the `RETRIEVE_TOP_K` passages closest to
  the query go into the prompt. Full page text stays in `steps`.
- **Code sandbox** (`research_agent/tools/code_sandbox.py`) — off by default.
  `SANDBOX_ENABLED=1` adds a `run_python` tool that runs snippets with no
  network and writes confined to a temp dir. It refuses to run when no
  isolation wrapper (`sandbox-exec` on macOS, `unshare` on Linux) is available.

## Tech Stack

| Layer | Technology |
|---|---|
| Agent loop | Custom tool-calling loop (`agent.py`), no framework |
| Tool registry | `@tool` decorator + auto-discovery (`research_agent/tools/`) |
| LLM | `Jackrong/MLX-Qwen3.5-9B-DeepSeek-V4-Flash-4bit` (MLX), `Jackrong/Qwen3.5-9B-DeepSeek-V4-Flash` (vLLM, 4-bit load), or a `.gguf` (llama.cpp) |
| LLM server | `mlx_lm.server` on Apple Silicon, `vllm serve` on Linux + NVIDIA, `llama-server` for GGUF — all OpenAI-compatible |
| LLM client | `ReasoningChatOpenAI` (a `ChatOpenAI` subclass that keeps `reasoning_content`) pointed at the local server |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` in-process via `langchain_huggingface` (384d) |
| Vector DB | Chroma (persisted to `./advanced_memory/`) |
| Search | DuckDuckGo (`ddgs`) |
| Fetch | `trafilatura` (clean markdown, tables) + `pypdf` for PDFs |
| Tracing | LangSmith (optional) |

## Configuration

Edit `.env` directly. Key settings:

```bash
# LLM (OpenAI-compatible server)
# Leave LLM_MODEL unset to auto-pick per backend; pin it to override.
# LLM_MODEL=Jackrong/Qwen3.5-9B-DeepSeek-V4-Flash
LLM_BACKEND=mlx               # mlx | vllm | llamacpp; auto-detected when unset
LLM_MODEL=...                 # defaults per backend; for llamacpp it is the .gguf path
LLM_BASE_URL=http://localhost:8080/v1
LLM_API_KEY=not-needed
LLM_TIMEOUT=180               # seconds; LLM request timeout
LLM_MAX_TOKENS=4096           # completion cap; reasoning + answer share it
LLM_TEMPERATURE=0.25

# vLLM only (read by scripts/serve.sh)
LLM_QUANTIZATION=bitsandbytes # 4-bit load; use awq/fp8 with a matching checkpoint

# Served context window; also drives LLM_NUM_CTX. vLLM passes --max-model-len,
# llama.cpp passes -c.
LLM_MAX_MODEL_LEN=32768

# Embeddings (in-process)
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Search / fetch
SEARCH_RESULTS_PER_QUERY=5
MAX_PAGE_CHARS=5000
REQUEST_TIMEOUT=15
FETCH_CACHE_TTL=3600          # URL fetch cache (successes and failures); 0 disables

# Agent loop
MAX_AGENT_STEPS=6             # max tool-call turns per run
RESEARCH_ROUND_LIMIT=2        # after this many research rounds, force the final answer
AUTO_FETCH_TOP_N=3            # top search hits fetched automatically (no extra LLM call)
AUTO_FETCH_MAX_TOTAL=6        # cap on auto-fetched pages per step
MESSAGE_DIGEST_AFTER=2        # keep this many steps of tool results verbatim

# Comma-separated domain lists; both override the built-in defaults
AUTO_FETCH_SKIP_DOMAINS=google.com,youtube.com,reddit.com
PREFERRED_DOMAINS=arxiv.org,nature.com,docs.python.org

# Memory
MEMORY_DIR=advanced_memory
CHUNK_SIZE=1000
MEMORY_SIMILARITY_THRESHOLD=0.35

# Page-level retrieval (0 disables and appends raw page text)
RETRIEVE_TOP_K=8

# Code sandbox tool (off by default; read the note in the README first)
SANDBOX_ENABLED=0
SANDBOX_TIMEOUT=10
SANDBOX_MAX_OUTPUT_CHARS=4000
SANDBOX_MEMORY_MB=1024
```

### LangSmith Tracing (optional)

```bash
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=<your-key>
LANGCHAIN_PROJECT=tiny-deep-researcher
```

## Memory Budget (Apple Silicon, 4-bit KV cache, approximate)

| Component | 64K ctx | 256K ctx |
|---|---|---|
| LLM weights (9B 4-bit, MLX) | ~5.3 GB | ~5.3 GB |
| KV cache (4-bit, 8 full-attn layers) | ~0.5 GB | ~2.0 GB |
| Linear-attention state (24 layers, fixed) | ~0.05 GB | ~0.05 GB |
| Embeddings (in-process, MiniLM) | 0.24 GB | 0.24 GB |
| Runtime overhead | 1.30 GB | 1.30 GB |
| **Total** | **~7.4 GB** | **~8.9 GB** |

> The model's native context is 262K (256K). Even the full window fits
> comfortably on a 16 GB Mac, so there's no need to cap context.

> **NVIDIA, 16 GB card:** the BF16 weights are ~19 GB, so vLLM loads them 4-bit
> (~6–7 GB) and serves a 32K window. Raise `LLM_MAX_MODEL_LEN` only if the card
> has room for the KV cache; drop the 4-bit load if you have ≥ 24 GB.

> **Performance:** this 4-bit 9B is much lighter and faster than the old 27B
> 2-bit, but multi-page research runs still take a while — that's the model,
> not the pipeline.

## Project Structure

```
tiny-deep-researcher/
├── HLD.md                  # High-Level Design document
├── AGENTS.md               # Agent guide / project reference
├── README.md               # This file
├── requirements.txt
├── .env                    # Configuration (edit directly)
│
├── research_agent/
│   ├── __init__.py         # re-exports run()
│   ├── __main__.py         # Entry point (loads .env, runs CLI)
│   ├── config.py           # All env-read constants (incl. MAX_AGENT_STEPS)
│   ├── agent.py            # run() — custom tool-calling loop
│   ├── llm.py              # system prompt + tool-call parsing
│   ├── memory.py           # Chroma add/query, ConversationMemory
│   ├── logutil.py          # colors, previews, per-step tool-call logging
│   ├── sources.py          # topic → source routing
│   ├── retrieve.py         # page-level passage retrieval
│   ├── data/
│   │   └── topic_sources.json  # topic keywords + preferred domains
│   ├── tools/
│   │   ├── __init__.py     # @tool registry, auto-discovery, catalog, init_tools
│   │   ├── base.py         # original factories + helpers (was tools.py)
│   │   ├── web_search.py   # web_search tool (DuckDuckGo)
│   │   ├── fetch_page.py   # fetch_page tool (trafilatura)
│   │   ├── fetch_pages.py  # fetch_pages tool (parallel fetch)
│   │   ├── code_sandbox.py # run_python tool (opt-in, SANDBOX_ENABLED=1)
│   │   ├── memory_tools.py # recall_memory / remember tools
│   │   └── finalize.py     # final_answer tool + sentinel
│   └── cli.py              # Interactive REPL
│
└── scripts/
    ├── setup.sh            # pip install helper
    └── serve.sh            # Launch the LLM server
```
