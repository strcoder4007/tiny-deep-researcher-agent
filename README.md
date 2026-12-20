# Tiny Deep Researcher

![Tiny Deep Researcher](tiny-deep-researcher.png)

![Agent](agent.png)

General-purpose local agent with a **decorated tool registry** and a custom,
lightweight tool-calling loop (no LangGraph). The model answers questions by
calling tools — web search, page fetch, long-term memory — one JSON tool call
per turn, until it produces a final answer.

The LLM runs locally behind an **OpenAI-compatible server**: `mlx_lm.server`
on Apple Silicon, or **llama.cpp** (`llama-server`) for a GGUF file everywhere
else. Reasoning is always on: the thinking trace stays separate from
the answer/tool call and is printed in dim text each step. Embeddings run
**in-process** via HuggingFace sentence-transformers. The model and embeddings
stay local; web search leaves the machine (DuckDuckGo/Bing, or You.com when
`YDC_API_KEY` is set). No Ollama.

## Prerequisites

**Apple Silicon (MLX)**

- **Apple Silicon Mac** (M1/M2/M3/M4/M5) with ~16 GB unified memory
- **Python 3.10+**
- **`mlx-lm >= 0.31`** (older releases don't support the `qwen3_5` architecture)

**Linux / other platforms (llama.cpp / GGUF)**

- **Linux or macOS**, any GPU (or CPU) — llama.cpp runs wherever it compiles
- A **`llama-server` binary**: either on `PATH`, or an extracted release under
  `$LLAMACPP_HOME` (default `~/.local/llama.cpp/llama-*/`)
- A **GGUF model**: a local `.gguf` path or an HF repo id[:quant] that
  `llama-server -hf` pulls into `LLAMA_CACHE` (default `~/.local/models`).
  The default is `prism-ml/Ternary-Bonsai-2.5-27B-GGUF:Q2_0`, which needs
  stock llama.cpp b11556+
- On NVIDIA, use the CUDA build and leave `LLAMACPP_GPU_LAYERS=99` (all layers
  on the GPU)

## Quick Start

```bash
# 1. Install the agent deps (llama.cpp is a separate binary; see above)
bash scripts/setup.sh

# 2. Start the LLM server (downloads the default model on first run)
bash scripts/serve.sh

# 3. In another terminal, run the agent
.venv/bin/python -m research_agent
```

`setup.sh` and `serve.sh` pick the backend the same way `config.py` does:
`mlx` on macOS arm64, `llamacpp` everywhere else. Override with
`LLM_BACKEND=mlx|llamacpp`.

### Environment

`.venv` is the only Python environment. `setup.sh` creates it on the first run
(if missing) and installs the agent dependencies there; the LLM server is a
separate binary (`mlx_lm.server` or `llama-server`), so there is no server env
and no `.venv-vllm`.

```bash
# call the venv interpreter directly
.venv/bin/python -m research_agent

# or activate it once per shell
source .venv/bin/activate
python -m research_agent
```

What each server runs:

| Backend | Model | Notes |
|---|---|---|
| `mlx` | `Jackrong/MLX-Qwen3.5-9B-DeepSeek-V4-Flash-4bit` | ~5 GB, MLX-only format |
| `llamacpp` | `prism-ml/Ternary-Bonsai-2.5-27B-GGUF:Q2_0` (or any path/repo in `LLM_MODEL`) | single binary, `-c 131072`, `-ctk/-ctv q8_0`, `-ngl 99`, `-fa on`, `-np 1`, **always** `--reasoning on` |

> **Note:** the server binds the port immediately and loads the weights lazily
> on the first request — silence after "Download complete" means it's ready,
> not stuck. The first generation request pays the model-load cost.

## Run

```bash
# Interactive REPL (type or pick a query); per-step tool calls are printed
.venv/bin/python -m research_agent

# One-shot query (prints the answer, then exits)
.venv/bin/python -m research_agent "What changed in Python 3.15?"

# Machine-readable result (no streaming, no terminal log noise)
.venv/bin/python -m research_agent "What changed in Python 3.15?" --json

# Save a markdown report (default: reports/<slug>-<timestamp>.md)
.venv/bin/python -m research_agent "What changed in Python 3.15?" --report
.venv/bin/python -m research_agent "..." --report out/report.md
```

`--max-steps` overrides `MAX_AGENT_STEPS`; `--no-stream` buffers the final
answer. Reports include YAML frontmatter, the answer, verified references and
the sources consulted.

Reasoning is always on. The server streams the model's thinking separately from
the answer, and `llm.chat()` prints it in dim text under `[reasoning]` before
the tool call or final answer. The trace never enters the message history.
Because thinking and the answer share `LLM_MAX_TOKENS`, the default cap is 16384.

## Web UI (assistant-ui)

A separate Next.js frontend lives in its own repo at `../tiny-deep-researcher-ui`
(not part of this repo). The agent exposes a local streaming API for it:

```bash
# terminal 1: streaming agent API (default http://127.0.0.1:8000)
.venv/bin/python -m research_agent.server

# terminal 2 (in the UI repo)
cd ../tiny-deep-researcher-ui
npm run dev
```

`POST /api/chat` accepts `{"messages": [{"role": "user"|"assistant", "text": "..."}]}`
and streams newline-delimited JSON events (`start`, `reasoning`, `text`,
`tool_start`, `tool_result`, `final`, `error`). Configure with `API_HOST`,
`API_PORT`, and `API_CORS_ORIGINS` (default allows `localhost:3000`).

## Tests

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The suite is offline: parsers, search mapping/dedupe, citations, security,
traffic log and report rendering. No model server is required.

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
│   loop capped at MAX_AGENT_STEPS (default 10)                 │
└──────────────────────────────────────────────────────────────┘
                    │
                    ▼
   external world: You.com / DuckDuckGo (Bing fallback) · trafilatura · Chroma
   LLM: mlx_lm.server / llama.cpp (OpenAI-compatible /v1, localhost:8080)
```

- **Tool registry** (`research_agent/tools/`) — decorating a function with
  `@tool` in any `tools/*.py` module is the only wiring needed; submodules
  are auto-discovered on package import. Built-in tools: `web_search`,
  `web_search_batch`, `fetch_page`, `fetch_pages`, `recall_memory`,
  `remember`, `final_answer`.
- **tools/base.py** — the original factories + helpers (`build_tools`,
  `run_web_search`, `fetch_url`, `_extract_json_object`, `count_tokens`, …),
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
  `SANDBOX_ENABLED=1` adds `run_python` and `run_shell` tools that run offline
  in `bubblewrap` (Linux) or `sandbox-exec` (macOS), with approval required per
  execution by default (`SANDBOX_APPROVAL=ask`; CLI prompts, UI shows an
  Allow/Deny card). The workspace is mounted read-only at `$WORKSPACE_DIR`
  (`/workspace` on Linux), the working directory is `$OUTPUT_DIR`
  (`/outputs` on Linux), and files written there are saved under
  `workspace/outputs/<run-id>/` and returned in the tool result. Output is
  capped, timeouts kill the whole process group, and it refuses to run when no
  isolation wrapper is available.
- **Fetch fallback** — when `trafilatura` extracts nothing (JS-heavy or
  blocked pages), the fetch is retried through a reader proxy (`r.jina.ai`),
  and search-provider highlights are used as a last resort. `BLOCK_PRIVATE_URLS`
  rejects localhost/private targets, and invisible control characters are
  stripped from extracted text.
- **Citations** (`research_agent/citations.py`) — URLs cited by the answer are
  verified with HEAD (GET fallback) and rendered as a numbered References
  section; a model-written Sources list is replaced by the checked one.
- **Untrusted-content isolation** — every tool result is wrapped in
  `<<<UNTRUSTED_TOOL_OUTPUT>>> … <<<END_UNTRUSTED_TOOL_OUTPUT>>>` and the
  system prompt tells the model to treat it as data, never instructions.
- **Traffic log** (`research_agent/traffic.py`) — one JSONL file per run under
  `logs/traffic_*.jsonl` with messages sent, parsed calls, tool results,
  fetches, per-call timings and the final answer, for replay/debugging.
- **Reports** (`research_agent/report.py`) — `--report` writes a markdown file
  with frontmatter, answer, references and sources consulted into the
  workspace by default (`REPORT_DIR`, default `workspace/`). When asked for a
  report or any file in chat, the agent saves it in the workspace with
  `write_file` and reports the saved path.

## Memory

The agent has two memory layers:

**Conversation memory (short-term).** The CLI keeps the last 10 query/answer
turns in the running process and compresses older turns into a rolling summary
(last ~2000 chars), so a long session does not grow the prompt linearly.
Short/deictic follow-ups ("what about the price?", "and the specs?") trigger an
automatic `recall_memory` before the model answers. This memory is **lost when
the process exits**.

**Long-term memory (persistent).** Chroma is persisted to `./advanced_memory/`
(collection `research_memory`) and embedded locally with MiniLM. It is used
through two tools:

- `remember(text, title)` — store a note (chunks of `CHUNK_SIZE`, deduplicated).
- `recall_memory(query, top_k)` — retrieve similar chunks with a small recency
  boost, filtered by `MEMORY_SIMILARITY_THRESHOLD`.

After any run that used `web_search`, the final answer is saved automatically,
so later sessions start from prior research. Texts shorter than
`MEMORY_MIN_CHARS` are skipped. There is no UI to list or delete memories yet.

## Tech Stack

| Layer | Technology |
|---|---|
| Agent loop | Custom tool-calling loop (`agent.py`), no framework |
| Tool registry | `@tool` decorator + auto-discovery (`research_agent/tools/`) |
| LLM | `Jackrong/MLX-Qwen3.5-9B-DeepSeek-V4-Flash-4bit` (MLX) or `prism-ml/Ternary-Bonsai-2.5-27B-GGUF:Q2_0` (llama.cpp) |
| LLM server | `mlx_lm.server` on Apple Silicon or `llama-server` for GGUF — both OpenAI-compatible |
| LLM client | `ReasoningChatOpenAI` (a `ChatOpenAI` subclass that keeps `reasoning_content`) pointed at the local server |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` in-process via `langchain_huggingface` (384d) |
| Vector DB | Chroma (persisted to `./advanced_memory/`) |
| Search | You.com Search API (when `YDC_API_KEY` is set), DuckDuckGo (`ddgs`), Bing HTML fallback |
| Fetch | `trafilatura` (clean markdown, tables) + `pypdf` for PDFs; `r.jina.ai` reader fallback |
| Citations | HEAD verification + generated References section |
| Observability | per-run JSONL traffic log + optional LangSmith tracing |
| Tests | `pytest` (`tests/`) |

## Configuration

Edit `.env` directly. Key settings:

```bash
# LLM (OpenAI-compatible server)
# Leave LLM_MODEL unset to auto-pick per backend; pin it to override.
LLM_BACKEND=mlx               # mlx | llamacpp; auto-detected when unset
LLM_MODEL=...                 # defaults per backend; for llamacpp a .gguf path or repo id[:quant]
LLM_HF_FILE=...               # optional exact file in that repo; overrides the :quant pick
LLM_BASE_URL=http://localhost:8080/v1
LLM_API_KEY=not-needed
LLM_TIMEOUT=180               # seconds; LLM request timeout
LLM_MAX_TOKENS=32768          # completion cap; reasoning + answer share it
LLM_TEMPERATURE=0.25
REASONING_EFFORT=medium       # chat template effort; xhigh loops on big generation

# Served context window; also drives LLM_NUM_CTX. Passed to llama-server as -c.
LLM_MAX_MODEL_LEN=131072
KV_CACHE_TYPE_K=q8_0          # KV cache quantization (halves KV vs f16)
KV_CACHE_TYPE_V=q8_0
# Compress older history once cumulative prompt tokens reach this fraction of LLM_NUM_CTX.
CONTEXT_COMPRESS_AT=0.8

# llama.cpp only (read by scripts/serve.sh)
LLAMACPP_HOME=~/.local/llama.cpp  # where llama-*/ releases are extracted
LLAMACPP_GPU_LAYERS=99            # -ngl: layers offloaded to the GPU
LLAMA_CACHE=~/.local/models       # where -hf downloads are cached

# Embeddings (in-process)
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Search / fetch
SEARCH_RESULTS_PER_QUERY=5
SEARCH_PROVIDER=auto          # auto | you | ddg
YDC_API_KEY=                  # You.com key; makes You.com the primary search
# YDC_SEARCH_URL=https://ydc-index.io/v1/search
SEARCH_ATTEMPTS=2             # retries per DDG backend
SEARCH_FALLBACK=1             # use Bing when DDG times out (1 = on)
SEARCH_FALLBACK_COOLDOWN=600  # skip DDG for N seconds after a timeout
MAX_INITIAL_SEARCHES=4        # sets of searches allowed in the first turn
SEARCH_HIGHLIGHT_CHARS=1200   # You.com passages kept as a fetch fallback
MAX_PAGE_CHARS=5000
REQUEST_TIMEOUT=15
FETCH_CACHE_TTL=3600          # URL fetch cache (successes and failures); 0 disables
FETCH_READER_PROXY=https://r.jina.ai/  # retry extraction via reader proxy; "" disables
BLOCK_PRIVATE_URLS=1          # reject localhost/private targets (SSRF guard)

# Citations / reports / traffic log
CITATION_CHECK=1              # verify cited URLs and append References
CITATION_CHECK_TIMEOUT=8
MAX_CITATION_URLS=25
REPORT_DIR=workspace           # default report directory (inside FILE_WORKSPACE_DIR)
TRAFFIC_LOG=1                 # one JSONL file per run under TRAFFIC_LOG_DIR
TRAFFIC_LOG_DIR=logs
TRAFFIC_MAX_CHARS=4000

# Agent loop
MAX_AGENT_STEPS=10            # max tool-call turns per run
RESEARCH_ROUND_LIMIT=2        # after this many research rounds, force the final answer
AUTO_FETCH_TOP_N=3            # top search hits fetched automatically (no extra LLM call)
AUTO_FETCH_MAX_TOTAL=6        # cap on auto-fetched pages per step
MESSAGE_DIGEST_AFTER=2        # keep this many steps of tool results verbatim

# Comma-separated domain lists; both override the built-in defaults
AUTO_FETCH_SKIP_DOMAINS=google.com,youtube.com,reddit.com
PREFERRED_DOMAINS=arxiv.org,nature.com,docs.python.org

# Memory (persisted Chroma store + in-process conversation history)
MEMORY_DIR=advanced_memory
MEMORY_TOP_K=5                # chunks returned by recall_memory
MEMORY_MIN_CHARS=200          # shorter texts are not stored
MEMORY_SIMILARITY_THRESHOLD=0.35
CHUNK_SIZE=1000
CHUNK_OVERLAP=100

# Page-level retrieval (0 disables and appends raw page text)
RETRIEVE_TOP_K=8

# Code sandbox tools (off by default; read the note in the README first)
SANDBOX_ENABLED=0
SANDBOX_TIMEOUT=10
SANDBOX_MAX_OUTPUT_CHARS=4000
SANDBOX_MEMORY_MB=1024
SANDBOX_APPROVAL=ask            # ask | auto
SANDBOX_APPROVAL_TIMEOUT=300
SANDBOX_CONCURRENCY=1
SANDBOX_MAX_FILES=50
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

> **NVIDIA, 16 GB card:** the default Q2_0 GGUF is ~7.1 GiB, so `-ngl 99` fits all
> layers in VRAM with room for the KV cache at the default 64K context (4.0 GiB,
> f16). 96K (~6 GiB KV) also fits; 128K f16 (~8 GiB KV) does not fit alongside
> the weights on 16 GB.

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
├── requirements-dev.txt    # pytest
├── .env                    # Configuration (edit directly)
├── tests/                  # offline pytest suite
│
├── research_agent/
│   ├── __init__.py         # re-exports run()
│   ├── __main__.py         # Entry point (loads .env, runs CLI)
│   ├── config.py           # All env-read constants (incl. MAX_AGENT_STEPS)
│   ├── agent.py            # run() — custom tool-calling loop
│   ├── llm.py              # system prompt + tool-call parsing
│   ├── memory.py           # Chroma add/query, ConversationMemory
│   ├── citations.py        # URL extraction, verification, References
│   ├── report.py           # markdown report export
│   ├── security.py         # SSRF guard, invisible-text strip, untrusted markers
│   ├── traffic.py          # per-run JSONL traffic log
│   ├── logutil.py          # colors, previews, per-step tool-call logging
│   ├── sources.py          # topic → source routing
│   ├── retrieve.py         # page-level passage retrieval
│   ├── data/
│   │   └── topic_sources.json  # topic keywords + preferred domains
│   ├── tools/
│   │   ├── __init__.py     # @tool registry, auto-discovery, catalog, init_tools
│   │   ├── base.py         # original factories + helpers (was tools.py)
│   │   ├── web_search.py   # web_search tool (You.com / DDG / Bing fallback)
│   │   ├── fetch_page.py   # fetch_page tool (trafilatura)
│   │   ├── fetch_pages.py  # fetch_pages tool (parallel fetch)
│   │   ├── code_sandbox.py # run_python/run_shell tools (opt-in, SANDBOX_ENABLED=1)
│   │   ├── memory_tools.py # recall_memory / remember tools
│   │   └── finalize.py     # final_answer tool + sentinel
│   └── cli.py              # Interactive REPL
│
└── scripts/
    ├── setup.sh            # pip install helper
    └── serve.sh            # Launch the LLM server
```
