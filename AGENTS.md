# Agent Guide — tiny-deep-researcher

## Project Overview

**What it does:** A general-purpose local agent. The model answers questions by
calling tools — web search, page fetch, long-term memory — one JSON tool call
per turn, until it produces a final answer.

**Architecture (current):** A custom lightweight tool-calling loop —
`agent.py: run()` + `llm.py` + `research_agent/tools/` (`@tool` registry with
auto-discovery; factories/helpers in `tools/base.py`). **No LangGraph.** The
old LangGraph research pipeline (`nodes.py` / `graph.py` / `state.py`) has
been **removed**; HLD.md §1–§13 preserves it as design history.

**Target hardware:** Apple Silicon Mac with ~16 GB unified memory (`mlx_lm.server`),
a Linux box with an NVIDIA GPU of 16 GB+ VRAM (`vllm serve`), or anything that
runs `llama-server` for a GGUF. The agent code is backend-agnostic; only the
default model and `scripts/serve.sh` differ.

**Core models (configurable via `.env`):**
- LLM: `Jackrong/MLX-Qwen3.5-9B-DeepSeek-V4-Flash-4bit` served by `mlx_lm.server`
  on Apple Silicon; `Jackrong/Qwen3.5-9B-DeepSeek-V4-Flash` served by vLLM
  (4-bit load) on NVIDIA; or a local `Qwen3.5-9B-Q4_K_M.gguf` served by
  `llama-server`. Chat model only, **reasoning always on**.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` in-process (384d).

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent loop | Custom tool-calling loop (`agent.py`); no framework |
| Tool registry | `@tool` decorator + auto-discovery (`research_agent/tools/`) |
| LLM | `mlx_lm.server` (Apple Silicon), `vllm serve` (Linux + NVIDIA) or `llama-server` (GGUF), all OpenAI-compatible; client is `ReasoningChatOpenAI`, a `ChatOpenAI` subclass that keeps `reasoning_content` |
| Embeddings | `langchain_huggingface.HuggingFaceEmbeddings` (in-process) |
| Vector DB | Chroma (persisted to `./advanced_memory/`) |
| Text splitting | `RecursiveCharacterTextSplitter` (chunk=1000, overlap=100) |
| Search | DuckDuckGo (`ddgs`) |
| HTML fetching | `trafilatura` (clean markdown output) |
| Tracing | LangSmith (optional, via env vars) |
| Configuration | `.env` + `config.py` |

---

## Project Structure

```
tiny-deep-researcher/
├── HLD.md                  # High-Level Design (§14 documents the current loop)
├── AGENTS.md               # This file
├── README.md               # User-facing readme
├── requirements.txt
├── .env                    # Configuration (edit directly)
│
├── research_agent/
│   ├── __init__.py         # re-exports run()
│   ├── __main__.py         # Entry point (loads .env, runs CLI)
│   ├── config.py           # All env-read constants
│   ├── agent.py            # run() — custom tool-calling loop
│   ├── llm.py              # system prompt + tool-call parsing
│   ├── memory.py           # Chroma add/query, ConversationMemory
│   ├── logutil.py          # colors, previews, per-step tool-call logging
│   ├── memtrack.py         # per-step timing/memory footer
│   ├── sources.py          # topic → source routing
│   ├── retrieve.py         # page-level passage retrieval
│   ├── data/topic_sources.json  # topic keywords + preferred domains
│   ├── cli.py              # Interactive REPL
│   └── tools/
│       ├── __init__.py     # @tool registry, auto-discovery, catalog, init_tools
│       ├── base.py         # factories + helpers (was tools.py)
│       ├── web_search.py   # web_search / web_search_batch tools (DuckDuckGo)
│       ├── fetch_page.py   # fetch_page tool (trafilatura)
│       ├── fetch_pages.py  # fetch_pages tool (parallel fetch)
│       ├── code_sandbox.py # run_python tool (opt-in, SANDBOX_ENABLED=1)
│       ├── memory_tools.py # recall_memory / remember tools
│       └── finalize.py     # final_answer tool + sentinel
│
└── scripts/
    ├── setup.sh            # pip install helper (agent deps + LLM server)
    └── serve.sh            # Launch mlx_lm.server, vLLM or llama-server
```

---

## Agent Loop (`agent.py: run()`)

1. `messages = [system(build_system_prompt(catalog)), user(query)]`.
2. For `step` in `1..MAX_AGENT_STEPS` (default 6):
   - `text, calls, info = llm.chat(messages, tools.llm)`.
   - Empty output → append the nudge (`config.AGENT_NUDGE`) and retry once;
     still empty → stop with an error.
   - No tool call → `text` is the final answer; stop.
   - Tool calls → look up `TOOL_REGISTRY` and execute **all** of them in
     parallel with `**args`. `TypeError` (bad args) and other exceptions are
     caught and fed back to the model as the tool result. `final_answer` (or
     its sentinel) ends the loop.
3. Per-step logging via `logutil.tool_step`: `step N | tool=<name> | preview`.
   After any `web_search`, the top `AUTO_FETCH_TOP_N` URLs per search are
   fetched automatically in parallel (no extra model call) and appended as
   tool results — the fast research path is: batched searches → auto-fetch →
   final answer (~2 LLM calls).
4. Returns `{query, answer, steps, errors, streamed}`.

### Tool-call format

Robust for a weak local model. The system prompt instructs: to use a
tool, reply with ONLY a JSON block; one tool call per turn:

    ```json
    {"tool": "<name>", "args": {"<arg>": <value>}}
    ```

A JSON array of such blocks is also accepted and runs them in parallel.
Any other reply is treated as the final answer. Parsing reuses
`_extract_json_object` (tolerates code fences / surrounding prose).

### Adding a tool

Create `research_agent/tools/<name>.py` with a `@tool`-decorated function.
Submodules are auto-imported on package import; no other wiring. Shared
`ResearchTools` (llm/embedder/vectorstore/text_splitter) are built once via
`build_tools()` and passed to tool modules through `tools.init_tools()`.

---

## LLM Server (mlx_lm.server / vLLM / llama.cpp)

`bash scripts/setup.sh` installs the agent deps plus the server for this
machine; `bash scripts/serve.sh` starts it. Both pick the backend the same way
`config.py` does: `mlx` on macOS arm64, `vllm` elsewhere. `LLM_BACKEND=llamacpp`
selects `llama-server` for a GGUF.

**Reasoning is always on** (`--reasoning on` for llama.cpp). The thinking trace
goes to `reasoning_content`, kept separate from `content`; `llm.chat()` prints
it under `[reasoning]` and never adds it to the message history. Reasoning and
the answer share `LLM_MAX_TOKENS` (default 4096).

**Apple Silicon (MLX)**

```bash
mlx_lm.server \
  --model "Jackrong/MLX-Qwen3.5-9B-DeepSeek-V4-Flash-4bit" \
  --port 8080
```

- **Lazy model load:** the server binds the port immediately and loads the
  ~5 GB weights on the first request. Silence after "Download complete"
  means *ready*, not stuck; the first generation request pays the load cost.
- **No `--chat-template-args`:** unlike the old 27B, this model's chat
  template has no `enable_thinking` switch, so the flag is a no-op and has
  been dropped from the launch command.
- The model's native 262K context comes from its `config.json`; there is no
  server flag for it.

**Linux + NVIDIA (vLLM)**

```bash
vllm serve "Jackrong/Qwen3.5-9B-DeepSeek-V4-Flash" \
  --host 127.0.0.1 --port 8080 \
  --quantization bitsandbytes \
  --max-model-len 32768
```

- **Needs:** Linux (WSL2 ok), Python 3.11–3.14, GPU compute capability ≥ 7.5,
  NVIDIA driver ≥ 580 (≥ 570 with vLLM 0.32.0). No host CUDA toolkit.
- **Own env:** vLLM pins its own torch, so `setup.sh` puts it in `.venv-vllm`.
- **Model:** the MLX repo cannot be loaded here; the BF16 repo is ~19 GB and is
  loaded 4-bit to fit 16 GB VRAM.
- **Context:** `--max-model-len` (`LLM_MAX_MODEL_LEN`) also feeds `LLM_NUM_CTX`,
  so the agent's compression trigger matches the served window.

---

## Memory Strategy

- **Storage:** Chroma persisted to `./advanced_memory/`, collection
  `research_memory`.
- **Tools:** `remember(text, title)` writes chunks; `recall_memory(query,
  top_k)` reads with a recency boost `1 / (1 + age_hours / 24)` on similarity
  scores.
- Chunks below `MEMORY_MIN_CHARS` are skipped on write; reads filter by
  `MEMORY_SIMILARITY_THRESHOLD`.

---

## Configuration

All env-read constants live in `config.py`; edit `.env` directly. Key keys:
`LLM_BACKEND`, `LLM_MODEL`, `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_TIMEOUT`,
`LLM_MAX_TOKENS`, `LLM_MAX_MODEL_LEN`, `EMBED_MODEL`,
`SEARCH_RESULTS_PER_QUERY`, `REQUEST_TIMEOUT`, `MAX_PAGE_CHARS`,
`MAX_AGENT_STEPS`, `RESEARCH_ROUND_LIMIT`, `AUTO_FETCH_TOP_N`,
`AUTO_FETCH_SKIP_DOMAINS`, `PREFERRED_DOMAINS`, `RETRIEVE_TOP_K`,
`SANDBOX_ENABLED`, `SANDBOX_TIMEOUT`, `MEMORY_DIR`, `MEMORY_TOP_K`,
`MEMORY_SIMILARITY_THRESHOLD`, `MEMORY_MIN_CHARS`, `CHUNK_SIZE`,
`CHUNK_OVERLAP`. Optional LangSmith: `LANGCHAIN_TRACING_V2`,
`LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT`.

---

## Known Limitations / Roadmap

See HLD.md §13 for the detailed list. Highlights still relevant to the
current loop:

- **JSONL traffic log** — runs are not replayable/debuggable (§13.15).
- **Retry-with-backoff** around DDG / LLM / Chroma calls (§13.17) — DDG search
  now retries across backends with a short backoff; LLM/Chroma retries are
  still absent.
- **Token/time telemetry footer** at end of `run()` (§13.19–13.21).
- **`s.jina.ai` / `brave` search fallback** — DDG is the only backend (§13.6).
- **Playwright JS fallback** for pages trafilatura can't extract (§13.10).
- **Gradio web UI** (§13.12) and **markdown report export** (§13.9).

Items tied to the removed LangGraph pipeline (coverage assessment, fact
dedup, sub-agent `Send` fan-out, etc.) are design history in HLD.md §13.
