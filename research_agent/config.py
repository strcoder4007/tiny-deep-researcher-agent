import os
import platform
from pathlib import Path

# Model configuration
# The agent only speaks the OpenAI-compatible HTTP API, so the backend decides
# nothing at runtime except the default model and how scripts/serve.sh starts
# the server.  "mlx" on Apple Silicon, "llamacpp" everywhere else.
def _detect_backend() -> str:
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "mlx"
    return "llamacpp"


LLM_BACKEND = os.getenv("LLM_BACKEND", _detect_backend()).lower()
_DEFAULT_MODELS = {
    # MLX-only 4-bit conversion.
    "mlx": "Jackrong/MLX-Qwen3.5-9B-DeepSeek-V4-Flash-4bit",
    # llama.cpp serves GGUF files directly. Defaults to the Q2_0 ternary build
    # of PrismML's Ternary Bonsai 2.5 27B, which stock llama.cpp (b11556+)
    # pulls with -hf and caches under LLAMA_CACHE. Override with LLM_MODEL
    # (a .gguf path, or another HF repo id[:quant]).
    "llamacpp": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF:Q2_0",
}
if LLM_BACKEND not in _DEFAULT_MODELS:
    raise SystemExit(
        f"LLM_BACKEND must be one of {sorted(_DEFAULT_MODELS)}, got {LLM_BACKEND!r}"
    )

LLM_MODEL = os.getenv("LLM_MODEL", _DEFAULT_MODELS[LLM_BACKEND])
# Exact GGUF filename to pin inside an HF repo (read by scripts/serve.sh).
# Empty lets llama.cpp resolve the :quant suffix itself.
LLM_HF_FILE = os.getenv("LLM_HF_FILE", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:8080/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "not-needed")
# Served context window. MLX uses the model's native 262K (no server flag);
# llama-server is started with -c, which has to leave room for the KV cache,
# so the default is smaller there. Used for context tracking and for the
# compression trigger in the agent loop.
LLM_MAX_MODEL_LEN = int(
    os.getenv(
        "LLM_MAX_MODEL_LEN",
        "131072" if LLM_BACKEND == "llamacpp" else "262144",
    )
)
LLM_NUM_CTX = int(os.getenv("LLM_NUM_CTX", str(LLM_MAX_MODEL_LEN)))
# KV cache element types (llama-server -ctk/-ctv via scripts/serve.sh).
# q8_0 halves the KV footprint vs the f16 default at negligible quality
# cost; also used by memtrack for KV size accounting.
KV_CACHE_TYPE_K = os.getenv("KV_CACHE_TYPE_K", "q8_0").lower()
KV_CACHE_TYPE_V = os.getenv("KV_CACHE_TYPE_V", "q8_0").lower()
# Summarize older history once cumulative prompt tokens (summed across
# steps, not single-prompt occupancy) reach this fraction of LLM_NUM_CTX.
CONTEXT_COMPRESS_AT = float(os.getenv("CONTEXT_COMPRESS_AT", "0.8"))

# Embeddings: in-process HuggingFace sentence-transformers (no external server needed).
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBED_CACHE_MAX = int(os.getenv("EMBED_CACHE_MAX", "5000"))

# Execution/limits
# Reasoning is always on (see scripts/serve.sh). The server splits the thinking
# trace into `reasoning_content` and the direct answer/tool call into `content`,
# but both count against the completion budget — the trace can be hundreds of
# tokens, so the cap leaves room for thinking plus a full answer.
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "32768"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.25"))
# Chat-template reasoning effort forwarded per request (create_llm).
# xhigh (template default) loops on long generation tasks; medium keeps
# reasoning brief. "none"/"off" omits the parameter (server default).
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "medium").lower()
# Dedicated LLM timeout in seconds (separate from HTTP fetch timeout).
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "180"))

# Search/fetch settings
SEARCH_RESULTS_PER_QUERY = int(os.getenv("SEARCH_RESULTS_PER_QUERY", "5"))
# You.com Search API (https://ydc-index.io/v1/search). With a key configured,
# `auto` tries You.com first and falls back to DuckDuckGo/Bing on error/empty.
# SEARCH_PROVIDER: auto | you | ddg.
YDC_API_KEY = os.getenv("YDC_API_KEY", "")
YDC_SEARCH_URL = os.getenv("YDC_SEARCH_URL", "https://ydc-index.io/v1/search")
SEARCH_PROVIDER = os.getenv("SEARCH_PROVIDER", "auto").lower()
# Extracted passages from You.com are kept as a fallback body when the page
# itself cannot be fetched.
SEARCH_HIGHLIGHT_CHARS = int(os.getenv("SEARCH_HIGHLIGHT_CHARS", "1200"))
# Cap on how many searches the model may open in its first turn. Simple
# questions need 2-3; comparisons may use more. Extra calls are dropped.
MAX_INITIAL_SEARCHES = max(1, int(os.getenv("MAX_INITIAL_SEARCHES", "4")))
# DuckDuckGo throttles bursts of queries per IP and answers "No results
# found." instead of an error; one retry after a short pause usually clears it
# (HLD §13.17). Kept deliberately small: more requests make the throttle worse.
SEARCH_ATTEMPTS = max(1, int(os.getenv("SEARCH_ATTEMPTS", "2")))
SEARCH_RETRY_BACKOFF = float(os.getenv("SEARCH_RETRY_BACKOFF", "3"))
# Some networks cannot reach DuckDuckGo at all (connection timeouts rather
# than throttling). When a DDG cycle fails, fall back to Bing's HTML results
# and skip DDG for this cooldown so later searches don't pay the timeout again.
SEARCH_FALLBACK = os.getenv("SEARCH_FALLBACK", "1") == "1"
SEARCH_FALLBACK_COOLDOWN = int(os.getenv("SEARCH_FALLBACK_COOLDOWN", "600"))
FETCH_CONCURRENCY = int(os.getenv("FETCH_CONCURRENCY", "4"))
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "15"))
# TTL (seconds) for the in-memory web_search cache; follow-up turns often
# repeat the same query. 0 disables.
SEARCH_CACHE_TTL = int(os.getenv("SEARCH_CACHE_TTL", "1800"))
# Max chars of extracted page text kept per fetched URL.  Tool results are
# truncated further (MESSAGE_PAGE_CHARS) when appended to the message
# history; this bounds what tools like `remember` can receive.
MAX_PAGE_CHARS = int(os.getenv("MAX_PAGE_CHARS", "5000"))
# Reader proxy tried when trafilatura extracts nothing (JS-heavy or blocked
# pages). Set to "" to disable.
FETCH_READER_PROXY = os.getenv("FETCH_READER_PROXY", "https://r.jina.ai/")
# Reject localhost/private-network URLs before fetching (SSRF guard; the model
# chooses URLs, and pages can try to make it fetch internal services).
BLOCK_PRIVATE_URLS = os.getenv("BLOCK_PRIVATE_URLS", "1") == "1"

# Citation checking: verify URLs cited by the final answer (HEAD, GET fallback)
# and append a References section. Set CITATION_CHECK=0 to disable.
CITATION_CHECK = os.getenv("CITATION_CHECK", "1") == "1"
CITATION_CHECK_TIMEOUT = int(os.getenv("CITATION_CHECK_TIMEOUT", "8"))
MAX_CITATION_URLS = int(os.getenv("MAX_CITATION_URLS", "25"))

# URL fetch cache (TTL in seconds; 0 disables).  Caches both successes
# and failures (negative cache) so repeated dead URLs don't waste time.
FETCH_CACHE_TTL = int(os.getenv("FETCH_CACHE_TTL", "3600"))
# Failed fetches are cached for a shorter time so transient errors recover.
FETCH_ERROR_CACHE_TTL = int(os.getenv("FETCH_ERROR_CACHE_TTL", "300"))
FETCH_CACHE_MAX = int(os.getenv("FETCH_CACHE_MAX", "500"))

# Adaptive auto-fetch waves: after the first wave, check whether the
# fetched content looks thin (total chars / successful sources).  If
# thin, fetch the next wave up to AUTO_FETCH_MAX_TOTAL.
AUTO_FETCH_WAVE_THRESHOLD = float(os.getenv("AUTO_FETCH_WAVE_THRESHOLD", "2000"))

# Streaming final answer: when 1, stream the final answer live
# instead of buffering it.  Suppressed for structured output
# (JSON / code fence).  Set to 0 to disable.
STREAM_FINAL = os.getenv("STREAM_FINAL", "1") == "1"

# Structured JSONL traffic log (one file per run under TRAFFIC_LOG_DIR).
# Includes the messages sent, parsed tool calls, truncated tool results and
# timings, so a run can be replayed/debugged without re-running the model.
TRAFFIC_LOG = os.getenv("TRAFFIC_LOG", "1") == "1"
TRAFFIC_LOG_DIR = Path(os.getenv("TRAFFIC_LOG_DIR", "logs"))
TRAFFIC_MAX_CHARS = int(os.getenv("TRAFFIC_MAX_CHARS", "20000"))

# HTTP API for the separate assistant-ui frontend (python -m research_agent.server).
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "API_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

# Long-term memory (Chroma vector store persisted under MEMORY_DIR).
MEMORY_DIR = Path(os.getenv("MEMORY_DIR", "advanced_memory"))
# Text chunks are split with this size/overlap before embedding.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
# Texts shorter than this are not written to memory.
MEMORY_MIN_CHARS = int(os.getenv("MEMORY_MIN_CHARS", "200"))
# Recall returns at most this many chunks, filtered by cosine
# similarity threshold (also used for near-duplicate detection on write).
MEMORY_TOP_K = int(os.getenv("MEMORY_TOP_K", "5"))
MEMORY_SIMILARITY_THRESHOLD = float(os.getenv("MEMORY_SIMILARITY_THRESHOLD", "0.35"))

# Agent loop (custom tool-calling loop in agent.py)
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "10"))
# After this many rounds whose search/fetch tools actually returned content,
# stop letting the model open another research round and force it to write the
# final answer. Weak models otherwise keep chaining search/fetch rounds until
# MAX_AGENT_STEPS and the run dies as "stopped after N steps without a final
# answer". 0 disables (runs the full step budget).
RESEARCH_ROUND_LIMIT = int(os.getenv("RESEARCH_ROUND_LIMIT", "2"))
# After web_search results arrive, fetch this many top URLs automatically
# (in parallel, no extra model call). 0 disables auto-fetch.
AUTO_FETCH_TOP_N = int(os.getenv("AUTO_FETCH_TOP_N", "3"))
AUTO_FETCH_MAX_TOTAL = int(os.getenv("AUTO_FETCH_MAX_TOTAL", "6"))
# Tool results are truncated to this many chars of page text when appended to
# the message history (full text still goes to tools like `remember`).
# Keeps per-step prompt size — the dominant token cost — bounded.
MESSAGE_PAGE_CHARS = int(os.getenv("MESSAGE_PAGE_CHARS", "5000"))
# Domains to skip during auto-fetch (trafilatura can't extract content
# from these or they block automated access).  Override with a
# comma-separated AUTO_FETCH_SKIP_DOMAINS in .env.
_DEFAULT_SKIP_DOMAINS = [
    "google.com",
    "youtube.com",
    "youtu.be",
    "facebook.com",
    "x.com",
    "twitter.com",
    "instagram.com",
    "tiktok.com",
    "linkedin.com",
    "reddit.com",
    "stackoverflow.com",
    "stackexchange.com",
]
AUTO_FETCH_SKIP_DOMAINS: list[str] = [
    d.strip()
    for d in os.getenv("AUTO_FETCH_SKIP_DOMAINS", ",".join(_DEFAULT_SKIP_DOMAINS)).split(",")
    if d.strip()
]
# Reputable sources the agent prioritizes during auto-fetch.
# Domains here are fetched before non-listed domains when
# multiple search results are available.  Override with a
# comma-separated PREFERRED_DOMAINS in .env.
_DEFAULT_PREFERRED_DOMAINS = [
    "arxiv.org",
    "openreview.net",
    "aclanthology.org",
    "paperswithcode.com",
    "distill.pub",
    "nature.com",
    "science.org",
    "cell.com",
    "pnas.org",
    "journals.plos.org",
    "frontiersin.org",
    "mdpi.com",
    "ncbi.nlm.nih.gov",
    "pubmed.ncbi.nlm.nih.gov",
    "cdc.gov",
    "nih.gov",
    "who.int",
    "fda.gov",
    "ema.europa.eu",
    "unicef.org",
    "ourworldindata.org",
    "worldbank.org",
    "imf.org",
    "oecd.org",
    "data.worldbank.org",
    "data.gov",
    "data.gov.uk",
    "census.gov",
    "fred.stlouisfed.org",
    "tradingeconomics.com",
    "nasa.gov",
    "science.nasa.gov",
    "esa.int",
    "noaa.gov",
    "usgs.gov",
    "earthobservatory.nasa.gov",
    "ipcc.ch",
    "climate.gov",
    "un.org",
    "unesco.org",
    "fao.org",
    "iea.org",
    "energy.gov",
    "eia.gov",
    "bls.gov",
    "bea.gov",
    "sec.gov",
    "federalreserve.gov",
    "cbo.gov",
    "gao.gov",
    "docs.python.org",
    "developer.mozilla.org",
    "go.dev",
    "doc.rust-lang.org",
    "kubernetes.io",
    "docker.com",
    "pytorch.org",
    "tensorflow.org",
    "huggingface.co",
    "onnx.ai",
    "llamaindex.ai",
    "langchain.com",
    "numpy.org",
    "scipy.org",
    "pandas.pydata.org",
    "scikit-learn.org",
    "opencv.org",
    "docs.nvidia.com",
    "developer.nvidia.com",
    "openai.com",
    "ai.googleblog.com",
    "deepmind.google",
    "engineering.fb.com",
    "netflixtechblog.com",
    "aws.amazon.com",
    "cloud.google.com",
    "azure.microsoft.com",
    "blog.cloudflare.com",
    "blog.jetbrains.com",
    "martinfowler.com",
    "queue.acm.org",
    "cacm.acm.org",
    "research.google",
    "research.ibm.com",
    "research.microsoft.com",
    "eff.org",
    "owasp.org",
    "cisa.gov",
    "krebsonsecurity.com",
    "schneier.com",
    "bbc.com",
    "reuters.com",
    "apnews.com",
    "economist.com",
    "wikipedia.org",
    "wikibooks.org",
    "wikiversity.org",
    "archive.org",
    "news.ycombinator.com",
    "lobste.rs",
    "dev.to",
    "hashnode.com",
    "medium.com",
    "substack.com",
    "discuss.python.org",
    "forum.djangoproject.com",
    "discourse.julialang.org",
    "community.openai.com",
    "community.cloudflare.com",
    "forums.developer.nvidia.com",
    "community.intel.com",
    "forum.arduino.cc",
    "forum.raspberrypi.com",
    "bbs.archlinux.org",
    "forum.manjaro.org",
    "forum.level1techs.com",
]
PREFERRED_DOMAINS: list[str] = [
    d.strip()
    for d in os.getenv("PREFERRED_DOMAINS", ",".join(_DEFAULT_PREFERRED_DOMAINS)).split(",")
    if d.strip()
]
# Nudge appended once when the model returns empty/degenerate output.
AGENT_NUDGE = "Output only the JSON tool call or your final answer."

# Directive appended when RESEARCH_ROUND_LIMIT is reached: end the loop by
# writing the answer instead of opening yet another research round.
AGENT_FINALIZE = (
    "Research is complete. You now have enough material to answer. "
    "Write the final answer as plain text. Do NOT call any tools."
)

# Digest old tool results: tool results from steps older than this many
# steps back are compressed into one-line digests to save prompt tokens.
# The cutoff is by step, so a batched turn's results are digested together.
# 2 keeps both research rounds verbatim for the final answer.
MESSAGE_DIGEST_AFTER = int(os.getenv("MESSAGE_DIGEST_AFTER", "2"))
# Max chars kept per digested tool result line.
MESSAGE_DIGEST_MAX_CHARS = int(os.getenv("MESSAGE_DIGEST_MAX_CHARS", "300"))

# Adaptive fetch: minimum successful fetches before considering the
# coverage sufficient (avoids fetching more when we already have enough).
AUTO_FETCH_MIN_SUCCESSFUL = int(os.getenv("AUTO_FETCH_MIN_SUCCESSFUL", "3"))

# Page-level retrieval: auto-fetched pages are chunked and embedded, and only
# the passages most similar to the query are appended to the message history.
# 0 disables retrieval and appends the truncated page text as before.
RETRIEVE_TOP_K = int(os.getenv("RETRIEVE_TOP_K", "8"))

# Code execution sandbox (tools/code_sandbox.py). Off by default: the agent
# reads untrusted web pages, and a hostile page can ask the model to run code.
SANDBOX_ENABLED = os.getenv("SANDBOX_ENABLED", "0") == "1"
SANDBOX_TIMEOUT = int(os.getenv("SANDBOX_TIMEOUT", "10"))
SANDBOX_MAX_OUTPUT_CHARS = int(os.getenv("SANDBOX_MAX_OUTPUT_CHARS", "4000"))
SANDBOX_MEMORY_MB = int(os.getenv("SANDBOX_MEMORY_MB", "1024"))
# Per-run approval: "ask" (default) prompts the user; "auto" runs immediately.
SANDBOX_APPROVAL = os.getenv("SANDBOX_APPROVAL", "ask").lower()
SANDBOX_APPROVAL_TIMEOUT = int(os.getenv("SANDBOX_APPROVAL_TIMEOUT", "300"))
# Maximum simultaneous sandbox processes and artifacts returned per run.
SANDBOX_CONCURRENCY = max(1, int(os.getenv("SANDBOX_CONCURRENCY", "1")))
SANDBOX_MAX_FILES = int(os.getenv("SANDBOX_MAX_FILES", "50"))

# File tools (tools/file_tools.py): read/write/edit confined to
# FILE_WORKSPACE_DIR (default: <project root>/workspace, gitignored —
# pinned to the project root regardless of the agent's cwd, but still
# its own directory, not the repo root holding .env/source); see
# security.resolve_workspace_path.
FILE_WORKSPACE_DIR = os.getenv(
    "FILE_WORKSPACE_DIR",
    str(Path(__file__).resolve().parent.parent / "workspace"),
)
# Markdown report export (CLI --report). Defaults to the workspace so reports
# live alongside the other files the agent creates; override with REPORT_DIR.
REPORT_DIR = Path(os.getenv("REPORT_DIR", FILE_WORKSPACE_DIR))
FILE_MAX_CHARS = int(os.getenv("FILE_MAX_CHARS", "20000"))
FILE_MAX_WRITE_CHARS = int(os.getenv("FILE_MAX_WRITE_CHARS", "200000"))
FILE_LIST_MAX = int(os.getenv("FILE_LIST_MAX", "200"))
