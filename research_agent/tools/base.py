from __future__ import annotations

import base64
import gzip
import hashlib
import html
import json
import math
import re
import threading
import time
import urllib.parse
import urllib.request
import zlib
from html.parser import HTMLParser
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple, cast

from langsmith import traceable
try:  # prefer new package name
    from ddgs import DDGS
    from ddgs.exceptions import TimeoutException as _DDGTimeout
except ImportError:  # fallback to legacy package
    from duckduckgo_search import DDGS
    try:
        from duckduckgo_search.exceptions import TimeoutException as _DDGTimeout
    except ImportError:  # pragma: no cover - very old releases
        _DDGTimeout = TimeoutError  # type: ignore[assignment,misc]
_DDG_TIMEOUTS = (_DDGTimeout,)
try:  # langchain 0.3+
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # fallback for older langchain versions
    from langchain.text_splitter import RecursiveCharacterTextSplitter
try:  # OpenAI-compatible chat endpoint (mlx_lm.server, llama.cpp, etc.)
    from langchain_openai import ChatOpenAI
except ImportError:  # fallback to community if older
    from langchain_community.chat_models import ChatOpenAI  # type: ignore
try:  # local in-process embeddings (no server required)
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:  # fallback to community if older
    from langchain_community.embeddings import HuggingFaceEmbeddings  # type: ignore
from langchain_core.embeddings import Embeddings
try:
    from langchain_chroma import Chroma
except ImportError:
    from langchain_community.vectorstores import Chroma
from langchain_core.language_models.chat_models import BaseChatModel

import trafilatura

from .. import config, traffic
from ..citations import normalize_url
from ..security import is_safe_public_url, strip_invisible


_ddg_session: Optional[DDGS] = None
_ddg_session_lock = threading.Lock()

_fetch_cache: Dict[str, Tuple[float, Optional[Tuple[str, str]]]] = {}
_fetch_cache_lock = threading.Lock()


def _get_ddg_session() -> DDGS:
    """Return a thread-local DDGS session, creating one if needed."""
    global _ddg_session
    if _ddg_session is None:
        with _ddg_session_lock:
            if _ddg_session is None:
                _ddg_session = DDGS()
    return _ddg_session


class ResearchTools:
    """Shared agent resources.

    The embedder (sentence-transformers download/load) and the Chroma
    vectorstore are built lazily on first use: simple chat turns must not
    pay their startup cost — or fail outright when the embedding model or
    the memory directory is unavailable.
    """

    def __init__(
        self,
        llm: BaseChatModel,
        embedder: Optional[Embeddings] = None,
        vectorstore: Optional[Chroma] = None,
        text_splitter: Optional[RecursiveCharacterTextSplitter] = None,
    ) -> None:
        self.llm = llm
        self._embedder = embedder
        self._vectorstore = vectorstore
        self._lock = threading.RLock()
        self.text_splitter = (
            text_splitter if text_splitter is not None else create_text_splitter()
        )

    @property
    def embedder(self) -> Embeddings:
        if self._embedder is None:
            with self._lock:
                if self._embedder is None:
                    self._embedder = CachingEmbeddings(create_embedder())
        return self._embedder

    @embedder.setter
    def embedder(self, value: Embeddings) -> None:
        self._embedder = value

    @property
    def vectorstore(self) -> Chroma:
        if self._vectorstore is None:
            with self._lock:
                if self._vectorstore is None:
                    self._vectorstore = create_vectorstore(self.embedder)
        return self._vectorstore

    @vectorstore.setter
    def vectorstore(self, value: Chroma) -> None:
        self._vectorstore = value


class ReasoningChatOpenAI(ChatOpenAI):
    """ChatOpenAI that preserves the server's reasoning trace.

    langchain_openai deliberately drops non-standard response fields such as
    ``reasoning_content`` (see its module docstring), yet llama.cpp emits a
    reasoning model's thinking exactly there.  Stashing the deltas in
    ``additional_kwargs`` lets ``llm.chat()`` display the trace and tell "the
    whole completion budget went to thinking" apart from a genuinely empty
    reply.  ``message.content`` is unaffected, so tool-call parsing still works.
    """

    def _convert_chunk_to_generation_chunk(
        self, chunk, default_chunk_class, base_generation_info
    ):
        generation_chunk = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        if generation_chunk is None:
            return None
        choices = chunk.get("choices") or (chunk.get("chunk") or {}).get("choices") or []
        if not choices:
            return generation_chunk
        delta = choices[0].get("delta") or {}
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            generation_chunk.message.additional_kwargs["reasoning_content"] = reasoning
        return generation_chunk


def create_llm(
    model: str = config.LLM_MODEL,
    temperature: float = config.LLM_TEMPERATURE,
    max_tokens: int = config.LLM_MAX_TOKENS,
    reasoning_effort: str = config.REASONING_EFFORT,
) -> BaseChatModel:
    # llama.cpp reads top-level reasoning_effort and forwards it to the
    # chat template. The template default (xhigh) makes weaker models
    # loop on long generation tasks; medium keeps reasoning brief.
    # "none"/"off" omits it entirely (server default applies).
    extra: Dict[str, Any] = {}
    if reasoning_effort and reasoning_effort.lower() not in ("none", "off"):
        # Dedicated langchain-openai field (passed via model_kwargs it only
        # warns and gets extracted anyway); forwarded per request, and
        # llama.cpp passes it on to the chat template.
        extra["reasoning_effort"] = reasoning_effort.lower()
    return ReasoningChatOpenAI(
        model=model,
        base_url=config.LLM_BASE_URL,
        api_key=config.LLM_API_KEY,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=config.LLM_TIMEOUT,
        max_retries=2,
        **extra,
        # Ask the server for token usage on streamed responses
        # (stream_options: {include_usage: true}); without it the agent's
        # token stats, budget guard, and compression trigger never fire.
        stream_usage=True,
    )


def create_embedder(model: str = config.EMBED_MODEL) -> Embeddings:
    return HuggingFaceEmbeddings(model_name=model)


class CachingEmbeddings(Embeddings):
    """Wrap an embedder and cache embedding results to avoid recomputation."""

    def __init__(self, embedder: Embeddings, max_size: int = config.EMBED_CACHE_MAX) -> None:
        self._embedder = embedder
        self._max_size = max_size
        self._cache: Dict[str, List[float]] = {}

    def _key(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        uncached: List[str] = []
        indices: List[int] = []
        results: List[Optional[List[float]]] = [None] * len(texts)
        for i, text in enumerate(texts):
            key = self._key(text)
            if key in self._cache:
                results[i] = self._cache[key]
            else:
                uncached.append(text)
                indices.append(i)
        if uncached:
            cached_results = self._embedder.embed_documents(uncached)
            for idx, emb in zip(indices, cached_results):
                k = self._key(texts[idx])
                self._cache[k] = emb
                if len(self._cache) > self._max_size:
                    self._cache.pop(next(iter(self._cache)))
                results[idx] = emb
        return cast(List[List[float]], results)

    def embed_query(self, text: str) -> List[float]:
        key = self._key(text)
        if key in self._cache:
            return self._cache[key]
        result = self._embedder.embed_query(text)
        self._cache[key] = result
        if len(self._cache) > self._max_size:
            self._cache.pop(next(iter(self._cache)))
        return result


def create_vectorstore(embedder: Embeddings) -> Chroma:
    config.MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        embedding_function=embedder,
        persist_directory=str(config.MEMORY_DIR),
        collection_name="research_memory",
    )


def create_text_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )


def _messages_to_text(messages: Any) -> str:
    parts: List[str] = []
    for m in messages:
        content = getattr(m, "content", m)
        if isinstance(content, list):
            content = " ".join(
                c.get("text", "") if isinstance(c, dict) else str(c) for c in content
            )
        parts.append(str(content))
    return "\n".join(parts)


def count_tokens(embedder: Embeddings, text: str) -> int:
    """Estimate token count for a prompt using the embedder's tokenizer when
    available, falling back to a ~4 chars/token heuristic."""
    text = text or ""
    try:
        if hasattr(embedder, "encode"):
            return len(embedder.encode(text))  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        if hasattr(embedder, "tokenizer") and embedder.tokenizer is not None:  # type: ignore[attr-defined]
            return len(embedder.tokenizer.tokenize(text))  # type: ignore[attr-defined]
    except Exception:
        pass
    return max(1, len(text) // 4)


_tools: Optional[ResearchTools] = None
_tools_lock = threading.Lock()


def build_tools() -> ResearchTools:
    global _tools
    if _tools is not None:
        return _tools
    with _tools_lock:
        if _tools is not None:
            return _tools
        # Embedder/vectorstore build lazily on ResearchTools (first
        # memory/retrieval use), not at startup.
        _tools = ResearchTools(
            llm=create_llm(),
            text_splitter=create_text_splitter(),
        )
        return _tools


def _normalize_date_str(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        return datetime.fromisoformat(text).isoformat()
    except Exception:
        pass
    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, fmt).isoformat()
        except Exception:
            continue
    return None


def _days_to_timelimit(since_days: int) -> Optional[str]:
    """Map a `since_days` window to the DDG timelimit filter it implies."""
    if since_days <= 0:
        return None
    if since_days <= 1:
        return "d"
    if since_days <= 7:
        return "w"
    if since_days <= 30:
        return "m"
    return "y"


def _inject_date_filters(query: str, since_days: int = 0, date_from: Optional[str] = None, date_to: Optional[str] = None) -> str:
    tokens = []
    if since_days > 0 and not date_from:
        start = (datetime.now(timezone.utc) - timedelta(days=since_days)).date().isoformat()
        tokens.append(f"after:{start}")
    if date_from:
        tokens.append(f"after:{date_from}")
    if date_to:
        tokens.append(f"before:{date_to}")
    if not tokens:
        return query
    return f"{query} {' '.join(tokens)}"


# ddgs' "lite" backend returns relative redirect paths ("/go/v1/<token>")
# instead of absolute URLs, and "auto" sometimes selects it. Those URLs are
# unfetchable (fetch_url only accepts http/https), so "html" is tried first;
# "lite" stays as a last resort because its titles/snippets are still useful.
_DDG_BACKENDS = ("html", "auto", "lite")


def _ddg_text(
    search: DDGS, query: str, max_results: int, timelimit: Optional[str]
) -> List[Dict[str, Any]]:
    kwargs: Dict[str, Any] = {"safesearch": "off", "max_results": max_results}
    if timelimit:
        kwargs["timelimit"] = timelimit
    last_exc: Optional[Exception] = None
    for backend in _DDG_BACKENDS:
        for attempt in range(config.SEARCH_ATTEMPTS):
            try:
                return list(search.text(query, backend=backend, **kwargs))
            except Exception as exc:  # noqa: BLE001 - retry, then next backend
                last_exc = exc
                if isinstance(exc, _DDG_TIMEOUTS):
                    # A connection-level timeout means the host is unreachable;
                    # the other backends use the same host, so retrying just
                    # burns another timeout before the Bing fallback.
                    raise
                if attempt + 1 < config.SEARCH_ATTEMPTS:
                    # DDG throttles per IP and reports it as "No results
                    # found."; a short pause before the retry usually clears it.
                    time.sleep(config.SEARCH_RETRY_BACKOFF * (attempt + 1))
    assert last_exc is not None
    raise last_exc


# ---------------------------------------------------------------------------
# Bing fallback
#
# DuckDuckGo is unreachable from some networks: every request times out at the
# TCP level (not a "no results" throttle). Retrying it on every search would
# waste ~50 s per call, so a full failed cycle marks DDG down for a cooldown and
# the search goes to Bing's HTML results instead.
# ---------------------------------------------------------------------------

_ddg_down_until = 0.0
_ddg_down_lock = threading.Lock()


def _ddg_is_down() -> bool:
    with _ddg_down_lock:
        return time.monotonic() < _ddg_down_until


def _mark_ddg_down() -> None:
    global _ddg_down_until
    with _ddg_down_lock:
        _ddg_down_until = time.monotonic() + config.SEARCH_FALLBACK_COOLDOWN


def _decode_bing_href(href: str) -> str:
    """Return the real URL from Bing's ``/ck/a?...&u=a1<base64>`` redirect."""
    href = html.unescape(href or "")
    if not href:
        return ""
    parsed = urllib.parse.urlparse(href)
    if parsed.netloc.endswith("bing.com") and parsed.path.startswith("/ck/"):
        target = urllib.parse.parse_qs(parsed.query).get("u", [""])[0]
        if not target.startswith("a1"):
            return ""
        payload = target[2:]
        payload += "=" * (-len(payload) % 4)
        try:
            return base64.urlsafe_b64decode(payload).decode("utf-8", "replace")
        except Exception:
            return ""
    return href if href.startswith(("http://", "https://")) else ""


class _BingParser(HTMLParser):
    """Extract organic results (``li.b_algo``) from a Bing results page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: List[Dict[str, str]] = []
        self._algo = 0
        self._in_h2 = False
        self._in_link = False
        self._in_caption = False
        self._href = ""
        self._title: List[str] = []
        self._snippet: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        attrs_dict = dict(attrs)
        classes = (attrs_dict.get("class") or "").split()
        if tag == "li" and "b_algo" in classes:
            self._algo += 1
            self._href = ""
            self._title = []
            self._snippet = []
        elif self._algo:
            if tag == "h2":
                self._in_h2 = True
            elif tag == "a" and self._in_h2 and not self._href:
                self._href = attrs_dict.get("href") or ""
                self._in_link = True
            elif tag == "div" and "b_caption" in classes:
                self._in_caption = True
            elif tag == "p" and ("b_lineclamp" in classes or self._in_caption):
                self._in_caption = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "a":
            self._in_link = False
        elif tag == "h2":
            self._in_h2 = False
        elif tag == "p" and self._in_caption:
            self._in_caption = False
        elif tag == "li" and self._algo:
            url = _decode_bing_href(self._href)
            if url:
                self.results.append(
                    {
                        "url": url,
                        "title": " ".join("".join(self._title).split()),
                        "snippet": " ".join("".join(self._snippet).split()),
                    }
                )
            self._algo = max(0, self._algo - 1)
            self._in_caption = False

    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._title.append(data)
        elif self._in_caption:
            self._snippet.append(data)


def _bing_text(
    query: str, max_results: int, timelimit: Optional[str] = None
) -> List[Dict[str, str]]:
    # Without an explicit market, Bing sometimes answers from a regional
    # "news" index that ignores the actual query terms.
    params: Dict[str, str] = {
        "q": query,
        "count": str(max(10, max_results)),
        "mkt": "en-US",
        "setlang": "en-us",
    }
    # Bing freshness filters: ez1 = past day, ez2 = past week, ez3 = past month.
    freshness = {"d": "ez1", "w": "ez2", "m": "ez3"}.get(timelimit or "")
    if freshness:
        params["filters"] = f'ex1:"{freshness}"'
    url = f"https://www.bing.com/search?{urllib.parse.urlencode(params)}"
    headers = {
        "User-Agent": _BROWSER_UA,
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    last_error: Optional[Exception] = None
    for attempt in range(config.SEARCH_ATTEMPTS):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=config.REQUEST_TIMEOUT) as resp:
                page = resp.read().decode("utf-8", "replace")
            parser = _BingParser()
            parser.feed(page)
            if parser.results:
                return parser.results[:max_results]
            last_error = None
        except Exception as exc:  # noqa: BLE001 - retry, then give up
            last_error = exc
        if attempt + 1 < config.SEARCH_ATTEMPTS:
            # Bing sometimes answers a burst with a challenge page (no
            # li.b_algo); a short pause usually clears it.
            time.sleep(config.SEARCH_RETRY_BACKOFF * (attempt + 1))
    if last_error is not None:
        raise last_error
    return []


def _you_text(
    query: str, max_results: int, timelimit: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Query the You.com Search API and normalize its web results."""
    if not config.YDC_API_KEY:
        raise RuntimeError("YDC_API_KEY is not set")
    payload: Dict[str, Any] = {
        "query": query,
        "count": max(1, min(max_results, 100)),
        "extraction": {"extraction_mode": "highlights"},
    }
    freshness = {"d": "day", "w": "week", "m": "month", "y": "year"}.get(
        timelimit or ""
    )
    if freshness:
        payload["freshness"] = freshness
    req = urllib.request.Request(
        config.YDC_SEARCH_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "X-API-Key": config.YDC_API_KEY,
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": _BROWSER_UA,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=config.REQUEST_TIMEOUT) as resp:
        data = json.loads(resp.read().decode("utf-8", "replace"))
    items = ((data.get("results") or {}).get("web")) or []
    results: List[Dict[str, Any]] = []
    for item in items:
        url = str(item.get("url") or "")
        if not url.startswith(("http://", "https://")):
            continue
        # `description` is a short abstract; highlights are the extracted
        # passages. The agent auto-fetches the page anyway, so keep the snippet
        # short and retain the highlights as a fetch-failure fallback.
        highlights = (item.get("contents") or {}).get("highlights") or []
        highlight_text = "\n\n".join(str(h) for h in highlights if h).strip()
        snippet = item.get("description") or ""
        if not snippet:
            snippet = highlight_text
        results.append(
            {
                "url": url,
                "title": str(item.get("title") or "").strip(),
                "snippet": str(snippet).strip()[: config.SEARCH_HIGHLIGHT_CHARS],
                "highlights": highlight_text[: config.SEARCH_HIGHLIGHT_CHARS],
                "published_at": _normalize_date_str(item.get("page_age")),
            }
        )
    return results


def dedupe_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Drop repeated pages (same normalized URL or same non-empty title)."""
    seen_urls: set = set()
    seen_titles: set = set()
    unique: List[Dict[str, Any]] = []
    for item in results:
        url = str(item.get("url") or "")
        key = normalize_url(url) if url.startswith(("http://", "https://")) else ""
        if key:
            if key in seen_urls:
                continue
            seen_urls.add(key)
        title = str(item.get("title") or "").strip().lower()
        if len(title) >= 10:
            if title in seen_titles:
                continue
            seen_titles.add(title)
        unique.append(item)
    return unique


def domain_matches(domain: str, suffix: str) -> bool:
    """True when ``domain`` equals ``suffix`` or is a subdomain of it.

    Plain substring matching false-positives ("x.com" in "phoenix.com",
    "nature.com" in "fakenature.com"); require a label boundary.
    """
    domain = (domain or "").lower()
    suffix = (suffix or "").lower()
    return domain == suffix or domain.endswith("." + suffix)


def rank_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Stable-sort preferred domains first, preserving provider order otherwise."""
    def rank(item: Dict[str, Any]) -> int:
        url = str(item.get("url") or "")
        domain = (urllib.parse.urlparse(url).hostname or "").lower()
        return 0 if any(domain_matches(domain, pref) for pref in config.PREFERRED_DOMAINS) else 1

    return sorted(results, key=rank)


@traceable(run_type="tool", name="Web Search")
def run_web_search(
    query: str,
    max_results: int,
    since_days: int = 0,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    time_limit: Optional[str] = None,
) -> List[Dict[str, str]]:
    # A `since_days` window only takes effect through the engine's own time
    # filter (timelimit/freshness); an "after:" operator in the query text is
    # ignored by DDG and can leave the search unfiltered (stale results).
    effective_limit = time_limit or _days_to_timelimit(since_days)
    search_query = _inject_date_filters(
        query,
        since_days=0 if effective_limit else since_days,
        date_from=date_from,
        date_to=date_to,
    )

    # Provider order: You.com (when a key is configured) -> DuckDuckGo ->
    # Bing. SEARCH_PROVIDER=you makes You.com the only backend; `ddg` skips it.
    provider = config.SEARCH_PROVIDER
    if provider in ("auto", "you"):
        if config.YDC_API_KEY:
            try:
                you_results = _you_text(search_query, max_results, effective_limit)
            except Exception:
                if provider == "you":
                    raise
            else:
                if you_results or provider == "you":
                    you_results = rank_results(dedupe_results(you_results))
                    traffic.log(
                        "search", provider="you", query=search_query,
                        count=len(you_results),
                    )
                    return you_results[:max_results]
        elif provider == "you":
            raise RuntimeError("SEARCH_PROVIDER=you but YDC_API_KEY is not set")

    search = _get_ddg_session()
    results: List[Dict[str, Any]] = []
    ddg_error: Optional[Exception] = None
    provider_used = "ddg"
    if config.SEARCH_FALLBACK and _ddg_is_down():
        # A previous DDG cycle already timed out; go straight to the fallback.
        pass
    else:
        try:
            results = _ddg_text(search, search_query, max_results, effective_limit)
        except Exception as exc:  # noqa: BLE001 - fall through to Bing
            ddg_error = exc
            if config.SEARCH_FALLBACK:
                _mark_ddg_down()
    if not results and config.SEARCH_FALLBACK:
        provider_used = "bing"
        try:
            results = _bing_text(search_query, max_results, effective_limit)
        except Exception:
            if ddg_error is not None:
                raise ddg_error
            raise
    if ddg_error is not None and not results:
        raise ddg_error
    cleaned = []
    for item in results:
        url = str(item.get("href") or item.get("url") or "")
        # A relative/redirect link cannot be fetched. Keep the result for its
        # title and snippet, but blank the URL so auto-fetch skips it instead
        # of burning a slot on a guaranteed failure.
        if not url.lower().startswith(("http://", "https://")):
            url = ""
        cleaned.append(
            {
                "url": url,
                "title": item.get("title", "").strip(),
                "snippet": item.get("body") or item.get("snippet", ""),
                "published_at": _normalize_date_str(
                    item.get("date")
                    or item.get("published")
                    or item.get("published_at")
                    or item.get("year")
                ),
            }
        )
    cleaned = rank_results(dedupe_results(cleaned))
    traffic.log(
        "search", provider=provider_used, query=search_query, count=len(cleaned)
    )
    return cleaned[:max_results]


# Older imports and docs used this name; keep it working.
run_ddg_search = run_web_search


def _parse_reddit_json(raw: str, url: str) -> Tuple[str, str]:
    """Parse reddit's ``.json`` response into (text, title)."""
    data = json.loads(raw)
    parts: List[str] = []
    title = url
    if isinstance(data, list):
        items = [i for i in data if isinstance(i, dict)]
    elif isinstance(data, dict):
        items = [data]
    else:
        items = []
    for item in items:
        children = (item.get("data") or {}).get("children") or []
        for child in children:
            d = (child.get("data") or {}) if isinstance(child, dict) else {}
            if d.get("title"):
                title = d["title"]
            text = d.get("selftext") or d.get("body")
            if text:
                parts.append(text)
    return "\n\n".join(p for p in parts if p), title


try:  # optional: brotli ("br") decompression; gzip/deflate always work
    import brotli  # type: ignore

    _ACCEPT_ENCODING = "gzip, deflate, br"
except ImportError:
    brotli = None  # type: ignore
    _ACCEPT_ENCODING = "gzip, deflate"

_BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)


def _download(url: str, timeout: int) -> Tuple[bytes, str]:
    """Download a URL and return (decompressed body, content type).

    trafilatura's own fetch_url returns the compressed body undecoded for
    some sites, so extraction fails with "page content could not be
    parsed".  Download ourselves with a browser UA and decompress
    gzip/br/deflate before handing the HTML to trafilatura.  The content type
    is returned so PDF responses can be routed to a PDF reader.
    """
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _BROWSER_UA,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": _ACCEPT_ENCODING,
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        final_url = resp.geturl()
        if config.BLOCK_PRIVATE_URLS and not is_safe_public_url(final_url):
            raise ValueError("redirected to a private or non-public address")
        raw = resp.read()
        enc = (resp.headers.get("Content-Encoding") or "").lower()
        content_type = resp.headers.get("Content-Type") or ""
    if "gzip" in enc:
        raw = gzip.decompress(raw)
    elif "br" in enc and brotli is not None:
        raw = brotli.decompress(raw)
    elif "deflate" in enc:
        raw = zlib.decompress(raw)
    return raw, content_type


def _extract_pdf_text(raw: bytes) -> str:
    """Extract text from a PDF body. Imported lazily so a missing pypdf only
    breaks PDF fetching, not HTML fetching."""
    import io

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw))
    return "\n\n".join((page.extract_text() or "") for page in reader.pages)


def _extract_html(html: str, url: str) -> Tuple[Optional[str], str]:
    """Extract title + markdown text, or (None, error message)."""
    text = trafilatura.extract(
        html,
        output_format="markdown",
        favor_precision=False,
        include_comments=False,
        # Specs, prices and benchmarks live in tables; without this they
        # are silently dropped from the extracted text.
        include_tables=True,
    )
    if not text:
        return None, "extraction failed (page content could not be parsed)"
    metadata = trafilatura.extract_metadata(html)
    title = (metadata.title.strip() if metadata and metadata.title else None) or url
    return title, strip_invisible(text)


def _reader_fetch(url: str, timeout: int) -> Optional[Tuple[str, str]]:
    """Fetch through a reader proxy (r.jina.ai) when extraction fails."""
    base = (config.FETCH_READER_PROXY or "").strip()
    if not base:
        return None
    if not base.endswith("/"):
        base += "/"
    try:
        raw, _ = _download(f"{base}{url}", timeout)
    except Exception:
        return None
    payload = raw.decode("utf-8", "replace")
    match = re.search(r"(?m)^Title:\s*(.+)$", payload)
    title = match.group(1).strip() if match else url
    marker = "Markdown Content:"
    index = payload.find(marker)
    body = payload[index + len(marker) :] if index != -1 else payload
    body = strip_invisible(body).strip()
    if not body:
        return None
    if len(body) > config.MAX_PAGE_CHARS:
        body = body[: config.MAX_PAGE_CHARS]
    return title, body


@traceable(run_type="retriever", name="Fetch URL")
def fetch_url(url: str, timeout: int = config.REQUEST_TIMEOUT) -> Optional[Tuple[str, str]]:
    """Fetch ``url`` and return (title, text), cached for FETCH_CACHE_TTL.

    Only http/https URLs are fetched: the model picks the URLs, and urllib
    would happily read ``file://`` paths off the user's disk.  Failures are
    cached too (negative cache) so a dead URL is not retried every step.
    """
    if not url.lower().startswith(("http://", "https://")):
        return ("error", "unsupported URL scheme (http and https only)")
    if config.FETCH_CACHE_TTL > 0:
        with _fetch_cache_lock:
            hit = _fetch_cache.get(url)
        if hit:
            ts, cached = hit
            ttl = config.FETCH_CACHE_TTL
            if cached is None or (
                isinstance(cached, tuple) and cached[0] == "error"
            ):
                ttl = min(ttl, config.FETCH_ERROR_CACHE_TTL)
            if ttl > 0 and time.time() - ts < ttl:
                return cached
    result = _fetch_url_uncached(url, timeout)
    if config.FETCH_CACHE_TTL > 0:
        is_error = result is None or (
            isinstance(result, tuple) and result[0] == "error"
        )
        if not is_error or config.FETCH_ERROR_CACHE_TTL > 0:
            with _fetch_cache_lock:
                _fetch_cache[url] = (time.time(), result)
                while len(_fetch_cache) > config.FETCH_CACHE_MAX:
                    _fetch_cache.pop(next(iter(_fetch_cache)))
    return result


def _fetch_url_uncached(url: str, timeout: int) -> Optional[Tuple[str, str]]:
    if config.BLOCK_PRIVATE_URLS and not is_safe_public_url(url):
        return ("error", "blocked URL (private or non-public address)")

    # Reddit blocks scrapers; use the JSON endpoint instead.
    host = urllib.parse.urlparse(url).netloc.lower()
    if host == "reddit.com" or host.endswith(".reddit.com"):
        try:
            sep = "&" if "?" in url else "?"
            json_url = f"{url}{sep}.json"
            with urllib.request.urlopen(json_url, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            text, title = _parse_reddit_json(raw, url)
            if not text:
                return ("error", "extraction failed (reddit JSON could not be parsed)")
            text = strip_invisible(text)
            if len(text) > config.MAX_PAGE_CHARS:
                text = text[: config.MAX_PAGE_CHARS]
            return (title, text)
        except Exception as exc:
            return ("error", f"network error: {type(exc).__name__}: {exc}")

    try:
        raw, content_type = _download(url, timeout)
    except Exception as exc:
        proxied = _reader_fetch(url, timeout)
        if proxied:
            return proxied
        return ("error", f"network error: {type(exc).__name__}: {exc}")

    is_pdf = "pdf" in content_type.lower() or url.lower().split("?")[0].endswith(".pdf")
    if is_pdf:
        try:
            text = strip_invisible(_extract_pdf_text(raw))
        except Exception as exc:
            return ("error", f"pdf extraction failed: {type(exc).__name__}: {exc}")
        if not text.strip():
            return ("error", "extraction failed (pdf has no extractable text)")
        title = url
    else:
        html = raw.decode("utf-8", errors="replace")
        if not html.strip():
            proxied = _reader_fetch(url, timeout)
            if proxied:
                return proxied
            return ("error", "no content downloaded (empty response or blocked by server)")
        title, text = _extract_html(html, url)
        if text is None or not text.strip():
            proxied = _reader_fetch(url, timeout)
            if proxied:
                return proxied
            return ("error", title or "extraction failed")

    if len(text) > config.MAX_PAGE_CHARS:
        text = text[: config.MAX_PAGE_CHARS]
    return (title, text)


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _repair_json_escapes(s: str) -> str:
    """Escape backslashes that aren't valid JSON escapes (e.g. in JS code
    like \\' or \\d inside a content string), which strict json.loads
    rejects. Valid escapes are left untouched via the negative lookahead."""
    return re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", s)


def _close_json(s: str) -> Optional[str]:
    """Append missing closing braces/brackets if `s` is only trivially
    incomplete (model stopped a brace or two short, string already closed).
    Returns None when inside a string (truncated payload — caller handles
    that as failure) or when closers are many/mismatched."""
    stack: list[str] = []
    in_str = False
    esc = False
    for ch in s:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if not stack:
                return None
            opening = stack.pop()
            if (opening == "{") != (ch == "}"):
                return None
    if in_str or esc or not stack or len(stack) > 4:
        return None
    closers = "".join("}" if c == "{" else "]" for c in reversed(stack))
    return s + closers


def _loads_json_loose(s: str):
    """json.loads tolerant of the malformations weak local models emit in
    tool-call payloads: literal control chars, invalid escapes, and a
    missing final brace or two. Raises ValueError if still unparseable."""
    variants = [s]
    repaired = _repair_json_escapes(s)
    if repaired != s:
        variants.append(repaired)
    closed = _close_json(s)
    if closed:
        variants.append(closed)
        repaired_closed = _repair_json_escapes(closed)
        if repaired_closed != closed:
            variants.append(repaired_closed)
    last_exc: Optional[Exception] = None
    for variant in variants:
        for kw in ({}, {"strict": False}):
            try:
                return json.loads(variant, **kw)
            except Exception as exc:
                last_exc = exc
    raise ValueError(f"unparseable JSON: {last_exc}")


def _extract_json_object(text: str) -> Optional[dict]:
    """Best-effort extraction of the first JSON object from an LLM response.

    Handles the common cases where the model wraps JSON in markdown code
    fences (```json ... ```) or emits prose around it. Returns None if no
    balanced JSON object can be found.
    """
    if not text:
        return None
    cleaned = text.strip()
    # Strip markdown code fences if present.
    if cleaned.startswith("```"):
        # drop the opening fence line (``` or ```json)
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[: -3]
        cleaned = cleaned.strip()
    # Try direct parse first.
    try:
        return _loads_json_loose(cleaned)
    except Exception:
        pass
    # Find the first balanced {...} / [...] span, tolerating prose before it.
    starts = [i for i in (cleaned.find("{"), cleaned.find("[")) if i != -1]
    if not starts:
        return None
    start = min(starts)
    stack: list[str] = []
    in_str = False
    esc = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if not stack:
                break
            opening = stack.pop()
            if (opening == "{") != (ch == "}"):
                break  # mismatched closer — not a clean candidate
            if not stack:
                candidate = cleaned[start : i + 1]
                try:
                    return _loads_json_loose(candidate)
                except Exception:
                    return None
    # Unbalanced to EOF (e.g. prose + fenced JSON missing its outer
    # brace): if we're not mid-string, the rest is the candidate and
    # loose parsing repairs the missing closers.
    if stack and not in_str:
        candidate = cleaned[start:].rstrip()
        if candidate.endswith("```"):
            candidate = candidate[:-3].rstrip()
        try:
            return _loads_json_loose(candidate)
        except Exception:
            return None
    return None


def cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
