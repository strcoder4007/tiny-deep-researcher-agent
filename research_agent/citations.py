"""Citation extraction, URL verification and reference rendering.

The final answer is free text, so references are built from the URLs the model
actually cites plus the sources the tools returned. Each URL is checked with a
HEAD request (GET fallback) and the result is appended as a References section.
"""
from __future__ import annotations

import re
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import config
from .security import is_safe_public_url

_URL_RE = re.compile(r"https?://[^\s<>\"'\]},]+", re.IGNORECASE)
_TRAILING = ".,;:!?*_`'\""
_TRACKING_PARAMS = {
    "gclid",
    "fbclid",
    "msclkid",
    "ref",
    "ref_src",
    "source",
    "spm",
}
_BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)


def normalize_url(url: str) -> str:
    """Canonical key for dedupe: lowercase host, no www/fragment/tracking."""
    try:
        parsed = urllib.parse.urlparse(url.strip())
    except ValueError:
        return url.strip().lower()
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    try:
        port = parsed.port
    except ValueError:
        port = None
    netloc = host if port in (None, 80, 443) else f"{host}:{port}"
    path = parsed.path.rstrip("/") or "/"
    query_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    query_pairs = [
        (k, v)
        for k, v in query_pairs
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_PARAMS
    ]
    return urllib.parse.urlunsplit(
        (parsed.scheme.lower(), netloc, path, urllib.parse.urlencode(query_pairs), "")
    )


def extract_urls(text: str) -> List[str]:
    """Return http(s) URLs in ``text``, de-duplicated and order-preserving."""
    seen: set = set()
    urls: List[str] = []
    for match in _URL_RE.finditer(text or ""):
        url = match.group(0).rstrip(_TRAILING)
        # Keep balanced parentheses (Wikipedia URLs) but drop the closing
        # parenthesis of a markdown link or surrounding prose.
        while url.endswith(")") and url.count(")") > url.count("("):
            url = url[:-1].rstrip(_TRAILING)
        key = normalize_url(url)
        if key in seen:
            continue
        seen.add(key)
        urls.append(url)
    return urls


def _hostname(url: str) -> str:
    try:
        return urllib.parse.urlparse(url).hostname or url
    except ValueError:
        return url


def collect_sources(steps: Iterable[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Collect ``{url,title}`` from web_search and fetch_page results."""
    seen: set = set()
    sources: List[Dict[str, str]] = []

    def add(url: Any, title: Any = "") -> None:
        url = str(url or "")
        if not url.lower().startswith(("http://", "https://")):
            return
        key = normalize_url(url)
        if key in seen:
            return
        seen.add(key)
        sources.append(
            {"url": url, "title": str(title or "").strip() or _hostname(url)}
        )

    for step in steps:
        tool = step.get("tool")
        result = step.get("result")
        if tool in ("web_search", "web_search_batch") and isinstance(result, list):
            for item in result:
                if isinstance(item, dict):
                    add(item.get("url"), item.get("title"))
        elif tool in ("fetch_page", "fetch_pages"):
            if isinstance(result, dict):
                add(result.get("url"), result.get("title"))
            elif isinstance(result, list):
                for item in result:
                    if isinstance(item, dict):
                        add(item.get("url"), item.get("title"))
    return sources


def _status_ok(code: int) -> bool:
    return 200 <= code < 400


def verify_url(url: str, timeout: int = config.CITATION_CHECK_TIMEOUT) -> bool:
    """HEAD the URL; fall back to a ranged GET for servers that reject HEAD."""
    if not url.lower().startswith(("http://", "https://")):
        return False
    if config.BLOCK_PRIVATE_URLS and not is_safe_public_url(url):
        return False
    headers = {"User-Agent": _BROWSER_UA, "Accept": "*/*"}
    try:
        req = urllib.request.Request(url, headers=headers, method="HEAD")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return _status_ok(resp.status)
    except urllib.error.HTTPError as exc:
        if exc.code not in (400, 403, 405, 501):
            return _status_ok(exc.code)
    except Exception:
        return False
    try:
        req = urllib.request.Request(
            url,
            headers={**headers, "Range": "bytes=0-0"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return _status_ok(resp.status)
    except Exception:
        return False


def check_sources(urls: List[str]) -> Dict[str, bool]:
    """Verify URLs concurrently and return ``{original_url: ok}``."""
    unique: List[str] = []
    seen: set = set()
    for url in urls:
        key = normalize_url(url)
        if key not in seen:
            seen.add(key)
            unique.append(url)
    unique = unique[: config.MAX_CITATION_URLS]
    if not unique:
        return {}
    with ThreadPoolExecutor(max_workers=min(8, len(unique))) as executor:
        results = list(executor.map(verify_url, unique))
    return dict(zip(unique, results))


def build_references(
    answer: str,
    sources: List[Dict[str, str]],
    checks: Optional[Dict[str, bool]] = None,
    limit: int = config.MAX_CITATION_URLS,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Build a References section from cited URLs (or the sources consulted)."""
    checks = checks or {}
    titles = {
        normalize_url(s["url"]): s.get("title") or _hostname(s["url"])
        for s in sources
    }
    chosen = extract_urls(answer)
    if not chosen:
        chosen = [s["url"] for s in sources]
    refs: List[Dict[str, Any]] = []
    seen: set = set()
    for url in chosen:
        key = normalize_url(url)
        if key in seen:
            continue
        seen.add(key)
        ok = checks.get(url)
        refs.append(
            {
                "url": url,
                "title": titles.get(key) or _hostname(url),
                "verified": ok,
            }
        )
        if len(refs) >= limit:
            break
    if not refs:
        return "", []
    lines = ["## References"]
    for i, ref in enumerate(refs, start=1):
        mark = "verified" if ref["verified"] else (
            "unreachable" if ref["verified"] is False else "unchecked"
        )
        icon = "✅" if ref["verified"] else ("⚠️" if ref["verified"] is False else "•")
        lines.append(f"{i}. [{ref['title']}]({ref['url']}) — {icon} {mark}")
    return "\n".join(lines), refs


def finalize_answer(
    answer: str,
    steps: Optional[Iterable[Dict[str, Any]]] = None,
    check: bool = True,
) -> Tuple[str, List[Dict[str, Any]], str]:
    """Append references to ``answer`` and return (answer, refs, block)."""
    if not answer:
        return answer, [], ""
    sources = collect_sources(steps or [])
    checks: Dict[str, bool] = {}
    if check and config.CITATION_CHECK:
        cited = extract_urls(answer)
        urls = cited or [s["url"] for s in sources]
        try:
            checks = check_sources(urls)
        except Exception:
            checks = {}
    block, refs = build_references(answer, sources, checks)
    if not block:
        return answer, [], ""
    # If the model already wrote a Sources/References section, replace it with
    # the checked one instead of appending a second list.
    body = answer.rstrip()
    lowered = body.lower()
    cut: Optional[int] = None
    for heading in ("\n## sources", "\n## references"):
        index = lowered.find(heading)
        if index != -1:
            cut = index if cut is None else min(cut, index)
    if cut is not None:
        body = body[:cut].rstrip()
    return f"{body}\n\n{block}\n", refs, block
