import base64
import json
from unittest.mock import patch

from research_agent import config
from research_agent.citations import normalize_url
from research_agent.tools import base


def test_normalize_url():
    a = normalize_url("https://www.Example.com/path/?utm_source=x&b=2#frag")
    b = normalize_url("https://example.com/path?b=2")
    assert a == b
    assert normalize_url("https://example.com/") == "https://example.com/"


def test_dedupe_by_url_and_title():
    results = [
        {"url": "https://example.com/a?utm_source=x", "title": "One"},
        {"url": "https://www.example.com/a", "title": "One again"},
        {"url": "https://other.com/x", "title": "A sufficiently long title"},
        {"url": "https://other2.com/y", "title": "A sufficiently long title"},
        {"url": "", "title": ""},
    ]
    unique = base.dedupe_results(results)
    assert len(unique) == 3
    assert unique[0]["url"].startswith("https://example.com")


def test_decode_bing_href():
    target = "https://example.com/article"
    token = "a1" + base64.urlsafe_b64encode(target.encode()).decode().rstrip("=")
    href = f"https://www.bing.com/ck/a?u={token}&ntb=1"
    assert base._decode_bing_href(href) == target
    assert base._decode_bing_href(target) == target


def test_bing_parser():
    target = "https://example.com/article"
    token = "a1" + base64.urlsafe_b64encode(target.encode()).decode().rstrip("=")
    html = f"""
    <html><body><ol>
      <li class="b_algo"><h2><a href="https://www.bing.com/ck/a?u={token}">
        Example Title</a></h2><div class="b_caption"><p>Example snippet.</p></div></li>
    </ol></body></html>
    """
    parser = base._BingParser()
    parser.feed(html)
    assert parser.results == [
        {"url": target, "title": "Example Title", "snippet": "Example snippet."}
    ]


class _FakeResponse:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode()

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_you_text_maps_results(monkeypatch):
    monkeypatch.setattr(config, "YDC_API_KEY", "test-key")
    payload = {
        "results": {
            "web": [
                {
                    "url": "https://example.com/a",
                    "title": "Example",
                    "description": "Short abstract",
                    "page_age": "2026-12-01T00:00:00",
                    "contents": {"highlights": ["Passage one", "Passage two"]},
                },
                {"url": "ftp://bad", "title": "skip"},
            ]
        }
    }
    with patch.object(base.urllib.request, "urlopen", return_value=_FakeResponse(payload)):
        results = base._you_text("q", 5)
    assert len(results) == 1
    assert results[0]["snippet"] == "Short abstract"
    assert "Passage one" in results[0]["highlights"]
    assert results[0]["published_at"].startswith("2026-12-01")


def test_web_search_batch_empty_queries():
    from research_agent.tools.web_search import web_search_batch

    result = web_search_batch([])
    assert result and "error" in result[0]


def test_web_search_batch_marks_failures(monkeypatch):
    from research_agent.tools import web_search

    monkeypatch.setattr(config, "FETCH_CONCURRENCY", 1)
    monkeypatch.setattr(
        web_search,
        "_search_cached",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    result = web_search.web_search_batch(["a", "b"])
    assert len(result) == 2
    assert all("error" in item for item in result)


def test_rank_prefers_preferred_domain(monkeypatch):
    monkeypatch.setattr(config, "PREFERRED_DOMAINS", ["python.org"])
    ranked = base.rank_results(
        [{"url": "https://other.com/x"}, {"url": "https://python.org/y"}]
    )
    assert ranked[0]["url"] == "https://python.org/y"


def test_rank_requires_domain_label_boundary(monkeypatch):
    monkeypatch.setattr(config, "PREFERRED_DOMAINS", ["python.org"])
    ranked = base.rank_results(
        [
            {"url": "https://fakepython.org/x"},
            {"url": "https://docs.python.org/y"},
        ]
    )
    assert ranked[0]["url"] == "https://docs.python.org/y"
