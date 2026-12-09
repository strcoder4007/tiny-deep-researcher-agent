from research_agent import config
from research_agent.tools import base


def test_reader_proxy_used_when_download_fails(monkeypatch):
    def fake_download(url, timeout):
        if url.startswith("https://r.jina.ai/"):
            return (
                b"Title: Example Domain\n\nMarkdown Content:\n\nRecovered body",
                "text/plain",
            )
        raise OSError("blocked by network")

    monkeypatch.setattr(config, "BLOCK_PRIVATE_URLS", False)
    monkeypatch.setattr(base, "_download", fake_download)
    title, text = base._fetch_url_uncached("https://example.com/p", 5)
    assert title == "Example Domain"
    assert "Recovered body" in text


def test_reader_proxy_parses_jina_payload():
    payload = b"Title: A page\nURL Source: https://x\n\nMarkdown Content:\n\nHello\xe2\x80\x8b world"
    # _reader_fetch expects _download; call the parser through it.
    original = base._download
    try:
        base._download = lambda url, timeout: (payload, "text/plain")
        title, text = base._reader_fetch("https://x", 5)
    finally:
        base._download = original
    assert title == "A page"
    assert text == "Hello world"
