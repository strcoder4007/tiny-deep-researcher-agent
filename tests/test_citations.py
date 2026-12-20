from research_agent import citations


def test_extract_urls_strips_punctuation_and_dedupes():
    text = (
        "See https://example.com/a?utm_source=x. Also "
        "(https://example.com/a) and https://other.com/b, done."
    )
    urls = citations.extract_urls(text)
    assert urls == ["https://example.com/a?utm_source=x", "https://other.com/b"]


def test_extract_urls_keeps_balanced_parentheses():
    text = "[Python](https://en.wikipedia.org/wiki/Python_(programming_language))"
    assert citations.extract_urls(text) == [
        "https://en.wikipedia.org/wiki/Python_(programming_language)"
    ]


def test_collect_sources_from_steps():
    steps = [
        {
            "tool": "web_search",
            "result": [
                {"url": "https://www.example.com/a", "title": "A"},
                {"url": "https://other.com/b", "title": ""},
            ],
        },
        {
            "tool": "fetch_page",
            "result": {"url": "https://example.com/a", "title": "A again", "text": "..."},
        },
    ]
    sources = citations.collect_sources(steps)
    assert [s["url"] for s in sources] == [
        "https://www.example.com/a",
        "https://other.com/b",
    ]


def test_collect_sources_from_batch_and_fetch_pages():
    steps = [
        {
            "tool": "web_search_batch",
            "result": [
                {"url": "https://a.com/1", "title": "A", "query": "q1"},
                {"url": "https://b.com/2", "title": "B", "query": "q2"},
            ],
        },
        {
            "tool": "fetch_pages",
            "result": [
                {"url": "https://c.com/3", "title": "C", "text": "..."},
            ],
        },
    ]
    sources = citations.collect_sources(steps)
    assert [s["url"] for s in sources] == [
        "https://a.com/1",
        "https://b.com/2",
        "https://c.com/3",
    ]


def test_build_references_prefers_cited_urls():
    sources = [{"url": "https://example.com/a", "title": "Example A"}]
    block, refs = citations.build_references(
        "Claim [source](https://example.com/a).", sources, {"https://example.com/a": True}
    )
    assert "## References" in block
    assert "Example A" in block
    assert "verified" in block
    assert refs[0]["verified"] is True


def test_build_references_falls_back_to_sources():
    sources = [{"url": "https://example.com/a", "title": "Example A"}]
    block, refs = citations.build_references("No links here.", sources, {})
    assert "https://example.com/a" in block
    assert len(refs) == 1


def test_finalize_answer_replaces_model_sources(monkeypatch):
    sources = [{"url": "https://example.com/a", "title": "A"}]
    monkeypatch.setattr(citations, "check_sources", lambda urls: {u: True for u in urls})
    answer = "Body.\n\n## Sources\n1. https://example.com/a"
    result, refs, block = citations.finalize_answer(answer, [])
    assert "## References" in result
    assert "## Sources" not in result
    assert result.lower().count("## references") == 1
    assert refs


def test_finalize_answer_appends_once(monkeypatch):
    steps = [
        {"tool": "fetch_page", "result": {"url": "https://example.com/a", "title": "A"}}
    ]
    monkeypatch.setattr(citations, "check_sources", lambda urls: {u: True for u in urls})
    answer, refs, block = citations.finalize_answer("Answer.", steps)
    assert "## References" in answer
    assert refs and block
    again, _, _ = citations.finalize_answer(answer, steps)
    assert again.lower().count("## references") == 1
