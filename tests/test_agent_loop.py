"""Agent-loop regression tests for batch search handling and loop exits."""

from research_agent import agent, config, llm


def test_is_error_result():
    assert agent._is_error_result({"error": "boom"}) is True
    assert agent._is_error_result([]) is True
    assert agent._is_error_result([{"error": "a"}, {"error": "b"}]) is True
    assert agent._is_error_result([{"error": "a"}, {"url": "https://x.com"}]) is False
    assert agent._is_error_result({"url": "https://x.com", "text": "ok"}) is False


def test_search_result_groups():
    batch = [
        {"url": "https://a.com/1", "query": "q1"},
        {"url": "https://a.com/2", "query": "q1"},
        {"url": "https://b.com/1", "query": "q2"},
    ]
    groups = agent._search_result_groups("web_search_batch", batch)
    assert [[i["url"] for i in g] for g in groups] == [
        ["https://a.com/1", "https://a.com/2"],
        ["https://b.com/1"],
    ]
    single = [{"url": "https://a.com/1"}]
    assert agent._search_result_groups("web_search", single) == [single]
    assert agent._search_result_groups("fetch_page", {"url": "x"}) == []


class _FakeTools:
    llm = object()
    text_splitter = None


def test_finalize_step_empty_answer_records_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "TRAFFIC_LOG", False)
    monkeypatch.setattr(config, "CITATION_CHECK", False)
    monkeypatch.setattr(llm, "build_system_prompt", lambda *a, **k: "sys")

    text = '```json\n{"tool": "web_search", "args": {"query": "x"}}\n```'
    calls = [{"tool": "web_search", "args": {"query": "x"}}]
    info = {
        "elapsed": 0.1,
        "tokens": 10,
        "prompt_tokens": 5,
        "ttft": 0.0,
        "streamed": False,
    }
    monkeypatch.setattr(llm, "chat", lambda *a, **k: (text, calls, info))

    result = agent.run("q", tools=_FakeTools(), max_steps=1, verbose=False, stream_final=False)

    assert result["answer"] == ""
    assert any("finalize step produced no answer" in e for e in result["errors"])
