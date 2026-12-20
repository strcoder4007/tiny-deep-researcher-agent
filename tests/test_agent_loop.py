"""Agent-loop regression tests for batch search handling and loop exits."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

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


def test_is_follow_up_requires_deictic_or_phrase():
    assert agent._is_follow_up("and the price?") is True
    assert agent._is_follow_up("What about the specs?") is True
    assert agent._is_follow_up("What is its price?") is True
    assert agent._is_follow_up("Who is the president?") is False
    assert agent._is_follow_up("What is the capital of France?") is False
    assert agent._is_follow_up("tools for web scraping") is False


def test_recall_memory_inserted_before_current_query(monkeypatch):
    monkeypatch.setattr(
        agent.memory,
        "query_memory",
        lambda *a, **k: [{"content": "prior fact", "score": 0.9}],
    )
    messages = [
        SystemMessage(content="sys"),
        HumanMessage(content="old q"),
        AIMessage(content="old a"),
        HumanMessage(content="and the price?"),
    ]
    agent._maybe_recall_memory(messages, "and the price?", None)
    contents = [m.content for m in messages]
    assert contents[0] == "sys"
    assert contents[1] == "old q"
    assert contents[2] == "old a"
    assert "prior fact" in contents[3]
    assert contents[4] == "and the price?"


class _FakeTools:
    llm = object()
    text_splitter = None


class _FakeHistory:
    def __init__(self):
        self.added = []

    def messages(self):
        return []

    def add(self, query, answer):
        self.added.append((query, answer))


def test_run_emits_streaming_events(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config, "TRAFFIC_LOG", False)
    monkeypatch.setattr(config, "CITATION_CHECK", False)
    monkeypatch.setattr(config, "RESEARCH_ROUND_LIMIT", 5)
    monkeypatch.setattr(llm, "build_system_prompt", lambda *a, **k: "sys")

    info = {
        "elapsed": 0.1,
        "tokens": 10,
        "prompt_tokens": 5,
        "ttft": 0.0,
        "streamed": False,
    }
    responses = iter(
        [
            (
                '```json\n{"tool": "web_search", "args": {"query": "x"}}\n```',
                [{"tool": "web_search", "args": {"query": "x"}}],
                info,
            ),
            ("final answer", [], info),
        ]
    )

    def fake_chat(messages, llm, stream_final=False, on_event=None):
        text, calls, info = next(responses)
        if on_event is not None:
            on_event({"type": "reasoning", "delta": "thinking"})
            if not calls:
                on_event({"type": "text", "delta": text})
        return text, calls, info

    monkeypatch.setattr(llm, "chat", fake_chat)
    monkeypatch.setattr(
        agent,
        "get_tool",
        lambda name: {
            "fn": lambda **kwargs: {"ok": True},
            "schema": [],
        }
        if name in ("web_search", "fetch_page")
        else None,
    )

    events = []
    result = agent.run(
        "q",
        tools=_FakeTools(),
        max_steps=2,
        verbose=False,
        stream_final=True,
        on_event=events.append,
    )

    assert result["answer"] == "final answer"
    types = [event["type"] for event in events]
    assert "reasoning" in types
    assert "text" in types
    assert "tool_start" in types
    assert "tool_result" in types
    telemetry = result["telemetry"]
    assert telemetry["output_tokens"] == 5
    assert telemetry["prompt_tokens"] == 5
    assert telemetry["ttft"] == 0.0
    assert telemetry["tokens_per_second"] == 50.0
    assert result["context_used"] == 5
    assert result["context_total"] == config.LLM_NUM_CTX
    assert telemetry["context_used"] == 5
    assert telemetry["context_total"] == config.LLM_NUM_CTX


def test_final_telemetry_uses_generation_time():
    telemetry = agent._final_telemetry(
        {
            "tokens": 110,
            "prompt_tokens": 10,
            "elapsed": 2.2,
            "ttft": 0.2,
        },
        5.0,
    )
    assert telemetry["output_tokens"] == 100
    assert telemetry["ttft"] == 0.2
    assert telemetry["tokens_per_second"] == 50.0
    assert telemetry["run_elapsed"] == 5.0

    telemetry = agent._final_telemetry(
        {
            "tokens": 110,
            "prompt_tokens": 10,
            "completion_tokens": 100,
            "generation_time": 2.0,
            "elapsed": 2.6,
            "ttft": 0.2,
        },
        5.0,
    )
    assert telemetry["output_tokens"] == 100
    assert telemetry["generation_time"] == 2.0
    assert telemetry["tokens_per_second"] == 50.0


def test_tokens_per_second_helper():
    from research_agent import logutil

    assert logutil.tokens_per_second(100, 2.0, elapsed=5.0, ttft=0.5) == 50.0
    assert logutil.tokens_per_second(100, 0.0, elapsed=2.2, ttft=0.2) == 50.0
    assert logutil.tokens_per_second(0, 2.0) == 0.0
    assert logutil.tokens_per_second(100, 0.0, elapsed=0.5, ttft=0.5) == 0.0


def test_execute_tool_ignores_unknown_args(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FILE_WORKSPACE_DIR", str(tmp_path))
    name, result, errors, _ = agent._execute_tool(
        "write_file",
        {"path": "x.txt", "content": "hi", "limit": 200},
        1,
    )
    assert name == "write_file"
    assert errors == []
    assert "error" not in result
    assert (tmp_path / "x.txt").read_text() == "hi"


def test_server_history_and_query():
    from research_agent import server

    messages = [
        server.ChatMessage(role="user", text="old question"),
        server.ChatMessage(role="assistant", text="old answer"),
        server.ChatMessage(role="user", text="new question"),
    ]
    history, query = server._history_and_query(messages)
    assert query == "new question"
    assert len(history) == 1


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
    history = _FakeHistory()

    result = agent.run(
        "q",
        tools=_FakeTools(),
        max_steps=1,
        verbose=False,
        history=history,
        stream_final=False,
    )

    assert result["answer"] == ""
    assert any("finalize step produced no answer" in e for e in result["errors"])
    assert history.added == []
