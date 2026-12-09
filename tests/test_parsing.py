from research_agent.agent import (
    _cap_initial_searches,
    _count_search_queries,
    _with_highlight_fallback,
)
from research_agent.llm import _parse_tool_calls, extract_final_answer


def test_parse_single_and_array():
    assert _parse_tool_calls('{"tool": "web_search", "args": {"query": "x"}}') == [
        {"tool": "web_search", "args": {"query": "x"}}
    ]
    calls = _parse_tool_calls(
        '[{"tool": "fetch_page", "args": {"url": "https://a.b"}},'
        ' {"tool": "web_search", "args": {"query": "y"}}]'
    )
    assert [c["tool"] for c in calls] == ["fetch_page", "web_search"]


def test_parse_flattened_args():
    calls = _parse_tool_calls('{"tool": "web_search", "query": "flat"}')
    assert calls == [{"tool": "web_search", "args": {"query": "flat"}}]


def test_parse_plain_text_is_not_a_call():
    assert _parse_tool_calls("The answer is 4.") is None


def test_extract_final_answer_prefers_payload():
    text = 'Prose answer.\n```json\n{"final_answer": "clean"}\n```'
    assert extract_final_answer(text) == "clean"
    assert extract_final_answer("no payload") is None


def test_cap_initial_searches_dedupes_and_trims():
    calls = [
        {"tool": "web_search", "args": {"query": "one"}},
        {"tool": "web_search", "args": {"query": "ONE"}},
        {"tool": "web_search", "args": {"query": "two"}},
        {"tool": "web_search", "args": {"query": "three"}},
        {"tool": "web_search", "args": {"query": "four"}},
        {"tool": "recall_memory", "args": {"query": "x"}},
    ]
    capped = _cap_initial_searches(calls, 2)
    assert _count_search_queries(capped) == 2
    assert capped[-1]["tool"] == "recall_memory"


def test_cap_batch_queries():
    calls = [
        {
            "tool": "web_search_batch",
            "args": {"queries": ["a", "a", "b", "c"]},
        }
    ]
    capped = _cap_initial_searches(calls, 2)
    assert capped[0]["args"]["queries"] == ["a", "b"]


def test_highlight_fallback_replaces_fetch_error():
    result = {"url": "https://x.test", "error": "blocked"}
    fallback = _with_highlight_fallback(
        "https://x.test", result, {"https://x.test": "extracted passage"}
    )
    assert fallback["text"] == "extracted passage"
    assert fallback["source"] == "search-highlights"
    assert _with_highlight_fallback("https://x.test", result, {}) is result


def test_parse_missing_outer_brace_repaired():
    # Model stopped one closing brace short (complete string, outer
    # object never closed) — the snake.html failure mode.
    calls = _parse_tool_calls(
        '{"tool": "write_file", "args": {"path": "s.html", "content": "</html>"}'
    )
    assert calls == [
        {"tool": "write_file", "args": {"path": "s.html", "content": "</html>"}}
    ]


def test_parse_invalid_escape_repaired():
    # JS code inside the JSON string with \' escapes (invalid JSON).
    payload = (
        r'{"tool": "write_file", "args": {"path": "s.js", '
        r'"content": "if (k === \'ArrowLeft\') go();"}}'
    )
    calls = _parse_tool_calls(payload)
    assert calls is not None
    assert "ArrowLeft" in calls[0]["args"]["content"]


def test_parse_literal_newline_in_string_repaired():
    calls = _parse_tool_calls(
        '{"tool": "write_file", "args": {"path": "s.txt", "content": "line1\nline2"}}'
    )
    assert calls is not None
    assert calls[0]["args"]["content"] == "line1\nline2"


def test_parse_truncated_mid_string_not_repaired():
    # Unterminated content string = truncated payload; must stay a
    # parse failure so the caller can retry with smaller chunks.
    assert (
        _parse_tool_calls(
            '{"tool": "write_file", "args": {"path": "s.html", "content": "<html><body>abc'
        )
        is None
    )
