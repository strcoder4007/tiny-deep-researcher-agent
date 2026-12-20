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


def test_parse_native_xml_tool_call():
    text = (
        "<tool_call>\n<function=read_file>\n<parameter=path>snake.html</parameter>\n"
        "</function>\n</tool_call>"
    )
    assert _parse_tool_calls(text) == [
        {"tool": "read_file", "args": {"path": "snake.html"}}
    ]


def test_parse_xml_typed_params():
    text = (
        "<tool_call><function=web_search><parameter=query>cats</parameter>"
        "<parameter=max_results>5</parameter></function></tool_call>"
    )
    assert _parse_tool_calls(text) == [
        {"tool": "web_search", "args": {"query": "cats", "max_results": 5}}
    ]


def test_parse_hybrid_fragment_from_traffic():
    # Exact malformation from a real run: JSON fragment inside XML tags,
    # with a stray second colon ("path": "snake.html").
    text = (
        '<tool_call>\n{"read_file": "path": "snake.html"}\n'
        "</parameter>\n</function>\n</tool_call>"
    )
    assert _parse_tool_calls(text) == [
        {"tool": "read_file", "args": {"path": "snake.html"}}
    ]


def test_parse_single_key_shorthand():
    assert _parse_tool_calls('{"read_file": {"path": "x.txt"}}') == [
        {"tool": "read_file", "args": {"path": "x.txt"}}
    ]


def test_failed_tool_call_detector_covers_xml():
    from research_agent.agent import _looks_like_failed_tool_call

    assert _looks_like_failed_tool_call(
        '<tool_call>\n{"read_file": "path": "x"}\n</tool_call>'
    )
    assert not _looks_like_failed_tool_call("The answer uses <tool_call> tags sometimes.")


def test_parse_prose_prefix_missing_outer_brace():
    # Exact shape of the failed simple-snake run: prose, then fenced
    # JSON missing its outer closing brace.
    text = (
        "I'll create a simple snake game and save it to the workspace.\n\n"
        '```json\n{"tool": "write_file", "args": {"path": "snake.html", '
        '"content": "<html></html>"}\n```'
    )
    assert _parse_tool_calls(text) == [
        {"tool": "write_file", "args": {"path": "snake.html", "content": "<html></html>"}}
    ]


def test_parse_prose_prefix_literal_newlines_missing_brace():
    text = (
        "Writing the file now.\n\n"
        '```json\n{"tool": "write_file", "args": {"path": "s.html", '
        '"content": "<html>\n</html>"}'
    )
    calls = _parse_tool_calls(text)
    assert calls is not None
    assert calls[0]["args"]["content"] == "<html>\n</html>"


def test_failed_detector_covers_prose_prefixed_fence():
    from research_agent.agent import _looks_like_failed_tool_call

    bad = 'Creating it now.\n\n```json\n{"tool": "write_file", "args": {"path": "x", "content": "abc'
    assert _looks_like_failed_tool_call(bad)
    assert not _looks_like_failed_tool_call(
        "Creating it now.\n\nHere is the result you asked for."
    )


def test_salvage_unescaped_quotes_and_missing_brace():
    # Write payload poisoned by raw double quotes inside the HTML content
    # (invalid JSON for any strict/loose parser), missing outer brace,
    # prose prefix — boundary salvage recovers path + full content.
    text = (
        "I'll create the game and save it now.\n\n```json\n"
        '{"tool": "write_file", "args": {"path": "s.html", '
        '"content": "<html>\\n<meta charset="UTF-8">\\n</html>"}'
    )
    calls = _parse_tool_calls(text)
    assert calls is not None
    assert calls[0]["tool"] == "write_file"
    assert calls[0]["args"]["path"] == "s.html"
    assert calls[0]["args"]["content"] == '<html>\n<meta charset="UTF-8">\n</html>'


def test_parse_xml_tagged_json_missing_outer_brace_and_stray_closers():
    # Exact shape from the snake.html run: prose, <tool_call> wrapping a JSON
    # payload missing its outer closing brace, then </parameter></function>.
    text = (
        "I have the full picture. I'll rewrite it.\n\n"
        '<tool_call>\n{"tool": "write_file", "args": {"path": "snake.html", '
        '"content": "<!DOCTYPE html>\\n</html>", "limit": 100000}\n'
        "</parameter>\n</function>\n</tool_call>"
    )
    calls = _parse_tool_calls(text)
    assert calls is not None
    assert calls[0]["tool"] == "write_file"
    assert calls[0]["args"]["path"] == "snake.html"
    assert calls[0]["args"]["content"] == "<!DOCTYPE html>\n</html>"
    assert calls[0]["args"]["limit"] == 100000


def test_salvage_xml_tagged_unescaped_quotes():
    text = (
        '<tool_call>\n{"tool": "write_file", "args": {"path": "s.html", '
        '"content": "<html>\\n<meta charset="UTF-8">\\n</html>"}\n'
        "</parameter>\n</function>\n</tool_call>"
    )
    calls = _parse_tool_calls(text)
    assert calls is not None
    assert calls[0]["tool"] == "write_file"
    assert calls[0]["args"]["content"] == '<html>\n<meta charset="UTF-8">\n</html>'


def test_salvage_refuses_mid_string_truncation():
    text = (
        '{"tool": "write_file", "args": {"path": "s.html", '
        '"content": "<html><head><title>Snake'
    )
    assert _parse_tool_calls(text) is None
