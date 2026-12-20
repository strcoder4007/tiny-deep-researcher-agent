from research_agent import report


def test_slugify():
    assert report.slugify("What is Python 3.15?!") == "what-is-python-3-15"
    assert report.slugify("") == "run"


def test_render_report_contains_answer_and_references():
    result = {
        "query": "Test query",
        "answer": "The answer.",
        "model": "test-model",
        "tokens": 123,
        "errors": [],
        "references": [
            {"url": "https://example.com/a", "title": "Example", "verified": True}
        ],
        "steps": [
            {
                "tool": "web_search",
                "result": [
                    {"url": "https://example.com/a", "title": "Example"}
                ],
            }
        ],
    }
    text = report.render_report(result)
    assert text.startswith("---\n")
    assert "query: \"Test query\"" in text
    assert "# Test query" in text
    assert "The answer." in text
    assert "## References" in text
    assert "## Sources consulted" in text


def test_write_report(tmp_path):
    result = {"query": "q", "answer": "a", "steps": [], "errors": []}
    path = report.write_report(result, str(tmp_path / "out.md"))
    assert path.exists()
    assert "a" in path.read_text()


def test_default_report_dir_is_workspace():
    from pathlib import Path

    from research_agent import config

    workspace = Path(config.FILE_WORKSPACE_DIR).resolve()
    assert config.REPORT_DIR == workspace
    default = report.default_report_path("My query")
    assert default.parent == workspace
    assert default.name.startswith("my-query-")
