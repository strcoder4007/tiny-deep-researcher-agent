from pathlib import Path

import pytest

from research_agent import config
from research_agent.agent import _looks_like_failed_tool_call
from research_agent.tools.file_tools import (
    append_file,
    delete_file,
    edit_file,
    list_files,
    read_file,
    write_file,
)


@pytest.fixture()
def ws(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FILE_WORKSPACE_DIR", str(tmp_path))
    return tmp_path


def test_write_read_roundtrip(ws):
    result = write_file("sub/dir/hello.txt", "hello\nworld")
    assert result["path"] == "sub/dir/hello.txt"
    assert result["lines"] == 2
    assert (ws / "sub/dir/hello.txt").read_text() == "hello\nworld"

    got = read_file("sub/dir/hello.txt")
    assert got["content"] == "1|hello\n2|world"
    assert got["total_lines"] == 2
    assert got["start_line"] == 1 and got["end_line"] == 2


def test_read_pagination(ws):
    write_file("nums.txt", "\n".join(f"line{i}" for i in range(1, 11)))
    got = read_file("nums.txt", offset=3, limit=2)
    assert got["content"] == "3|line3\n4|line4"
    assert got["total_lines"] == 10
    assert got["start_line"] == 3 and got["end_line"] == 4


def test_read_char_cap(ws, monkeypatch):
    monkeypatch.setattr(config, "FILE_MAX_CHARS", 20)
    (ws / "long.txt").write_text("\n".join(["x" * 30] * 5))
    got = read_file("long.txt", limit=400)
    assert got["total_lines"] == 5
    assert got["end_line"] < got["total_lines"]


def test_traversal_blocked(ws, tmp_path):
    assert "escapes" in write_file("../escape.txt", "x")["error"]
    assert not (tmp_path.parent / "escape.txt").exists()
    assert "escapes" in write_file("/tmp/abs_escape_xyz.txt", "x").get("error", "")
    assert not Path("/tmp/abs_escape_xyz.txt").exists()
    # Absolute path INSIDE the workspace is fine.
    assert "error" not in write_file(str(ws / "inside.txt"), "ok")


def test_symlink_escape_blocked(ws, tmp_path):
    outside = tmp_path.parent / "outside_secret.txt"
    outside.write_text("secret")
    (ws / "link.txt").symlink_to(outside)
    assert "escapes" in read_file("link.txt")["error"]

    outdir = tmp_path.parent / "outdir"
    outdir.mkdir(exist_ok=True)
    (ws / "linkdir").symlink_to(outdir, target_is_directory=True)
    assert "escapes" in write_file("linkdir/evil.txt", "x")["error"]
    assert not (outdir / "evil.txt").exists()


def test_denied_secrets(ws):
    (ws / ".env").write_text("API_KEY=1")
    assert "denied" in read_file(".env")["error"]
    assert "denied" in write_file(".env", "x=1")["error"]
    assert "denied" in write_file("k.pem", "x")["error"]
    assert "denied" in write_file("id_rsa", "x")["error"]
    (ws / ".git").mkdir(exist_ok=True)
    (ws / ".git/config").write_text("[core]")
    assert "denied" in read_file(".git/config")["error"]


def test_edit_file(ws):
    write_file("a.txt", "one\ntwo\nthree")
    assert edit_file("a.txt", "two", "TWO")["replacements"] == 1
    assert (ws / "a.txt").read_text() == "one\nTWO\nthree"
    assert "not found" in edit_file("a.txt", "missing", "x")["error"]
    write_file("dup.txt", "dup\ndup")
    assert "occurs 2 times" in edit_file("dup.txt", "dup", "x")["error"]


def test_append_and_list(ws):
    append_file("log.txt", "first\n")
    append_file("log.txt", "second\n")
    assert (ws / "log.txt").read_text() == "first\nsecond\n"

    (ws / "a/c").mkdir(parents=True)
    (ws / "a/b.txt").write_text("b")
    (ws / "a/c/d.txt").write_text("d")
    (ws / ".git").mkdir(exist_ok=True)
    (ws / ".git/config").write_text("x")
    (ws / "node_modules").mkdir(exist_ok=True)
    (ws / "node_modules/x.js").write_text("x")

    listed = list_files(".")
    entries = listed["entries"]
    assert "a/" in entries
    assert "a/b.txt" in entries
    assert "a/c/d.txt" in entries
    assert "log.txt" in entries
    assert not any(e.startswith(".git") or e.startswith("node_modules") for e in entries)


def test_delete_file(ws):
    write_file("sub/keep.txt", "keep")
    write_file("sub/gone.txt", "delete me")
    result = delete_file("sub/gone.txt")
    assert result == {"path": "sub/gone.txt", "deleted": True}
    assert not (ws / "sub/gone.txt").exists()
    assert (ws / "sub/keep.txt").exists()

    assert "no such file" in delete_file("sub/gone.txt")["error"]
    assert "is a directory" in delete_file("sub")["error"]
    assert "escapes" in delete_file("../outside.txt")["error"]
    (ws / ".env").write_text("SECRET=1")
    assert "denied" in delete_file(".env")["error"]
    assert (ws / ".env").exists()


def test_binary_and_oversize_refused(ws, monkeypatch):
    (ws / "bin.dat").write_bytes(b"a\x00b\n")
    assert "binary" in read_file("bin.dat")["error"]
    monkeypatch.setattr(config, "FILE_MAX_WRITE_CHARS", 10)
    assert "too large" in write_file("big.txt", "x" * 20)["error"]


def test_missing_and_wrong_type(ws):
    assert "no such file" in read_file("nope.txt")["error"]
    assert "not a directory" in list_files("nope.txt")["error"]
    (ws / "somedir").mkdir()
    assert "is a directory" in write_file("somedir", "x")["error"]


def test_digest_exempts_file_reads():
    from langchain_core.messages import HumanMessage

    from research_agent.agent import _digest_old_messages

    read_msg = HumanMessage(
        content="Tool result (read_file):\n{'path': 'x', 'content': '1|a\\n2|b'}",
        additional_kwargs={"step": 1},
    )
    fetch_msg = HumanMessage(
        content="Tool result (fetch_page):\nfirst line\nsecond line",
        additional_kwargs={"step": 1},
    )
    _digest_old_messages([read_msg, fetch_msg], current_step=10)
    # read_file results stay verbatim (working data for coding loops);
    # ordinary tool results are still digested to a one-liner.
    assert read_msg.content.startswith("Tool result (read_file):\n{'path'")
    assert "second line" not in fetch_msg.content


def test_workspace_prefix_stripped(tmp_path, monkeypatch):
    # Models often write "workspace/x.txt" meaning the workspace root;
    # don't create a nested workspace/workspace/.
    root = tmp_path / "workspace"
    monkeypatch.setattr(config, "FILE_WORKSPACE_DIR", str(root))
    result = write_file("workspace/x.txt", "hi")
    assert "error" not in result
    assert (root / "x.txt").read_text() == "hi"
    assert not (root / "workspace").exists()


def test_looks_like_failed_tool_call():
    # Truncated mid-payload write_file (the snake-game failure mode).
    assert _looks_like_failed_tool_call(
        '```json\n{"tool": "write_file", "args": {"path": "x.html", "content": "abc'
    )
    assert _looks_like_failed_tool_call('{"tool": "read_file", "args": {"path": "x"')
    assert _looks_like_failed_tool_call('[{"tool": "read_file", "args": {}}')
    # Ordinary final answers must not be misclassified.
    assert not _looks_like_failed_tool_call("Hello! How can I help?")
    assert not _looks_like_failed_tool_call('{"answer": 42}')
    assert not _looks_like_failed_tool_call('```python\nprint("hi")\n```')
