import sys
import time
from pathlib import Path

import pytest

from research_agent import config, security
from research_agent.tools import code_sandbox


def test_request_approval_requires_handler_or_auto(monkeypatch):
    monkeypatch.setattr(config, "SANDBOX_APPROVAL", "ask")
    token = security.set_approval_handler(None)
    try:
        assert security.request_approval("run_python", {"code": "print(1)"}) is False
    finally:
        security.reset_approval_handler(token)

    token = security.set_approval_handler(lambda name, args: name == "run_shell")
    try:
        assert security.request_approval("run_python", {}) is False
        assert security.request_approval("run_shell", {}) is True
    finally:
        security.reset_approval_handler(token)

    monkeypatch.setattr(config, "SANDBOX_APPROVAL", "auto")
    token = security.set_approval_handler(None)
    try:
        assert security.request_approval("run_python", {}) is True
    finally:
        security.reset_approval_handler(token)


def test_run_python_denied_without_approval(monkeypatch):
    monkeypatch.setattr(config, "SANDBOX_APPROVAL", "ask")
    token = security.set_approval_handler(None)
    try:
        assert code_sandbox.run_python("print(1)") == {
            "error": "execution denied by user"
        }
    finally:
        security.reset_approval_handler(token)


def test_run_process_truncates_output():
    result = code_sandbox._run_process(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.write('a'*5000); sys.stderr.write('b'*5000)",
        ],
        cwd=".",
        env={"PATH": "/usr/bin:/bin"},
        timeout=5,
        max_chars=100,
    )
    assert result["stdout"].startswith("a" * 100)
    assert result["stdout"].endswith("[truncated]")
    assert result["stderr"].startswith("b" * 100)
    assert result["stderr"].endswith("[truncated]")
    assert len(result["stdout"]) < 200


def test_run_process_timeout_kills():
    started = time.monotonic()
    result = code_sandbox._run_process(
        [sys.executable, "-c", "import time; time.sleep(5); print('late')"],
        cwd=".",
        env={"PATH": "/usr/bin:/bin"},
        timeout=0.3,
        max_chars=100,
    )
    assert result["timed_out"] is True
    assert "timed out" in result["error"]
    assert time.monotonic() - started < 3


def test_list_artifacts_excludes_internal_files(tmp_path):
    workspace = tmp_path
    outdir = workspace / "outputs" / "run1"
    (outdir / "sub").mkdir(parents=True)
    (outdir / "a.txt").write_text("a")
    (outdir / "_snippet.py").write_text("internal")
    (outdir / "sub" / "b.txt").write_text("bb")
    files = code_sandbox._list_artifacts(outdir, workspace, 10)
    assert [(f["path"], f["bytes"]) for f in files] == [
        ("outputs/run1/a.txt", 1),
        ("outputs/run1/sub/b.txt", 2),
    ]


def test_server_approval_endpoint_unblocks_waiters():
    import threading

    from research_agent import server

    approval_id = "test-approval-id"
    event = threading.Event()
    box = {"approved": False}
    with server._approvals_lock:
        server._pending_approvals[approval_id] = (event, box)
    try:
        result = server.decide_approval(
            approval_id, server.ApprovalDecision(approved=True)
        )
        assert result == {"ok": True, "approved": True}
        assert event.is_set() and box["approved"] is True
    finally:
        with server._approvals_lock:
            server._pending_approvals.pop(approval_id, None)


def test_sandbox_runs_offline_and_saves_outputs(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "data.txt").write_text("from workspace")
    monkeypatch.setattr(config, "FILE_WORKSPACE_DIR", str(workspace))
    if code_sandbox._isolation_prefix(
        str(workspace), str(workspace), str(workspace)
    ) is None:
        pytest.skip("no sandbox wrapper available")

    code = (
        "import os, socket\n"
        "print(open(os.environ['WORKSPACE_DIR'] + '/data.txt').read())\n"
        "open('result.txt', 'w').write('saved')\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 80), timeout=1)\n"
        "    print('NETWORK')\n"
        "except OSError:\n"
        "    print('OFFLINE')\n"
    )
    result = code_sandbox._run_sandbox("python", code)
    assert result["exit_code"] == 0, result
    assert "from workspace" in result["stdout"]
    assert "OFFLINE" in result["stdout"]
    assert result["files"] == [
        {"path": result["output_dir"] + "/result.txt", "bytes": 5}
    ]
    assert (workspace / result["output_dir"] / "result.txt").read_text() == "saved"

    shell = code_sandbox._run_sandbox("shell", "echo shell-ok > shell.txt")
    assert shell["exit_code"] == 0, shell
    assert (workspace / shell["output_dir"] / "shell.txt").read_text() == "shell-ok\n"
