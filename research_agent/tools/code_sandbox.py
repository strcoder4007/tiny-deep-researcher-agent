"""Opt-in Python and shell sandbox tools.

The agent reads untrusted web pages and feeds their text to the model, so a
hostile page can try to make the model run code. That is why these tools are
off unless ``SANDBOX_ENABLED=1``, require per-run approval by default
(``SANDBOX_APPROVAL=ask``), and refuse to run when no isolation wrapper is
available instead of quietly running unisolated.

Isolation (Linux bubblewrap / macOS sandbox-exec):
- no network (``--unshare-all`` / ``(deny network*)``),
- the workspace is mounted read-only at ``$WORKSPACE_DIR`` (``/workspace`` on
  Linux), and the working directory is a per-run writable output directory
  (``$OUTPUT_DIR``, ``/outputs`` on Linux) under ``workspace/outputs/<run>/``,
- environment is cleared, filesystem writes are confined to the output
  directory, and resource limits + a timeout kill the entire process group,
- stdout/stderr are captured with a bounded buffer so a noisy snippet cannot
  exhaust host memory.

This is still a process-level sandbox, not a VM: upgrade to a rootless
container or VM if snippets stop being trusted.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .. import config, security
from . import tool

# Sets limits in the child, then runs the snippet. Done in-process rather than
# with preexec_fn, which is unsafe while the agent's fetch threads run.
# Limits are best-effort: macOS rejects RLIMIT_AS, and a rejected limit must
# not stop the snippet from running.
_RUNNER = """\
import resource, runpy, sys
for name, value in (
    ("RLIMIT_AS", {mem}),
    ("RLIMIT_CPU", {cpu}),
    ("RLIMIT_FSIZE", {fsize}),
    ("RLIMIT_CORE", 0),
):
    try:
        resource.setrlimit(getattr(resource, name), (value, value))
    except Exception:
        pass
sys.argv = ["snippet.py"]
runpy.run_path("_snippet.py", run_name="__main__")
"""

_SHELL_RUNNER = """\
ulimit -t {cpu} 2>/dev/null || true
ulimit -f {fsize_blocks} 2>/dev/null || true
ulimit -v {mem_kb} 2>/dev/null || true
exec /bin/sh "_command.sh"
"""

_SANDBOX_INTERNAL_FILES = {"_snippet.py", "_runner.py", "_command.sh", "_runner.sh"}
_semaphore = threading.BoundedSemaphore(max(1, config.SANDBOX_CONCURRENCY))


def _isolation_prefix(
    workdir: str,
    workspace: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> Optional[List[str]]:
    """Command prefix that takes the network away and confines writes.

    On Linux the workspace is bound read-only at ``/workspace`` and the run's
    output directory at ``/outputs`` (both paths are exported as env vars). On
    macOS the host paths are used directly with sandbox-exec write rules
    restricted to ``workdir``.
    """
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        writable = output_dir or workdir
        profile = (
            "(version 1)(allow default)(deny network*)"
            f'(deny file-write*)(allow file-write* (subpath "{writable}"))'
            '(allow file-write* (literal "/dev/null"))'
        )
        return ["sandbox-exec", "-p", profile]
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        # bubblewrap: private mount/network namespaces; host filesystem is
        # read-only except the bound output directory.
        args = ["bwrap", "--ro-bind", "/usr", "/usr"]
        if sys.prefix not in ("/usr",):
            # Venv interpreters usually live outside /usr (e.g. ~/.venv).
            args += ["--ro-bind", sys.prefix, sys.prefix]
        if os.path.isdir("/etc"):
            # Read-only runtime configuration (ld.so.cache, locale, passwd).
            args += ["--ro-bind", "/etc", "/etc"]
        args += [
            "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64",
            "--symlink", "usr/bin", "/bin",
            "--proc", "/proc",
            "--dev", "/dev",
            "--chdir", "/outputs",
            "--unshare-all",
            "--die-with-parent",
            "--clearenv",
            "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "HOME", "/outputs",
            "--setenv", "TMPDIR", "/outputs",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--setenv", "WORKSPACE_DIR", "/workspace",
            "--setenv", "OUTPUT_DIR", "/outputs",
        ]
        if workspace:
            args += ["--ro-bind", str(workspace), "/workspace"]
        else:
            args += ["--dir", "/workspace"]
        if output_dir or workdir:
            args += ["--bind", str(output_dir or workdir), "/outputs"]
        return args
    return None


def _run_process(
    argv: Sequence[str],
    cwd: str,
    env: Dict[str, str],
    timeout: int,
    max_chars: int,
) -> Dict[str, Any]:
    """Run a command with a timeout, process-group kill, and bounded output."""
    cap_bytes = max(1, max_chars * 4)
    proc = subprocess.Popen(
        list(argv),
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    out = bytearray()
    err = bytearray()
    truncated = {"stdout": False, "stderr": False}

    def pump(stream, key: str, buf: bytearray) -> None:
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                if len(buf) < cap_bytes:
                    take = chunk[: cap_bytes - len(buf)]
                    buf.extend(take)
                    if len(take) < len(chunk):
                        truncated[key] = True
                else:
                    truncated[key] = True
        except Exception:
            pass

    readers = [
        threading.Thread(target=pump, args=(proc.stdout, "stdout", out), daemon=True),
        threading.Thread(target=pump, args=(proc.stderr, "stderr", err), daemon=True),
    ]
    for reader in readers:
        reader.start()

    timed_out = False
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=2)
        except Exception:
            pass
    finally:
        for stream in (proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass
        for reader in readers:
            reader.join(timeout=1)

    def decode(buf: bytearray, key: str) -> str:
        text = bytes(buf).decode("utf-8", errors="replace")
        if len(text) > max_chars:
            text = text[:max_chars]
            truncated[key] = True
        if truncated[key]:
            text += "…[truncated]"
        return text

    result: Dict[str, Any] = {
        "stdout": decode(out, "stdout"),
        "stderr": decode(err, "stderr"),
        "exit_code": proc.returncode,
    }
    if timed_out:
        result["error"] = f"timed out after {timeout}s"
        result["timed_out"] = True
    return result


def _list_artifacts(outdir: Path, workspace: Path, limit: int) -> List[Dict[str, Any]]:
    files: List[Dict[str, Any]] = []
    if not outdir.exists() or limit <= 0:
        return files
    for root, dirs, names in os.walk(outdir):
        dirs.sort()
        for name in sorted(names):
            path = Path(root) / name
            if (
                name in _SANDBOX_INTERNAL_FILES
                or path.is_symlink()
                or not path.is_file()
            ):
                continue
            try:
                rel = path.relative_to(workspace).as_posix()
                size = path.stat().st_size
            except (OSError, ValueError):
                continue
            files.append({"path": rel, "bytes": size})
            if len(files) >= limit:
                return files
    return files


def _cleanup_internal(outdir: Path) -> None:
    for name in _SANDBOX_INTERNAL_FILES:
        try:
            (outdir / name).unlink()
        except OSError:
            pass


def _build_workdir(workspace: Path) -> Tuple[Path, str]:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_id = f"{stamp}-{uuid.uuid4().hex[:8]}"
    root = workspace / "outputs"
    root.mkdir(parents=True, exist_ok=True)
    outdir = root / run_id
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir, run_id


def _sandbox_env(workspace: Path, outdir: Path, inside_sandbox: bool) -> Dict[str, str]:
    if inside_sandbox:
        return {
            "PATH": "/usr/bin:/bin",
            "HOME": "/outputs",
            "TMPDIR": "/outputs",
            "PYTHONDONTWRITEBYTECODE": "1",
            "WORKSPACE_DIR": "/workspace",
            "OUTPUT_DIR": "/outputs",
        }
    return {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(outdir),
        "TMPDIR": str(outdir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "WORKSPACE_DIR": str(workspace),
        "OUTPUT_DIR": str(outdir),
    }


def _run_sandbox(kind: str, source: str) -> Dict[str, Any]:
    """Execute Python or shell code in the isolated sandbox."""
    workspace = security.workspace_root()
    workspace.mkdir(parents=True, exist_ok=True)
    outdir, run_id = _build_workdir(workspace)
    prefix = _isolation_prefix(str(outdir), str(workspace), str(outdir))
    if prefix is None:
        try:
            outdir.rmdir()
        except OSError:
            pass
        return {
            "error": "no isolation available: needs sandbox-exec (macOS) "
            "or bubblewrap (Linux); refusing to run unisolated"
        }

    inside_bwrap = bool(prefix and prefix[0] == "bwrap")
    env = _sandbox_env(workspace, outdir, inside_bwrap)

    internal_written = False
    with _semaphore:
        try:
            if kind == "python":
                (outdir / "_snippet.py").write_text(source, encoding="utf-8")
                (outdir / "_snippet.py").chmod(0o600)
                (outdir / "_runner.py").write_text(
                    _RUNNER.format(
                        mem=config.SANDBOX_MEMORY_MB * 1024 * 1024,
                        cpu=config.SANDBOX_TIMEOUT + 5,
                        fsize=10 * 1024 * 1024,
                    ),
                    encoding="utf-8",
                )
                internal_written = True
                if inside_bwrap:
                    argv = [*prefix, sys.executable, "-I", "/outputs/_runner.py"]
                else:
                    argv = [*prefix, sys.executable, "-I", "_runner.py"]
            else:
                (outdir / "_command.sh").write_text(source, encoding="utf-8")
                (outdir / "_runner.sh").write_text(
                    _SHELL_RUNNER.format(
                        cpu=config.SANDBOX_TIMEOUT + 5,
                        fsize_blocks=max(1, (10 * 1024 * 1024) // 512),
                        mem_kb=max(1, config.SANDBOX_MEMORY_MB * 1024),
                    ),
                    encoding="utf-8",
                )
                internal_written = True
                if inside_bwrap:
                    argv = [*prefix, "/bin/sh", "/outputs/_runner.sh"]
                else:
                    argv = [*prefix, "/bin/sh", "_runner.sh"]
            proc = _run_process(
                argv,
                str(outdir),
                env,
                config.SANDBOX_TIMEOUT,
                config.SANDBOX_MAX_OUTPUT_CHARS,
            )
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            if internal_written:
                _cleanup_internal(outdir)

    files = _list_artifacts(outdir, workspace, config.SANDBOX_MAX_FILES)
    if not files:
        try:
            outdir.rmdir()
        except OSError:
            pass
    result: Dict[str, Any] = {
        "run_id": run_id,
        **proc,
        "output_dir": f"outputs/{run_id}" if files else "",
        "files": files,
    }
    if files:
        result["output_dir_hint"] = (
            f"files were saved under workspace/outputs/{run_id}/"
        )
    return result


def _approved(tool_name: str, args: Dict[str, Any]) -> bool:
    return security.request_approval(tool_name, args)


def run_python(code: str) -> Dict[str, Any]:
    """Run Python in an isolated offline sandbox (no network).

    Set WORKSPACE_DIR (``/workspace`` on Linux) to read workspace files
    read-only. The working directory is OUTPUT_DIR (``/outputs`` on Linux):
    files written there are saved to workspace/outputs/<run-id>/ and listed
    in the result. Only preinstalled packages in the project venv are
    importable. Use this for calculations, parsing data, or generating files.
    """
    if not code or not code.strip():
        return {"error": "no code provided"}
    if not _approved("run_python", {"code": code}):
        return {"error": "execution denied by user"}
    return _run_sandbox("python", code)


def run_shell(command: str) -> Dict[str, Any]:
    """Run a shell command in an isolated offline sandbox (no network).

    Same filesystem rules as run_python: WORKSPACE_DIR is read-only, the
    working directory / OUTPUT_DIR is saved to workspace/outputs/<run-id>/.
    """
    if not command or not command.strip():
        return {"error": "no command provided"}
    if not _approved("run_shell", {"command": command}):
        return {"error": "execution denied by user"}
    return _run_sandbox("shell", command)


if config.SANDBOX_ENABLED:
    run_python = tool(run_python)
    run_shell = tool(run_shell)
