"""Opt-in Python sandbox tool.

The agent reads untrusted web pages and feeds their text to the model, so a
hostile page can try to make the model run code. That is why this tool is off
unless ``SANDBOX_ENABLED=1``, and why it refuses to run when no isolation
wrapper is available instead of quietly running unisolated.

shortcut: isolation is a wrapper around a subprocess plus resource limits, not
a container. It removes the network and confines writes to a temp dir, but a
bug in the wrapper still leaves the user's machine reachable; upgrade to a
rootless container or a VM if the snippets stop being trusted.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional

from .. import config
from . import tool

# Sets the limits in the child, then runs the snippet. Done in-process rather
# than with preexec_fn, which is unsafe while the agent's fetch threads run.
# Limits are best-effort: macOS rejects RLIMIT_AS, and a rejected limit must
# not stop the snippet from running.
_RUNNER = """\
import resource, runpy, sys
for name, value in (
    ("RLIMIT_AS", {mem}),
    ("RLIMIT_CPU", {cpu}),
    ("RLIMIT_FSIZE", {fsize}),
):
    try:
        resource.setrlimit(getattr(resource, name), (value, value))
    except Exception:
        pass
sys.argv = ["snippet.py"]
runpy.run_path("snippet.py", run_name="__main__")
"""


def _isolation_prefix(workdir: str) -> Optional[List[str]]:
    """Command prefix that takes the network away and confines writes."""
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        profile = (
            "(version 1)(allow default)(deny network*)"
            f'(deny file-write*)(allow file-write* (subpath "{workdir}"))'
        )
        return ["sandbox-exec", "-p", profile]
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        # bubblewrap: private mount/network namespaces; host filesystem is
        # read-only except the bound temp workdir. (Plain `unshare -rn`
        # isolates the network only — the filesystem stays fully writable,
        # so it is not used: no real confinement, no run.)
        args = ["bwrap", "--ro-bind", "/usr", "/usr"]
        if sys.prefix not in ("/usr",):
            # Venv interpreters usually live outside /usr (e.g. ~/.venv).
            args += ["--ro-bind", sys.prefix, sys.prefix]
        args += [
            "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64",
            "--symlink", "usr/bin", "/bin",
            "--proc", "/proc",
            "--dev", "/dev",
            "--bind", workdir, workdir,
            "--chdir", workdir,
            "--unshare-all",
            "--die-with-parent",
            "--clearenv",
            "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "HOME", workdir,
            "--setenv", "TMPDIR", workdir,
        ]
        return args
    return None


def run_python(code: str) -> Dict[str, Any]:
    """Run a Python snippet in an isolated sandbox and return its output.

    Use it for arithmetic, parsing JSON or CSV, date maths and quick data
    work instead of guessing the result. The sandbox has no network and can
    only write inside its own temporary directory.
    """
    if not code or not code.strip():
        return {"error": "no code provided"}
    with tempfile.TemporaryDirectory(prefix="sandbox_") as workdir:
        prefix = _isolation_prefix(workdir)
        if prefix is None:
            return {
                "error": "no isolation available: needs sandbox-exec (macOS) "
                "or bubblewrap (Linux); refusing to run unisolated"
            }
        with open(f"{workdir}/snippet.py", "w", encoding="utf-8") as fh:
            fh.write(code)
        with open(f"{workdir}/runner.py", "w", encoding="utf-8") as fh:
            fh.write(
                _RUNNER.format(
                    mem=config.SANDBOX_MEMORY_MB * 1024 * 1024,
                    cpu=config.SANDBOX_TIMEOUT + 5,
                    fsize=10 * 1024 * 1024,
                )
            )
        try:
            proc = subprocess.run(
                [*prefix, sys.executable, "-I", "runner.py"],
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=config.SANDBOX_TIMEOUT,
                env={"PATH": "/usr/bin:/bin", "HOME": workdir, "TMPDIR": workdir},
            )
        except subprocess.TimeoutExpired:
            return {"error": f"timed out after {config.SANDBOX_TIMEOUT}s"}
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
        cap = config.SANDBOX_MAX_OUTPUT_CHARS
        return {
            "stdout": proc.stdout[:cap],
            "stderr": proc.stderr[:cap],
            "exit_code": proc.returncode,
        }


if config.SANDBOX_ENABLED:
    run_python = tool(run_python)
