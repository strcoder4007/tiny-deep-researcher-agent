"""Filesystem tools confined to the workspace directory.

The model chooses paths, so every path is resolved against
FILE_WORKSPACE_DIR (default ./workspace) and must stay inside it after
symlink resolution; secrets (.env, keys) are denied outright. The repo
root is deliberately NOT the workspace: it holds .env and the agent's
own source. See security.resolve_workspace_path.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .. import config, security
from . import tool

_SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__"}


def _rel(p: Path) -> str:
    try:
        rel = p.relative_to(security.workspace_root())
    except ValueError:
        return p.name
    return str(rel) if str(rel) != "." else "."


def _resolve(path: str) -> Tuple[Optional[Path], Optional[Dict[str, Any]]]:
    try:
        return security.resolve_workspace_path(path), None
    except ValueError as exc:
        return None, {"error": str(exc)}


def _too_big(content: str) -> Optional[Dict[str, Any]]:
    if len(content) > config.FILE_MAX_WRITE_CHARS:
        return {
            "error": (
                f"content too large ({len(content)} chars > "
                f"FILE_MAX_WRITE_CHARS={config.FILE_MAX_WRITE_CHARS})"
            )
        }
    return None


def _atomic_write(p: Path, content: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".tmp-", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


@tool
def list_files(path: str = ".") -> Dict[str, Any]:
    """List files in the workspace recursively (relative paths, dirs end with '/').

    Path is relative to the workspace root. Large trees are capped at
    FILE_LIST_MAX entries.
    """
    p, err = _resolve(path)
    if err is not None:
        return err
    if p == security.workspace_root() and not p.exists():
        p.mkdir(parents=True, exist_ok=True)
        return {"dir": ".", "entries": [], "truncated": False}
    if not p.is_dir():
        return {"error": f"not a directory: {path}"}
    cap = config.FILE_LIST_MAX
    entries: list[str] = []
    truncated = False
    for dirpath, dirnames, filenames in os.walk(p):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        rel_dir = Path(dirpath).relative_to(p)
        for d in dirnames:
            entries.append((rel_dir / d).as_posix() + "/")
            if len(entries) >= cap:
                truncated = True
                break
        if truncated:
            break
        for fn in sorted(filenames):
            entries.append((rel_dir / fn).as_posix())
            if len(entries) >= cap:
                truncated = True
                break
        if truncated:
            break
    return {"dir": _rel(p), "entries": entries, "truncated": truncated}


@tool
def read_file(path: str, offset: int = 1, limit: int = 400) -> Dict[str, Any]:
    """Read a text file from the workspace with 1-based line numbers.

    offset/limit select a line range; output is also capped at
    FILE_MAX_CHARS characters. Binary files are refused. Use list_files
    to discover paths.
    """
    p, err = _resolve(path)
    if err is not None:
        return err
    if not p.is_file():
        return {"error": f"no such file: {path}"}
    try:
        offset = int(offset)
        limit = int(limit)
    except (TypeError, ValueError):
        return {"error": "offset and limit must be integers"}
    try:
        raw = p.read_bytes()
    except OSError as exc:
        return {"error": f"cannot read {path}: {exc}"}
    if b"\x00" in raw[:8192]:
        return {"error": f"binary file refused: {path}"}
    lines = raw.decode("utf-8", errors="replace").splitlines()
    start = max(offset - 1, 0)
    stop = min(len(lines), start + max(limit, 1))
    out: list[str] = []
    used = 0
    for i in range(start, stop):
        rendered = f"{i + 1}|{lines[i]}"
        used += len(rendered) + 1
        if used > config.FILE_MAX_CHARS and out:
            stop = i
            break
        out.append(rendered)
    return {
        "path": _rel(p),
        "content": "\n".join(out),
        "total_lines": len(lines),
        "start_line": start + 1,
        "end_line": start + len(out),
    }


@tool
def write_file(path: str, content: str) -> Dict[str, Any]:
    """Write text content to a workspace file (paths are relative to the workspace root).

    Overwrites any existing file (atomically), creating parent directories.
    """
    p, err = _resolve(path)
    if err is not None:
        return err
    if not isinstance(content, str):
        content = str(content)
    too_big = _too_big(content)
    if too_big is not None:
        return too_big
    if p.is_dir():
        return {"error": f"is a directory: {path}"}
    try:
        _atomic_write(p, content)
    except OSError as exc:
        return {"error": f"cannot write {path}: {exc}"}
    return {
        "path": _rel(p),
        "bytes": len(content.encode("utf-8")),
        "lines": len(content.splitlines()),
    }


@tool
def append_file(path: str, content: str) -> Dict[str, Any]:
    """Append text to a workspace file (creating it if needed)."""
    p, err = _resolve(path)
    if err is not None:
        return err
    if not isinstance(content, str):
        content = str(content)
    too_big = _too_big(content)
    if too_big is not None:
        return too_big
    if p.is_dir():
        return {"error": f"is a directory: {path}"}
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(content)
        size = p.stat().st_size
    except OSError as exc:
        return {"error": f"cannot append to {path}: {exc}"}
    return {"path": _rel(p), "bytes_appended": len(content.encode("utf-8")), "bytes": size}


@tool
def edit_file(path: str, old_string: str, new_string: str) -> Dict[str, Any]:
    """Replace the ONE exact occurrence of old_string in a workspace file.

    old_string must match verbatim (including whitespace/indentation) and
    occur exactly once; include surrounding context to make it unique.
    """
    p, err = _resolve(path)
    if err is not None:
        return err
    if not p.is_file():
        return {"error": f"no such file: {path}"}
    if not old_string:
        return {"error": "old_string must be non-empty"}
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return {"error": f"cannot read {path}: {exc}"}
    count = text.count(old_string)
    if count == 0:
        return {"error": "old_string not found (exact match required)"}
    if count > 1:
        return {
            "error": f"old_string occurs {count} times; make it unique with more context"
        }
    new_text = text.replace(old_string, new_string, 1)
    too_big = _too_big(new_text)
    if too_big is not None:
        return too_big
    try:
        _atomic_write(p, new_text)
    except OSError as exc:
        return {"error": f"cannot write {path}: {exc}"}
    return {
        "path": _rel(p),
        "replacements": 1,
        "bytes": len(new_text.encode("utf-8")),
    }


@tool
def delete_file(path: str) -> Dict[str, Any]:
    """Delete a file from the workspace (path is relative to the workspace root)."""
    p, err = _resolve(path)
    if err is not None:
        return err
    if not p.exists():
        return {"error": f"no such file: {path}"}
    if p.is_dir():
        return {"error": f"is a directory: {path}"}
    try:
        p.unlink()
    except OSError as exc:
        return {"error": f"cannot delete {path}: {exc}"}
    return {"path": _rel(p), "deleted": True}
