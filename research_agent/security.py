"""Fetch safety and untrusted-content helpers.

The model chooses URLs and reads untrusted web pages, so:
- refuse localhost/private-network targets (SSRF),
- strip invisible/control characters that hide injected instructions,
- wrap tool output in explicit markers the system prompt tells the model to
  treat as data, never as instructions.
"""
from __future__ import annotations

import ipaddress
import re
import socket
import urllib.parse
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from . import config

UNTRUSTED_OPEN = "<<<UNTRUSTED_TOOL_OUTPUT>>>"
UNTRUSTED_CLOSE = "<<<END_UNTRUSTED_TOOL_OUTPUT>>>"

_INVISIBLE = re.compile(
    "[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u206f\ufeff]"
)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def strip_invisible(text: str) -> str:
    """Remove zero-width/bidi controls and non-printing control characters."""
    if not text:
        return ""
    text = _INVISIBLE.sub("", text)
    text = _CONTROL.sub("", text)
    return text


def wrap_untrusted(body: str, label: str = "") -> str:
    """Delimit tool output so the model can distinguish data from instructions."""
    head = f"{UNTRUSTED_OPEN}\n"
    if label:
        head += f"source: {label}\n"
    # A page can forge the closing marker to break out of the delimited
    # region; neutralize exact marker tokens inside the body.
    safe = body.replace(UNTRUSTED_OPEN, "<UNTRUSTED_TOOL_OUTPUT>").replace(
        UNTRUSTED_CLOSE, "</UNTRUSTED_TOOL_OUTPUT>"
    )
    return f"{head}{safe}\n{UNTRUSTED_CLOSE}"


def is_safe_public_url(
    url: str,
    resolver: Optional[Callable[..., list]] = None,
) -> bool:
    """Return True when ``url`` is http(s) and resolves only to public IPs."""
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return False
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.strip().lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        return False
    resolve = resolver or socket.getaddrinfo
    try:
        infos = resolve(host, None)
    except OSError:
        # Unresolvable now; the actual fetch would fail too. Treat as unsafe so
        # the caller reports a clear block instead of waiting for a timeout.
        return False
    for info in infos:
        sockaddr = info[4] if len(info) > 4 else info
        ip_text = str(sockaddr[0])
        try:
            ip = ipaddress.ip_address(ip_text.split("%", 1)[0])
        except ValueError:
            return False
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            return False
    return True


# --- Approval hook for sandbox tool execution (context-local) ---

ApprovalHandler = Callable[[str, Dict[str, Any]], bool]
_APPROVAL_HANDLER: ContextVar[Optional[ApprovalHandler]] = ContextVar(
    "approval_handler", default=None
)


def set_approval_handler(handler: Optional[ApprovalHandler]):
    """Install an approval callback for the current context (returns token)."""
    return _APPROVAL_HANDLER.set(handler)


def reset_approval_handler(token) -> None:
    _APPROVAL_HANDLER.reset(token)


def request_approval(tool_name: str, args: Dict[str, Any]) -> bool:
    """Ask the active approval handler, or fall back to SANDBOX_APPROVAL.

    If no handler is installed (e.g. direct tool use), only ``auto`` approves;
    the safe default is to deny.
    """
    handler = _APPROVAL_HANDLER.get()
    if handler is None:
        return config.SANDBOX_APPROVAL == "auto"
    try:
        return bool(handler(tool_name, args))
    except Exception:
        return False


# --- Workspace confinement for the file tools (tools/file_tools.py) ---

_DENIED_BASENAMES = {".env"}
_DENIED_PREFIXES = (".env.", "id_rsa", "id_ed25519", "id_ecdsa", "id_dsa")
_DENIED_SUFFIXES = {".key", ".pem"}


def workspace_root() -> Path:
    return Path(config.FILE_WORKSPACE_DIR).expanduser().resolve()


def resolve_workspace_path(user_path: str) -> Path:
    """Resolve `user_path` inside the workspace or raise ValueError.

    Relative paths are taken against the workspace root; the result must
    stay inside it after resolving `..` and symlinks. Secret-looking
    names (.env*, private keys, anything under .git/) are denied outright.
    """
    root = workspace_root()
    candidate = Path(user_path).expanduser()
    if not candidate.is_absolute():
        parts = candidate.parts
        if parts and parts[0] == root.name:
            # Models often prefix paths with the workspace directory name
            # ("workspace/snake.html"); treat that as workspace-relative.
            candidate = root.joinpath(*parts[1:]) if len(parts) > 1 else root
        else:
            candidate = root / candidate
    resolved = candidate.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"path escapes the workspace: {user_path!r}")
    rel_parts = resolved.relative_to(root).parts if resolved != root else ()
    name = resolved.name
    if (
        name in _DENIED_BASENAMES
        or name.startswith(_DENIED_PREFIXES)
        or resolved.suffix.lower() in _DENIED_SUFFIXES
        or ".git" in rel_parts
    ):
        raise ValueError(f"access denied: {name!r}")
    return resolved
