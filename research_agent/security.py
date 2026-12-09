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
from typing import Callable, Optional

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
    return f"{head}{body}\n{UNTRUSTED_CLOSE}"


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
