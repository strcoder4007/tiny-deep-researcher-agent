"""Structured JSONL traffic log.

One file per run (``logs/traffic_<stamp>_<runid>.jsonl``) with one JSON object
per event, so a run can be replayed and debugged without re-running the model.
Long strings are clipped to ``TRAFFIC_MAX_CHARS`` to keep the file manageable.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from . import config

_lock = threading.Lock()
_path: Optional[Path] = None
_handle = None


def _clip(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        if len(value) <= limit:
            return value
        return f"{value[:limit]}…[+{len(value) - limit} chars]"
    if isinstance(value, dict):
        return {str(k): _clip(v, limit) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clip(v, limit) for v in value]
    return value


def start(run_id: str) -> Optional[Path]:
    """Open a new traffic log for this run and return its path (or None)."""
    global _path, _handle
    close()
    if not config.TRAFFIC_LOG:
        return None
    try:
        config.TRAFFIC_LOG_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        _path = config.TRAFFIC_LOG_DIR / f"traffic_{stamp}_{run_id}.jsonl"
        _handle = _path.open("a", encoding="utf-8")
    except OSError:
        _path = None
        _handle = None
        return None
    return _path


def log(kind: str, **fields: Any) -> None:
    """Append one event. No-op when no traffic log is open."""
    if _handle is None:
        return
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "kind": kind,
    }
    record.update(_clip(fields, config.TRAFFIC_MAX_CHARS))
    line = json.dumps(record, ensure_ascii=False, default=str)
    with _lock:
        try:
            _handle.write(line + "\n")
            _handle.flush()
        except OSError:
            pass


def current_path() -> Optional[Path]:
    return _path


def close() -> None:
    global _path, _handle
    with _lock:
        if _handle is not None:
            try:
                _handle.close()
            except OSError:
                pass
        _handle = None
        _path = None
