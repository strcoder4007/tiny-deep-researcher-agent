"""Markdown report export.

Renders a run result (answer, references, metadata) as a standalone markdown
file with YAML frontmatter and a References section.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from . import config
from .citations import collect_sources


def slugify(text: str, limit: int = 60) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug[:limit].rstrip("-") or "run"


def default_report_path(query: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return config.REPORT_DIR / f"{slugify(query)}-{stamp}.md"


def _frontmatter(result: Dict[str, Any]) -> str:
    query = json.dumps(str(result.get("query", "")), ensure_ascii=False)
    model = json.dumps(str(result.get("model", "")), ensure_ascii=False)
    return "\n".join(
        [
            "---",
            f"query: {query}",
            f"date: {datetime.now().isoformat(timespec='seconds')}",
            f"model: {model}",
            f"steps: {len(result.get('steps') or [])}",
            f"tokens: {result.get('tokens', 0)}",
            f"errors: {len(result.get('errors') or [])}",
            "---",
            "",
        ]
    )


def render_report(result: Dict[str, Any]) -> str:
    answer = str(result.get("answer") or "").strip()
    query = str(result.get("query") or "").strip()
    parts = [_frontmatter(result), f"# {query or 'Research report'}", "", answer, ""]

    refs = result.get("references") or []
    if refs and "## references" not in answer.lower():
        parts.append("## References")
        for i, ref in enumerate(refs, start=1):
            mark = "✅" if ref.get("verified") else (
                "⚠️" if ref.get("verified") is False else "•"
            )
            parts.append(f"{i}. [{ref.get('title') or ref.get('url')}]({ref.get('url')}) — {mark}")
        parts.append("")

    errors = result.get("errors") or []
    if errors:
        parts.append("## Errors")
        parts.extend(f"- {err}" for err in errors)
        parts.append("")

    sources = collect_sources(result.get("steps") or [])
    if sources:
        parts.append("## Sources consulted")
        for source in sources:
            parts.append(f"- [{source['title']}]({source['url']})")
        parts.append("")

    return "\n".join(parts).rstrip() + "\n"


def write_report(result: Dict[str, Any], path: Optional[str] = None) -> Path:
    target = Path(path) if path else default_report_path(str(result.get("query", "")))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_report(result), encoding="utf-8")
    return target
