"""Topic → source routing: which domains to trust for which kind of question.

The table lives in ``data/topic_sources.json`` so adding a topic is a data
edit, not a code change.  Matching is keyword based and deliberately cheap:
no extra LLM call, which matters on a 4B–8B model.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

_DATA = Path(__file__).with_name("data") / "topic_sources.json"


@lru_cache(maxsize=1)
def _topics() -> List[Dict[str, Any]]:
    with open(_DATA, encoding="utf-8") as fh:
        topics = json.load(fh)["topics"]
    for topic in topics:
        # Word-boundary matching so short keywords ("api", "vs") do not fire
        # inside longer words ("rapid", "reverse").
        topic["_patterns"] = [
            re.compile(rf"\b{re.escape(keyword)}", re.IGNORECASE)
            for keyword in topic["keywords"]
        ]
    return topics


def match_topics(query: str, limit: int = 2) -> List[Dict[str, Any]]:
    """Return the topics whose keywords appear in ``query``, best match first.

    Ties are broken by the order of the topics in the data file, so priority
    is set there rather than in code.
    """
    scored = []
    for topic in _topics():
        hits = sum(1 for pattern in topic["_patterns"] if pattern.search(query or ""))
        if hits:
            scored.append((hits, topic))
    scored.sort(key=lambda item: -item[0])
    return [topic for _, topic in scored[:limit]]


def topic_domains(query: str) -> List[str]:
    """Domains to fetch first for this query; empty when nothing matches."""
    domains: List[str] = []
    for topic in match_topics(query):
        domains.extend(d for d in topic["domains"] if d not in domains)
    return domains


def sources_note(query: str) -> str:
    """Prompt section telling the model where to look for this query."""
    topics = match_topics(query)
    if not topics:
        return ""
    lines = ["## Where to look for this question"]
    for topic in topics:
        lines.append(
            f"- **{topic['name']}** — {topic['hint']} "
            f"Preferred sources: {', '.join(topic['domains'])}"
        )
    return "\n".join(lines)
