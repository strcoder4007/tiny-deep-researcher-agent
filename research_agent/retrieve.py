"""Page-level retrieval: keep the passages that answer the query, drop the rest.

Auto-fetched pages are the bulk of the prompt. Chunking them and keeping only
the passages closest to the query turns six pages of raw markdown into a
handful of relevant excerpts, which is what a small context window needs.
Uses the in-process embedder, so it costs no LLM call.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from . import config
from .tools import ResearchTools, cosine_similarity


def passages(
    tools: ResearchTools, query: str, pages: Sequence[Tuple[str, str]]
) -> Dict[str, List[str]]:
    """Return the ``RETRIEVE_TOP_K`` passages most similar to ``query``,
    grouped by source URL.

    Empty dict when there is nothing to rank, retrieval is disabled, or the
    embedder fails — the caller then falls back to the raw page text.
    """
    if config.RETRIEVE_TOP_K <= 0 or not query:
        return {}
    chunks: List[Tuple[str, str]] = []
    for url, text in pages:
        if text and text.strip():
            chunks.extend((url, chunk) for chunk in tools.text_splitter.split_text(text))
    if not chunks:
        return {}
    try:
        embeddings = tools.embedder.embed_documents([chunk for _, chunk in chunks])
        query_embedding = tools.embedder.embed_query(query)
    except Exception:
        return {}
    ranked = sorted(
        zip(chunks, embeddings),
        key=lambda pair: -cosine_similarity(query_embedding, pair[1]),
    )[: config.RETRIEVE_TOP_K]
    grouped: Dict[str, List[str]] = {}
    for (url, chunk), _ in ranked:
        grouped.setdefault(url, []).append(chunk)
    return grouped
