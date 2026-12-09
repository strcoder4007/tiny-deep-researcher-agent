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
    ranked_all = sorted(
        zip(chunks, embeddings),
        key=lambda pair: -cosine_similarity(query_embedding, pair[1]),
    )
    k = config.RETRIEVE_TOP_K
    # Guarantee coverage: the best chunk from each page (best pages first)
    # gets a slot, then remaining slots go to the best chunks overall.
    # Without this one strong page monopolizes the top-k and every other
    # page falls back to its full text in the caller, defeating retrieval.
    best_by_url: Dict[str, int] = {}
    for idx, ((url, _chunk), _emb) in enumerate(ranked_all):
        best_by_url.setdefault(url, idx)
    guaranteed = sorted(best_by_url, key=lambda u: best_by_url[u])[:k]
    selected: set = {best_by_url[u] for u in guaranteed}
    for idx in range(len(ranked_all)):
        if len(selected) >= k:
            break
        selected.add(idx)
    grouped: Dict[str, List[str]] = {}
    for idx in sorted(selected):
        url, chunk = ranked_all[idx][0]
        grouped.setdefault(url, []).append(chunk)
    return grouped
