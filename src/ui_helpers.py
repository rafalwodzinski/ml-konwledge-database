"""UI formatting and comparison helpers for the 3-column Streamlit search view (Issue #6)."""

import re
from typing import Any, Dict, List, Optional

from src.search import TFIDFSearchEngine

DEFAULT_SNIPPET_MAX_CHARS: int = 200


def truncate_snippet(text: str, max_chars: int = DEFAULT_SNIPPET_MAX_CHARS) -> str:
    """Normalizes whitespace and truncates a chunk to max_chars for visual readability."""
    if not text:
        return ""
    normalized = re.sub(r"\s+", " ", text).strip()
    if len(normalized) <= max_chars:
        return normalized
    return normalized[:max_chars].rstrip() + "..."


def format_score_percentage(score: float) -> str:
    """Formats a [0, 1] similarity score as a human-readable percentage string."""
    clamped = max(0.0, min(1.0, float(score)))
    return f"{clamped * 100.0:.2f}%"


def run_side_by_side_search(
    query: str,
    searcher: TFIDFSearchEngine,
    top_k: int = 5,
    snippet_chars: int = DEFAULT_SNIPPET_MAX_CHARS,
) -> Dict[str, Any]:
    """Executes Keyword (Exact), TF-IDF, and Semantic Search independently for one query.

    Returns a structured dictionary ready to render in 3 independent Streamlit columns.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        return {
            "query": "",
            "keyword": [],
            "tfidf": [],
            "semantic": [],
            "semantic_error": None,
        }

    # 1. Exact Keyword Match
    raw_keyword = searcher.search_exact(cleaned_query, top_k=top_k)
    keyword_items: List[Dict[str, Any]] = [
        {
            "document_title": item["document_title"],
            "score": 1.0,
            "score_pct": format_score_percentage(1.0),
            "match_count": item["match_count"],
            "snippet": truncate_snippet(item["chunk_text"], max_chars=snippet_chars),
            "chunk_text": item["chunk_text"],
            "chunk_id": item["chunk_id"],
            "chunk_index": item["chunk_index"],
            "document_id": item["document_id"],
        }
        for item in raw_keyword
    ]

    # 2. TF-IDF (Sparse Matrix + Stop-Words Removal)
    raw_tfidf = searcher.search_tfidf(cleaned_query, top_k=top_k)
    tfidf_items: List[Dict[str, Any]] = [
        {
            "document_title": item["document_title"],
            "score": item["score"],
            "score_pct": format_score_percentage(item["score"]),
            "snippet": truncate_snippet(item["chunk_text"], max_chars=snippet_chars),
            "chunk_text": item["chunk_text"],
            "chunk_id": item["chunk_id"],
            "chunk_index": item["chunk_index"],
            "document_id": item["document_id"],
        }
        for item in raw_tfidf
    ]

    # 3. Semantic Search (Dense BERT / all-MiniLM-L6-v2 Embeddings)
    semantic_items: List[Dict[str, Any]] = []
    semantic_error: Optional[str] = None
    try:
        raw_semantic = searcher.search_semantic(cleaned_query, top_k=top_k)
        semantic_items = [
            {
                "document_title": item["document_title"],
                "score": item["score"],
                "score_pct": format_score_percentage(item["score"]),
                "snippet": truncate_snippet(item["chunk_text"], max_chars=snippet_chars),
                "chunk_text": item["chunk_text"],
                "chunk_id": item["chunk_id"],
                "chunk_index": item["chunk_index"],
                "document_id": item["document_id"],
            }
            for item in raw_semantic
        ]
    except Exception as err:
        semantic_error = str(err)

    return {
        "query": cleaned_query,
        "keyword": keyword_items,
        "tfidf": tfidf_items,
        "semantic": semantic_items,
        "semantic_error": semantic_error,
    }
