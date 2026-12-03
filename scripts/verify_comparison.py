"""Verification script for Definition of Done (Issue #6 - 3-Column Comparison UI).

Executes a single query across Keyword, TF-IDF, and Semantic Search simultaneously
to demonstrate independent rankings, percentage scores, 200-char snippets, and
empty Column 1 (Keyword) on paraphrased queries.
"""

import argparse
from pathlib import Path
import sys

# Adjust path to include src
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import config
from src.search import TFIDFSearchEngine
from src.ui_helpers import DEFAULT_SNIPPET_MAX_CHARS, run_side_by_side_search


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify 3-column search comparison DoD (Issue #6).")
    parser.add_argument(
        "--query",
        type=str,
        default="artificial brain learning patterns from data",
        help="Paraphrased query to demonstrate Keyword vs TF-IDF vs Semantic differences",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of results per column",
    )
    args = parser.parse_args()

    print(f"--> Loading unified search engine on: {config.DB_PATH}")
    searcher = TFIDFSearchEngine(db_path=config.DB_PATH, enable_semantic=True)
    print(f"--> Executing single comparison query: '{args.query}'\n")

    comparison = run_side_by_side_search(
        query=args.query,
        searcher=searcher,
        top_k=args.top_k,
        snippet_chars=DEFAULT_SNIPPET_MAX_CHARS,
    )

    columns = [
        ("COLUMN 1: KEYWORD (Exact Match)", comparison["keyword"]),
        ("COLUMN 2: TF-IDF (Sparse / Stop-words)", comparison["tfidf"]),
        ("COLUMN 3: SEMANTIC (all-MiniLM-L6-v2)", comparison["semantic"]),
    ]

    for title, items in columns:
        print("=" * 80)
        print(f"{title} — {len(items)} results")
        print("=" * 80)
        if not items:
            print("  (No matches found)")
        for rank, item in enumerate(items, start=1):
            print(f"  #{rank} | {item['document_title']} | Score: {item['score_pct']}")
            print(f"      | Snippet ({len(item['snippet'])} chars): {item['snippet']}")
        print()

    assert comparison["semantic_error"] is None, f"Semantic error: {comparison['semantic_error']}"
    assert len(comparison["semantic"]) > 0, "Expected semantic results in Column 3"
    print("[SUCCESS] Definition of Done satisfied: 3 independent columns computed from a single query!")


if __name__ == "__main__":
    main()
