"""Verification script for Definition of Done (Issue #4 - Semantic Search).

Tests that querying in English for "company that makes phones and laptops with an apple"
returns the "Apple Inc." article at rank #1 with cosine similarity > 0.4,
using HuggingFace sentence-transformers (all-MiniLM-L6-v2).
"""

import argparse
from pathlib import Path
import sys
import tempfile

# Adjust path to include src
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.chunker import TextChunker
from src.config import config
from src.database.repository import DatabaseRepository
from src.search import TFIDFSearchEngine

APPLE_SAMPLE_ARTICLE = (
    "Apple Inc. is an American multinational technology company headquartered in Cupertino, California. "
    "Apple designs, develops, and sells consumer electronics, computer software, and online services. "
    "Its hardware products include the iPhone smartphone, the iPad tablet computer, the Mac personal computer "
    "and MacBook laptops, the Apple Watch smartwatch, and AirPods wireless earbuds. "
    "Founded by Steve Jobs, Steve Wozniak, and Ronald Wayne, the company is recognized worldwide by its "
    "iconic bitten apple logo."
)

ML_DISTRACTOR_ARTICLE = (
    "Deep learning is a subset of machine learning methods based on artificial neural networks with "
    "representation learning. Architectures such as transformers and convolutional neural networks "
    "are trained with backpropagation and stochastic gradient descent on large datasets."
)

DB_DISTRACTOR_ARTICLE = (
    "Gradient descent is a first-order iterative optimization algorithm for finding a local minimum "
    "of a differentiable loss function by stepping proportionally to the negative of the gradient."
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Semantic Search DoD (Issue #4).")
    parser.add_argument(
        "--query",
        type=str,
        default="company that makes phones and laptops with an apple",
        help="English semantic search query for DoD check",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top results to display",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp_dir:
        test_db_path = Path(tmp_dir) / "semantic_dod_test.db"
        repo = DatabaseRepository(test_db_path)
        chunker = TextChunker(
            chunk_size=config.CHUNK_SIZE_WORDS,
            overlap=config.CHUNK_OVERLAP_WORDS,
        )

        # Ingest Apple Inc. alongside ML/DL distractor articles
        sample_docs = [
            ("Apple Inc.", APPLE_SAMPLE_ARTICLE),
            ("Deep Learning", ML_DISTRACTOR_ARTICLE),
            ("Gradient Descent", DB_DISTRACTOR_ARTICLE),
        ]
        for title, text in sample_docs:
            cleaned = chunker.clean_text(text)
            chunks = chunker.chunk_text(cleaned)
            repo.ingest_document_with_chunks(title=title, raw_content=text, chunks=chunks)

        print(f"--> Initializing Semantic Search Engine ({config.EMBEDDING_MODEL_NAME})...")
        engine = TFIDFSearchEngine(db_path=test_db_path, enable_semantic=True)
        print(f"--> Indexed {len(engine.chunk_metadata)} chunks into dense vectors (persisted to SQLite).")
        print(f"--> Executing semantic query: '{args.query}'\n")

        results = engine.search_semantic(args.query, top_k=args.top_k)
        if not results:
            print("Error: Semantic search returned no results.")
            sys.exit(1)

        print("=" * 80)
        print(f"SEMANTIC SEARCH RESULTS FOR: '{args.query}'")
        print("=" * 80)
        for rank, res in enumerate(results, start=1):
            print(f"#{rank} | Document Title: {res['document_title']}")
            print(f"   | Cosine Score: {res['score']:.4f} | Chunk ID: {res['chunk_id']}")
            preview = res["chunk_text"][:150].replace("\n", " ") + "..."
            print(f"   | Snippet: {preview}")
            print("-" * 80)

        top_title = results[0]["document_title"]
        top_score = results[0]["score"]

        print("\n[DoD Validation]")
        print(f"Rank #1 Document: '{top_title}' (expected: 'Apple Inc.')")
        print(f"Cosine Similarity Score: {top_score:.4f} (threshold: > 0.4000)")

        assert top_title == "Apple Inc.", f"Expected 'Apple Inc.' at rank #1, got '{top_title}'"
        assert top_score > 0.4, f"Expected cosine similarity > 0.4, got {top_score}"

        print("\n[SUCCESS] Definition of Done satisfied:")
        print("Semantic search ranked 'Apple Inc.' #1 with similarity > 0.4!")


if __name__ == "__main__":
    main()
