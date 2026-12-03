from pathlib import Path
import tempfile
import unittest

from src.database.repository import DatabaseRepository
from src.search import TFIDFSearchEngine
from src.ui_helpers import (
    DEFAULT_SNIPPET_MAX_CHARS,
    format_score_percentage,
    run_side_by_side_search,
    truncate_snippet,
)
from tests.test_semantic_search import StubSentenceTransformer


class TestComparisonUIHelpers(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_comparison.db"
        self.repo = DatabaseRepository(self.db_path)

        long_chunk = (
            "Artificial neural networks are computing systems inspired by biological neural networks. "
            + " ".join(["layer"] * 80)
        )
        self.repo.ingest_document_with_chunks(
            title="Artificial Neural Network",
            raw_content=long_chunk,
            chunks=[long_chunk],
        )
        self.repo.ingest_document_with_chunks(
            title="Apple Inc.",
            raw_content="Apple Inc. designs iPhone smartphones and MacBook laptops.",
            chunks=["Apple Inc. designs iPhone smartphones and MacBook laptops with an apple logo."],
        )
        self.repo.ingest_document_with_chunks(
            title="Gradient Descent",
            raw_content="Gradient descent is an optimization algorithm for minimizing loss.",
            chunks=["Gradient descent is an optimization algorithm for minimizing loss."],
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_truncate_snippet_caps_at_200_chars(self) -> None:
        long_text = "word " * 100
        snippet = truncate_snippet(long_text, max_chars=200)
        self.assertTrue(snippet.endswith("..."))
        self.assertLessEqual(len(snippet), 203)

        short_text = "Short clean snippet."
        self.assertEqual(truncate_snippet(short_text, max_chars=200), short_text)

    def test_format_score_percentage(self) -> None:
        self.assertEqual(format_score_percentage(0.75432), "75.43%")
        self.assertEqual(format_score_percentage(1.0), "100.00%")
        self.assertEqual(format_score_percentage(0.0), "0.00%")
        self.assertEqual(format_score_percentage(-0.2), "0.00%")
        self.assertEqual(format_score_percentage(1.5), "100.00%")

    def test_side_by_side_search_returns_three_independent_columns(self) -> None:
        engine = TFIDFSearchEngine(
            db_path=self.db_path,
            enable_semantic=True,
            semantic_model=StubSentenceTransformer(),
        )

        # Paraphrased query: 0 exact matches in Column 1, but ranked results in Semantic (Column 3)
        comparison = run_side_by_side_search(
            query="company that makes phones and laptops with an apple",
            searcher=engine,
            top_k=3,
            snippet_chars=DEFAULT_SNIPPET_MAX_CHARS,
        )

        self.assertEqual(comparison["keyword"], [])
        self.assertIsNone(comparison["semantic_error"])
        self.assertEqual(len(comparison["semantic"]), 3)
        self.assertEqual(comparison["semantic"][0]["document_title"], "Apple Inc.")
        self.assertTrue(comparison["semantic"][0]["score_pct"].endswith("%"))

        # All snippets strictly capped at 200 chars + "..."
        for col_name in ("keyword", "tfidf", "semantic"):
            for item in comparison[col_name]:
                self.assertLessEqual(len(item["snippet"]), DEFAULT_SNIPPET_MAX_CHARS + 3)


if __name__ == "__main__":
    unittest.main()
