from pathlib import Path
import tempfile
from typing import Any, List
import unittest

from src.database.repository import DatabaseRepository
from src.search import TFIDFSearchEngine


class StubSentenceTransformer:
    """Deterministic stub mimicking SentenceTransformer.encode for offline unit tests."""

    def __init__(self) -> None:
        self.max_seq_length = 256
        self.encode_calls: List[List[str]] = []

    def encode(
        self,
        texts: List[str],
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> List[List[float]]:
        self.encode_calls.append(list(texts))
        vectors: List[List[float]] = []
        for text in texts:
            lower = text.lower()
            # 3D semantic space: [consumer_tech, neural_ml, optimization]
            v_tech = 1.0 if any(k in lower for k in ("apple", "iphone", "macbook", "phones", "laptops")) else 0.05
            v_ml = 1.0 if any(k in lower for k in ("neural", "transformer", "deep learning", "bert")) else 0.05
            v_opt = 1.0 if any(k in lower for k in ("gradient", "descent", "optimization")) else 0.05
            vectors.append([v_tech, v_ml, v_opt])
        return vectors


class TestSemanticSearch(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_semantic.db"
        self.repo = DatabaseRepository(self.db_path)

        self.repo.ingest_document_with_chunks(
            title="Apple Inc.",
            raw_content="Apple Inc. designs iPhone smartphones and MacBook laptops.",
            chunks=["Apple Inc. designs iPhone smartphones and MacBook laptops with an apple logo."],
        )
        self.repo.ingest_document_with_chunks(
            title="Deep Learning",
            raw_content="Deep learning uses neural networks and transformer architectures.",
            chunks=["Deep learning uses neural networks and transformer architectures."],
        )
        self.repo.ingest_document_with_chunks(
            title="Gradient Descent",
            raw_content="Gradient descent is an optimization algorithm.",
            chunks=["Gradient descent is an optimization algorithm for minimizing loss."],
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_semantic_search_ranks_apple_first_and_rounds_score(self) -> None:
        stub_model = StubSentenceTransformer()
        engine = TFIDFSearchEngine(
            db_path=self.db_path,
            enable_semantic=True,
            semantic_model=stub_model,
        )

        # Startup embedded all 3 chunks in a single batch call
        self.assertEqual(len(stub_model.encode_calls), 1)
        self.assertEqual(len(stub_model.encode_calls[0]), 3)

        results = engine.search_semantic(
            "company that makes phones and laptops with an apple", top_k=3
        )
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0]["document_title"], "Apple Inc.")
        self.assertGreater(results[0]["score"], 0.4)

        # Verify score precision (at most 4 decimal places)
        for res in results:
            self.assertEqual(res["score"], round(res["score"], 4))

        # Query only encoded the single query string, never re-encoded DB chunks
        self.assertEqual(len(stub_model.encode_calls), 2)
        self.assertEqual(len(stub_model.encode_calls[1]), 1)

    def test_embeddings_persisted_across_restarts(self) -> None:
        stub_first = StubSentenceTransformer()
        TFIDFSearchEngine(
            db_path=self.db_path,
            enable_semantic=True,
            semantic_model=stub_first,
        )
        self.assertEqual(len(stub_first.encode_calls), 1)

        # Restart engine against the same SQLite DB -> should load blobs without calling encode()
        stub_second = StubSentenceTransformer()
        restarted_engine = TFIDFSearchEngine(
            db_path=self.db_path,
            enable_semantic=True,
            semantic_model=stub_second,
        )
        self.assertEqual(len(stub_second.encode_calls), 0)

        results = restarted_engine.search_semantic("transformer neural network", top_k=1)
        self.assertEqual(results[0]["document_title"], "Deep Learning")
        self.assertEqual(len(stub_second.encode_calls), 1)

    def test_reload_encodes_only_newly_added_chunks(self) -> None:
        stub_model = StubSentenceTransformer()
        engine = TFIDFSearchEngine(
            db_path=self.db_path,
            enable_semantic=True,
            semantic_model=stub_model,
        )
        self.assertEqual(len(stub_model.encode_calls), 1)

        # Add a 4th document and reload
        self.repo.ingest_document_with_chunks(
            title="BERT Model",
            raw_content="BERT is a transformer language model.",
            chunks=["BERT is a transformer language model for NLP."],
        )
        engine.reload()

        # Only the 1 new chunk should have been encoded
        self.assertEqual(len(stub_model.encode_calls), 2)
        self.assertEqual(len(stub_model.encode_calls[1]), 1)

    def test_empty_semantic_query(self) -> None:
        stub_model = StubSentenceTransformer()
        engine = TFIDFSearchEngine(
            db_path=self.db_path,
            enable_semantic=True,
            semantic_model=stub_model,
        )
        self.assertEqual(engine.search_semantic(""), [])
        self.assertEqual(engine.search_semantic("   "), [])


if __name__ == "__main__":
    unittest.main()
