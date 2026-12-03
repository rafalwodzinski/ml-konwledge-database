from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Iterable, List
import unittest

from src.database.repository import DatabaseRepository
from src.ner import NERExtractor, TARGET_ENTITY_LABELS, extract_entities


@dataclass
class StubSpan:
    text: str
    label_: str


@dataclass
class StubDoc:
    ents: List[StubSpan]


class StubSpacyNLP:
    """Deterministic spaCy Language stub for offline unit testing."""

    def __init__(self) -> None:
        self.calls: List[str] = []

    def __call__(self, text: str) -> StubDoc:
        self.calls.append(text)
        ents: List[StubSpan] = []
        if "Alan Turing" in text:
            ents.append(StubSpan("Alan Turing", "PERSON"))
        if "Bletchley Park" in text:
            ents.append(StubSpan("Bletchley Park", "GPE"))
        if "1939" in text:
            ents.append(StubSpan("1939", "DATE"))
        if "Google DeepMind" in text:
            ents.append(StubSpan("Google DeepMind", "ORG"))
        if "London" in text:
            ents.append(StubSpan("London", "GPE"))
        # Distractor non-target entity that must be filtered out
        if "100%" in text:
            ents.append(StubSpan("100%", "PERCENT"))
        return StubDoc(ents=ents)

    def pipe(self, texts: Iterable[str]) -> Iterable[StubDoc]:
        for t in texts:
            yield self(t)


class TestNERAndRelationalStorage(unittest.TestCase):
    def setUp(self) -> None:
        self.stub_nlp = StubSpacyNLP()
        self.extractor = NERExtractor(nlp=self.stub_nlp)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_ner.db"
        self.repo = DatabaseRepository(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_extract_entities_dod_sentence(self) -> None:
        snippet = "Alan Turing worked in Bletchley Park in 1939."
        result = extract_entities(snippet, nlp=self.stub_nlp)

        self.assertEqual(set(result.keys()), set(TARGET_ENTITY_LABELS))
        self.assertIn("Alan Turing", result["PERSON"])
        self.assertIn("Bletchley Park", result["GPE"])
        self.assertIn("1939", result["DATE"])
        self.assertEqual(result["ORG"], [])

    def test_filters_out_non_target_labels_and_deduplicates(self) -> None:
        snippet = "Google DeepMind in London achieved 100% accuracy. Google DeepMind expanded in London."
        # Duplicate spans returned by custom stub
        class DupNLP:
            def __call__(self, text: str) -> StubDoc:
                return StubDoc(
                    ents=[
                        StubSpan("Google DeepMind", "ORG"),
                        StubSpan("London", "GPE"),
                        StubSpan("100%", "PERCENT"),
                        StubSpan("Google DeepMind", "ORG"),
                        StubSpan("London", "GPE"),
                    ]
                )

        result = NERExtractor(nlp=DupNLP()).extract_entities(snippet)
        self.assertEqual(result["ORG"], ["Google DeepMind"])
        self.assertEqual(result["GPE"], ["London"])
        self.assertNotIn("PERCENT", result)

    def test_empty_chunk_returns_empty_lists(self) -> None:
        result = self.extractor.extract_entities("   ")
        self.assertEqual(result, {"ORG": [], "PERSON": [], "DATE": [], "GPE": []})
        self.assertEqual(len(self.stub_nlp.calls), 0)

    def test_nm_sqlite_persistence_and_querying(self) -> None:
        chunk_1 = "Alan Turing worked in Bletchley Park in 1939."
        chunk_2 = "In 1939, Google DeepMind did not exist yet in London."

        entities_batch = self.extractor.extract_entities_batch([chunk_1, chunk_2])
        self.repo.ingest_document_with_chunks(
            title="Computing History",
            raw_content=f"{chunk_1} {chunk_2}",
            chunks=[chunk_1, chunk_2],
            chunk_entities=entities_batch,
        )

        # '1939' is shared across 2 chunks (N:M relationship: 1 entity row -> 2 links)
        matches_1939 = self.repo.get_chunks_by_entity("1939", label="DATE")
        self.assertEqual(len(matches_1939), 2)
        self.assertEqual(matches_1939[0]["document_title"], "Computing History")

        # Unique entities: Alan Turing (PERSON), Bletchley Park (GPE), 1939 (DATE),
        # Google DeepMind (ORG), London (GPE) => 5 unique entities, 6 N:M links
        self.assertEqual(self.repo.count_entities(), 5)
        self.assertEqual(self.repo.count_chunk_entity_links(), 6)

        # Verify per-chunk N:M retrieval
        all_chunks = self.repo.get_all_chunks_with_parent_info()
        chunk_1_ents = self.repo.get_entities_for_chunk(all_chunks[0]["chunk_id"])
        self.assertEqual(chunk_1_ents["PERSON"], ["Alan Turing"])
        self.assertEqual(chunk_1_ents["GPE"], ["Bletchley Park"])
        self.assertEqual(chunk_1_ents["DATE"], ["1939"])


if __name__ == "__main__":
    unittest.main()
