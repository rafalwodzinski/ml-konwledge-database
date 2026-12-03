"""Verification script for Definition of Done (Issue #5 - spaCy NER).

Sends the biographical test snippet:
    "Alan Turing worked in Bletchley Park in 1939."
to src/ner.py and verifies:
1. Extracted dictionary contains PERSON (Turing), GPE (Bletchley Park), and DATE (1939).
2. Entities are persisted and retrievable through SQLite N:M tables (entities, chunk_entities).
"""

from pathlib import Path
import sys
import tempfile

# Adjust path to include src
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import config
from src.database.repository import DatabaseRepository
from src.ner import extract_entities

DOD_SENTENCE = "Alan Turing worked in Bletchley Park in 1939."


def main() -> None:
    print(f"--> Running spaCy NER ({config.SPACY_MODEL_NAME}) on DoD snippet:")
    print(f"    \"{DOD_SENTENCE}\"\n")

    entities = extract_entities(DOD_SENTENCE)
    print("--> Extracted NER dictionary:")
    for label, values in entities.items():
        print(f"    {label}: {values}")

    # Verify DoD assertions
    has_turing = any("turing" in p.lower() for p in entities.get("PERSON", []))
    has_bletchley = any("bletchley park" in g.lower() for g in entities.get("GPE", []))
    has_1939 = any("1939" in d for d in entities.get("DATE", []))

    assert has_turing, f"Expected PERSON containing 'Turing', got: {entities}"
    assert has_bletchley, f"Expected GPE containing 'Bletchley Park', got: {entities}"
    assert has_1939, f"Expected DATE containing '1939', got: {entities}"

    # Verify N:M SQLite persistence
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_db = Path(tmp_dir) / "ner_dod_test.db"
        repo = DatabaseRepository(test_db)
        repo.ingest_document_with_chunks(
            title="Alan Turing Biography",
            raw_content=DOD_SENTENCE,
            chunks=[DOD_SENTENCE],
            chunk_entities=[entities],
        )

        matches = repo.get_chunks_by_entity("1939", label="DATE")
        assert len(matches) == 1, f"Expected 1 chunk linked to DATE '1939', got {len(matches)}"
        assert matches[0]["document_title"] == "Alan Turing Biography"
        print(
            f"\n--> SQLite N:M verification OK: {repo.count_entities()} unique entities, "
            f"{repo.count_chunk_entity_links()} chunk-entity links stored."
        )

    print("\n[SUCCESS] Definition of Done satisfied:")
    print("Extracted PERSON (Turing), GPE (Bletchley Park), and DATE (1939) and persisted N:M links!")


if __name__ == "__main__":
    main()
