"""Named Entity Recognition (NER) module using spaCy (en_core_web_sm).

Extracts ORG, PERSON, DATE, and GPE entities from chunked text during document
ingestion (Rule #2: never executed per user search query).
"""

from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from src.config import config

TARGET_ENTITY_LABELS: Tuple[str, ...] = ("ORG", "PERSON", "DATE", "GPE")


class NERExtractor:
    """Wrapper around spaCy NER pipeline extracting ORG, PERSON, DATE, and GPE entities."""

    def __init__(
        self,
        model_name: str = config.SPACY_MODEL_NAME,
        target_labels: Iterable[str] = TARGET_ENTITY_LABELS,
        nlp: Optional[Any] = None,
    ) -> None:
        self.model_name: str = model_name
        self.target_labels: Tuple[str, ...] = tuple(target_labels)
        self._nlp: Optional[Any] = nlp

    def _load_model(self) -> Any:
        """Lazily loads the spaCy model ONCE into memory."""
        if self._nlp is not None:
            return self._nlp

        try:
            import spacy
        except ModuleNotFoundError as exc:
            if exc.name == "spacy":
                raise ImportError(
                    "spaCy is required for NER extraction. Install it with: pip install spacy"
                ) from exc
            raise

        try:
            # Disable unused pipeline components (tagger, parser, lemmatizer) for faster NER
            self._nlp = spacy.load(
                self.model_name,
                exclude=["tagger", "parser", "attribute_ruler", "lemmatizer"],
            )
        except OSError as exc:
            raise OSError(
                f"spaCy model '{self.model_name}' is not installed. "
                f"Download it with: python -m spacy download {self.model_name}"
            ) from exc

        return self._nlp

    def _collect_entities_from_doc(self, doc: Any) -> Dict[str, List[str]]:
        """Iterates over doc.ents and groups deduplicated target entities by label."""
        result: Dict[str, List[str]] = {label: [] for label in self.target_labels}
        seen: Dict[str, Set[str]] = {label: set() for label in self.target_labels}

        for ent in doc.ents:
            label = ent.label_
            if label in result:
                entity_text = ent.text.strip()
                if entity_text and entity_text not in seen[label]:
                    seen[label].add(entity_text)
                    result[label].append(entity_text)

        return result

    def extract_entities(self, chunk_text: str) -> Dict[str, List[str]]:
        """Extracts ORG, PERSON, DATE, and GPE entities from a single chunk of text.

        Args:
            chunk_text: Pre-chunked document text.

        Returns:
            Dictionary mapping each entity label ('ORG', 'PERSON', 'DATE', 'GPE')
            to a deduplicated list of extracted entity strings.
        """
        empty: Dict[str, List[str]] = {label: [] for label in self.target_labels}
        if not chunk_text or not chunk_text.strip():
            return empty

        nlp = self._load_model()
        doc = nlp(chunk_text)
        return self._collect_entities_from_doc(doc)

    def extract_entities_batch(self, chunks: List[str]) -> List[Dict[str, List[str]]]:
        """Extracts entities across multiple chunks efficiently using nlp.pipe when available."""
        if not chunks:
            return []

        nlp = self._load_model()
        if hasattr(nlp, "pipe"):
            return [
                self._collect_entities_from_doc(doc)
                for doc in nlp.pipe(chunks)
            ]

        return [self.extract_entities(chunk) for chunk in chunks]


_DEFAULT_EXTRACTOR: Optional[NERExtractor] = None


def extract_entities(
    chunk_text: str,
    nlp: Optional[Any] = None,
) -> Dict[str, List[str]]:
    """Convenience function extracting ORG, PERSON, DATE, and GPE entities from a text chunk.

    Uses a cached singleton NERExtractor so en_core_web_sm is loaded only once in memory.
    """
    if nlp is not None:
        return NERExtractor(nlp=nlp).extract_entities(chunk_text)

    global _DEFAULT_EXTRACTOR
    if _DEFAULT_EXTRACTOR is None:
        _DEFAULT_EXTRACTOR = NERExtractor()
    return _DEFAULT_EXTRACTOR.extract_entities(chunk_text)
