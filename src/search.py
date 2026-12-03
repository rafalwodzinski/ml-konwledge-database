from dataclasses import dataclass
import math
from pathlib import Path
import re
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore

from src.config import config
from src.database.repository import DatabaseRepository
from src.exact_search import ExactMatchResult, search_exact_match

# English stopwords set per scikit-learn specification
ENGLISH_STOP_WORDS = {
    "a", "about", "above", "across", "after", "afterwards", "again", "against", "all",
    "almost", "alone", "along", "already", "also", "although", "always", "am", "among",
    "amongst", "amoungst", "amount", "an", "and", "another", "any", "anyhow", "anyone",
    "anything", "anyway", "anywhere", "are", "around", "as", "at", "back", "be", "became",
    "because", "become", "becomes", "becoming", "been", "before", "beforehand", "behind",
    "being", "below", "beside", "besides", "between", "beyond", "bill", "both", "bottom",
    "but", "by", "call", "can", "cannot", "cant", "co", "con", "could", "couldnt", "cry",
    "de", "describe", "detail", "do", "done", "down", "due", "during", "each", "eg", "eight",
    "either", "eleven", "else", "elsewhere", "empty", "enough", "etc", "even", "ever",
    "every", "everyone", "everything", "everywhere", "except", "few", "fifteen", "fifty",
    "fill", "find", "fire", "first", "five", "for", "former", "formerly", "forty", "found",
    "four", "from", "front", "full", "further", "get", "give", "go", "had", "has", "hasnt",
    "have", "he", "hence", "her", "here", "hereafter", "hereby", "herein", "hereupon", "hers",
    "herself", "him", "himself", "his", "how", "however", "hundred", "i", "ie", "if", "in",
    "inc", "indeed", "interest", "into", "is", "it", "its", "itself", "keep", "last",
    "latter", "latterly", "least", "less", "ltd", "made", "many", "may", "me", "meanwhile",
    "might", "mill", "mine", "more", "moreover", "most", "mostly", "move", "much", "must",
    "my", "myself", "name", "namely", "neither", "never", "nevertheless", "next", "nine",
    "no", "nobody", "none", "noone", "nor", "not", "nothing", "now", "nowhere", "of", "off",
    "often", "on", "once", "one", "only", "onto", "or", "other", "others", "otherwise",
    "our", "ours", "ourselves", "out", "over", "own", "part", "per", "perhaps", "please",
    "put", "rather", "re", "same", "see", "seem", "seemed", "seeming", "seems", "serious",
    "several", "she", "should", "show", "side", "since", "sincere", "six", "sixty", "so",
    "some", "somehow", "someone", "something", "sometime", "sometimes", "somewhere",
    "still", "such", "system", "take", "ten", "than", "that", "the", "their", "them",
    "themselves", "then", "thence", "there", "thereafter", "thereby", "therefore", "therein",
    "thereupon", "these", "they", "thick", "thin", "third", "this", "those", "though",
    "three", "through", "throughout", "thru", "thus", "to", "together", "too", "top",
    "toward", "towards", "twelve", "twenty", "two", "un", "under", "until", "up", "upon",
    "us", "very", "via", "was", "we", "well", "were", "what", "whatever", "when", "whence",
    "whenever", "where", "whereafter", "whereas", "whereby", "wherein", "whereupon",
    "wherever", "whether", "which", "while", "whither", "who", "whoever", "whole", "whom",
    "whose", "why", "will", "with", "within", "without", "would", "yet", "you", "your",
    "yours", "yourself", "yourselves"
}


@dataclass
class SearchResult:
    """Represents a ranked retrieval result with parent document metadata."""
    document_title: str
    chunk_text: str
    score: float
    chunk_id: int
    chunk_index: int
    document_id: int

    def to_dict(self) -> Dict[str, Any]:
        """Serializes result to dictionary format required by UI and API."""
        return {
            "document_title": self.document_title,
            "chunk_text": self.chunk_text,
            "score": round(self.score, 4),
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            "document_id": self.document_id,
        }


class TFIDFSearchEngine:
    """Unified search engine supporting TF-IDF (sparse), Exact Match, and Semantic Search (dense).

    Architectural compliance:
    - Rule #2: Embeddings (all-MiniLM-L6-v2) are computed ONCE at startup/reload or ingestion
      and persisted to SQLite (embedding_blob), never recomputed per user query.
    - Rule #3: TF-IDF strips English stop-words on a sparse matrix; Semantic Search operates
      on raw chunk text using dense float32 NumPy vectors and Cosine Similarity.
    """

    def __init__(
        self,
        db_path: Optional[Path] = None,
        enable_semantic: bool = False,
        semantic_model_name: str = config.EMBEDDING_MODEL_NAME,
        semantic_model: Optional[Any] = None,
    ) -> None:
        self.repository = DatabaseRepository(db_path or config.DB_PATH)
        self.chunk_metadata: List[Dict[str, Any]] = []
        self._sklearn_vectorizer = None
        self._sklearn_matrix = None
        self._pure_python_mode = False

        # Semantic search state (Rule #2)
        self.semantic_model_name: str = semantic_model_name
        self._semantic_model: Optional[Any] = semantic_model
        self._semantic_enabled: bool = enable_semantic or (semantic_model is not None)
        self._semantic_index_ready: bool = False
        self.chunk_embeddings: Optional[Any] = None

        # Try initializing with scikit-learn
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            self._TfidfVectorizer = TfidfVectorizer
            self._cosine_similarity = cosine_similarity
        except ImportError:
            self._TfidfVectorizer = None
            self._cosine_similarity = None
            self._pure_python_mode = True

        # Fit TF-IDF vectorizer ONCE upon initialization
        self._fit_index()

        # Optionally pre-compute / load semantic embeddings ONCE at startup
        if self._semantic_enabled:
            self._fit_semantic_index()

    def _fit_index(self) -> None:
        """Fetches all chunks from SQLite and builds the TF-IDF representation."""
        self.chunk_metadata = self.repository.get_all_chunks_with_parent_info()
        if not self.chunk_metadata:
            return

        corpus = [record["chunk_text"] for record in self.chunk_metadata]

        if not self._pure_python_mode and self._TfidfVectorizer is not None:
            # Production scikit-learn implementation (Rule #3)
            self._sklearn_vectorizer = self._TfidfVectorizer(
                stop_words="english",
                lowercase=True,
                norm="l2",
            )
            self._sklearn_matrix = self._sklearn_vectorizer.fit_transform(corpus)
        else:
            # Resilient built-in pure Python fallback
            self._build_pure_python_tfidf(corpus)

    def _build_pure_python_tfidf(self, corpus: List[str]) -> None:
        """Lightweight pure-python fallback for environments without scikit-learn installed."""
        num_docs = len(corpus)
        doc_freq: Dict[str, int] = {}
        tokenized_docs: List[List[str]] = []

        for doc in corpus:
            tokens = re.findall(r"\b[a-zA-Z]{2,}\b", doc.lower())
            filtered = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
            tokenized_docs.append(filtered)
            for token in set(filtered):
                doc_freq[token] = doc_freq.get(token, 0) + 1

        self.idf: Dict[str, float] = {
            t: math.log((1 + num_docs) / (1 + df)) + 1.0
            for t, df in doc_freq.items()
        }

        self.doc_vectors: List[Dict[str, float]] = []
        for tokens in tokenized_docs:
            tf: Dict[str, float] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0.0) + 1.0
            total_tokens = len(tokens) or 1
            vector: Dict[str, float] = {}
            norm_sq = 0.0
            for t, count in tf.items():
                val = (count / total_tokens) * self.idf.get(t, 1.0)
                vector[t] = val
                norm_sq += val * val
            norm = math.sqrt(norm_sq) or 1.0
            self.doc_vectors.append({t: v / norm for t, v in vector.items()})

    def reload(self) -> None:
        """Refreshes TF-IDF and (if enabled) semantic indexes after database updates."""
        self._fit_index()
        if self._semantic_enabled or self._semantic_index_ready:
            self._fit_semantic_index()

    def _load_semantic_model(self) -> Any:
        """Lazily loads SentenceTransformer model ONCE and enforces token truncation <= 512."""
        if self._semantic_model is not None:
            return self._semantic_model

        try:
            from sentence_transformers import SentenceTransformer
        except ModuleNotFoundError as exc:
            if exc.name == "sentence_transformers":
                raise ImportError(
                    "sentence-transformers is required for semantic search. "
                    "Install it with: pip install sentence-transformers"
                ) from exc
            raise

        model = SentenceTransformer(self.semantic_model_name)
        # Enforce max sequence length <= 512 and tokenizer truncation safety
        current_max = getattr(model, "max_seq_length", 512)
        model.max_seq_length = min(current_max, 512) if current_max else 512
        if hasattr(model, "tokenizer") and model.tokenizer is not None:
            model.tokenizer.model_max_length = model.max_seq_length

        self._semantic_model = model
        return self._semantic_model

    @staticmethod
    def _serialize_vector(vec: Sequence[float]) -> bytes:
        """Serializes a 1D float32 embedding vector into raw bytes for SQLite BLOB storage."""
        if np is not None:
            return np.asarray(vec, dtype=np.float32).tobytes()
        return struct.pack(f"<{len(vec)}f", *[float(v) for v in vec])

    @staticmethod
    def _deserialize_vector(blob: bytes) -> Any:
        """Deserializes SQLite BLOB bytes back into a float32 NumPy array (or list fallback)."""
        if np is not None:
            return np.frombuffer(blob, dtype=np.float32).copy()
        count = len(blob) // 4
        return list(struct.unpack(f"<{count}f", blob))

    def _encode_texts(self, texts: List[str]) -> Any:
        """Encodes raw text strings into dense float32 NumPy embeddings with truncation."""
        model = self._load_semantic_model()
        # SentenceTransformer.encode invokes the underlying tokenizer with truncation=True
        # up to model.max_seq_length and converts output tensors directly to NumPy arrays.
        raw_embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        if np is not None:
            arr = np.asarray(raw_embeddings, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            return arr
        return [list(map(float, row)) for row in raw_embeddings]

    def _fit_semantic_index(self) -> None:
        """Maps all database chunks to dense vectors ONCE (reusing persisted SQLite blobs)."""
        if not self.chunk_metadata:
            self.chunk_metadata = self.repository.get_all_chunks_with_parent_info()

        if not self.chunk_metadata:
            self.chunk_embeddings = None
            self._semantic_index_ready = True
            return

        vectors: List[Optional[Any]] = [None] * len(self.chunk_metadata)
        missing_indices: List[int] = []
        missing_texts: List[str] = []

        for idx, record in enumerate(self.chunk_metadata):
            blob = record.get("embedding_blob")
            if blob:
                vectors[idx] = self._deserialize_vector(blob)
            else:
                missing_indices.append(idx)
                # Rule #3: Semantic search operates on raw chunk text (no stop-word stripping)
                missing_texts.append(record["chunk_text"])

        if missing_texts:
            computed = self._encode_texts(missing_texts)
            blobs_to_persist: List[Tuple[bytes, int]] = []
            for local_i, global_idx in enumerate(missing_indices):
                vec = computed[local_i]
                vectors[global_idx] = vec
                blob = self._serialize_vector(vec)
                self.chunk_metadata[global_idx]["embedding_blob"] = blob
                blobs_to_persist.append((blob, int(self.chunk_metadata[global_idx]["chunk_id"])))

            self.repository.update_chunk_embeddings(blobs_to_persist)

        if np is not None:
            self.chunk_embeddings = np.vstack(vectors).astype(np.float32)
        else:
            self.chunk_embeddings = vectors

        self._semantic_index_ready = True

    def _compute_dense_cosine_similarities(self, query_embedding: Any) -> List[float]:
        """Computes Cosine Similarity between a 1xD query embedding and NxD chunk matrix."""
        if self.chunk_embeddings is None:
            return []

        if np is not None:
            q_mat = np.asarray(query_embedding, dtype=np.float32)
            if q_mat.ndim == 1:
                q_mat = q_mat.reshape(1, -1)

            if self._cosine_similarity is not None:
                sims = self._cosine_similarity(q_mat, self.chunk_embeddings).flatten()
                return [float(s) for s in sims]

            q_vec = q_mat[0]
            q_norm = float(np.linalg.norm(q_vec))
            if q_norm == 0.0:
                return [0.0] * len(self.chunk_embeddings)
            doc_norms = np.linalg.norm(self.chunk_embeddings, axis=1) * q_norm
            dots = self.chunk_embeddings @ q_vec
            sims = np.divide(
                dots,
                doc_norms,
                out=np.zeros(len(self.chunk_embeddings), dtype=np.float32),
                where=doc_norms > 0,
            )
            return [float(s) for s in sims]

        # Pure-Python cosine similarity fallback (e.g. unit tests without numpy)
        q_vec = query_embedding[0] if isinstance(query_embedding[0], (list, tuple)) else query_embedding
        q_norm = math.sqrt(sum(v * v for v in q_vec))
        if q_norm == 0.0:
            return [0.0] * len(self.chunk_embeddings)

        scores: List[float] = []
        for doc_vec in self.chunk_embeddings:
            doc_norm = math.sqrt(sum(v * v for v in doc_vec))
            if doc_norm == 0.0:
                scores.append(0.0)
            else:
                dot = sum(a * b for a, b in zip(q_vec, doc_vec))
                scores.append(dot / (q_norm * doc_norm))
        return scores

    def search_semantic(
        self, query: str, top_k: int = config.DEFAULT_TOP_K
    ) -> List[Dict[str, Any]]:
        """Performs semantic similarity search using dense BERT embeddings (all-MiniLM-L6-v2).

        Args:
            query: Natural language user query.
            top_k: Maximum number of top-ranked results to return.

        Returns:
            List of ranked result dicts with parent document_title, chunk_text,
            and cosine similarity score rounded to 4 decimal places.
        """
        if not query or not query.strip():
            return []

        if not self._semantic_index_ready:
            self._fit_semantic_index()

        if self.chunk_embeddings is None or not self.chunk_metadata:
            return []

        query_embedding = self._encode_texts([query.strip()])
        similarities = self._compute_dense_cosine_similarities(query_embedding)

        ranked_indices = sorted(
            range(len(similarities)),
            key=lambda i: similarities[i],
            reverse=True,
        )

        results: List[Dict[str, Any]] = []
        for idx in ranked_indices[:top_k]:
            record = self.chunk_metadata[idx]
            results.append(
                SearchResult(
                    document_title=record["document_title"],
                    chunk_text=record["chunk_text"],
                    score=similarities[idx],
                    chunk_id=record["chunk_id"],
                    chunk_index=record["chunk_index"],
                    document_id=record["document_id"],
                ).to_dict()
            )

        return results

    def search_tfidf(self, query: str, top_k: int = config.DEFAULT_TOP_K) -> List[Dict[str, Any]]:
        """Converts user query, calculates cosine similarity and returns ranked results.

        Args:
            query: User search text.
            top_k: Number of highest ranking results to return (default: 5).

        Returns:
            List of dictionaries containing document_title, chunk_text, and TF-IDF score.
        """
        if not query or not query.strip() or not self.chunk_metadata:
            return []

        if not self._pure_python_mode and self._sklearn_vectorizer is not None:
            query_vec = self._sklearn_vectorizer.transform([query])
            similarities = self._cosine_similarity(query_vec, self._sklearn_matrix).flatten()
            ranked_indices = similarities.argsort()[::-1]

            results: List[Dict[str, Any]] = []
            for idx in ranked_indices:
                score = float(similarities[idx])
                if score <= 0.0 and len(results) >= 1:
                    break
                record = self.chunk_metadata[idx]
                results.append(
                    SearchResult(
                        document_title=record["document_title"],
                        chunk_text=record["chunk_text"],
                        score=score,
                        chunk_id=record["chunk_id"],
                        chunk_index=record["chunk_index"],
                        document_id=record["document_id"],
                    ).to_dict()
                )
                if len(results) >= top_k:
                    break
            return results

        # Pure Python fallback ranking
        query_tokens = [
            t for t in re.findall(r"\b[a-zA-Z]{2,}\b", query.lower())
            if t not in ENGLISH_STOP_WORDS
        ]
        if not query_tokens:
            return []

        q_tf: Dict[str, float] = {}
        for t in query_tokens:
            q_tf[t] = q_tf.get(t, 0.0) + 1.0
        q_norm_sq = 0.0
        q_vec: Dict[str, float] = {}
        for t, count in q_tf.items():
            val = (count / len(query_tokens)) * self.idf.get(t, 1.0)
            q_vec[t] = val
            q_norm_sq += val * val
        q_norm = math.sqrt(q_norm_sq) or 1.0
        normalized_q = {t: v / q_norm for t, v in q_vec.items()}

        scored: List[tuple[int, float]] = []
        for idx, doc_vec in enumerate(self.doc_vectors):
            dot_product = sum(weight * doc_vec.get(term, 0.0) for term, weight in normalized_q.items())
            scored.append((idx, dot_product))

        scored.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in scored:
            if score <= 0.0 and len(results) >= 1:
                break
            record = self.chunk_metadata[idx]
            results.append(
                SearchResult(
                    document_title=record["document_title"],
                    chunk_text=record["chunk_text"],
                    score=score,
                    chunk_id=record["chunk_id"],
                    chunk_index=record["chunk_index"],
                    document_id=record["document_id"],
                ).to_dict()
            )
            if len(results) >= top_k:
                break

        return results

    def search_exact(self, query: str, top_k: int = config.DEFAULT_TOP_K) -> List[Dict[str, Any]]:
        """Exact substring search across loaded chunks."""
        matches = search_exact_match(query, self.chunk_metadata)
        return matches[:top_k]

