import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

from src.config import config
from src.database.connection import db_session, get_db_connection, init_database


class DatabaseRepository:
    """Handles CRUD operations for documents and their overlapping chunks."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or config.DB_PATH
        init_database(self.db_path)

    def insert_document(
        self, title: str, raw_content: str, url: Optional[str] = None
    ) -> int:
        """Inserts a parent document record or returns existing ID if title exists."""
        with db_session(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO documents (title, url, raw_content)
                VALUES (?, ?, ?)
                ON CONFLICT(title) DO UPDATE SET
                    url = excluded.url,
                    raw_content = excluded.raw_content
                RETURNING id;
                """,
                (title, url, raw_content),
            )
            row = cursor.fetchone()
            if row:
                return int(row["id"])

            # Fallback if SQLite version does not support RETURNING with ON CONFLICT
            cursor.execute("SELECT id FROM documents WHERE title = ?;", (title,))
            existing = cursor.fetchone()
            return int(existing["id"])

    def insert_chunks(self, document_id: int, chunks: List[str]) -> List[int]:
        """Inserts text chunks for a given parent document ID and returns their IDs."""
        with db_session(self.db_path) as conn:
            cursor = conn.cursor()
            # Clear previous chunks (and cascaded chunk_entities links) if re-indexing
            cursor.execute("DELETE FROM chunks WHERE document_id = ?;", (document_id,))

            chunk_ids: List[int] = []
            for idx, chunk_text in enumerate(chunks):
                cursor.execute(
                    """
                    INSERT INTO chunks (document_id, chunk_index, chunk_text)
                    VALUES (?, ?, ?);
                    """,
                    (document_id, idx, chunk_text),
                )
                chunk_ids.append(int(cursor.lastrowid))

            return chunk_ids

    def save_chunk_entities(
        self,
        chunk_id: int,
        entities_by_label: Dict[str, List[str]],
    ) -> None:
        """Persists extracted NER entities for a chunk using N:M relational tables."""
        with db_session(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE chunks SET entities_json = ? WHERE id = ?;",
                (json.dumps(entities_by_label, ensure_ascii=False), chunk_id),
            )
            cursor.execute("DELETE FROM chunk_entities WHERE chunk_id = ?;", (chunk_id,))

            for label, entity_texts in entities_by_label.items():
                for text in entity_texts:
                    cleaned = text.strip()
                    if not cleaned:
                        continue
                    cursor.execute(
                        """
                        INSERT OR IGNORE INTO entities (text, label)
                        VALUES (?, ?);
                        """,
                        (cleaned, label),
                    )
                    cursor.execute(
                        "SELECT id FROM entities WHERE text = ? AND label = ?;",
                        (cleaned, label),
                    )
                    row = cursor.fetchone()
                    if row is not None:
                        cursor.execute(
                            """
                            INSERT OR IGNORE INTO chunk_entities (chunk_id, entity_id)
                            VALUES (?, ?);
                            """,
                            (chunk_id, int(row["id"])),
                        )

    def ingest_document_with_chunks(
        self,
        title: str,
        raw_content: str,
        chunks: List[str],
        url: Optional[str] = None,
        chunk_entities: Optional[List[Dict[str, List[str]]]] = None,
    ) -> int:
        """Atomically stores parent document, its overlapping chunks, and optional NER links."""
        doc_id = self.insert_document(title=title, raw_content=raw_content, url=url)
        chunk_ids = self.insert_chunks(document_id=doc_id, chunks=chunks)

        if chunk_entities is not None:
            for chunk_id, entities_map in zip(chunk_ids, chunk_entities):
                self.save_chunk_entities(chunk_id=chunk_id, entities_by_label=entities_map)

        return doc_id

    def get_entities_for_chunk(self, chunk_id: int) -> Dict[str, List[str]]:
        """Retrieves all linked NER entities for a chunk grouped by label via N:M join."""
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT e.label AS label, e.text AS text
                FROM entities e
                JOIN chunk_entities ce ON ce.entity_id = e.id
                WHERE ce.chunk_id = ?
                ORDER BY e.label ASC, e.text ASC;
                """,
                (chunk_id,),
            )
            grouped: Dict[str, List[str]] = {}
            for row in cursor.fetchall():
                grouped.setdefault(row["label"], []).append(row["text"])
            return grouped

    def get_chunks_by_entity(
        self,
        entity_text: str,
        label: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Finds all chunks (with parent document titles) linked to a given entity."""
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            if label:
                cursor.execute(
                    """
                    SELECT
                        c.id AS chunk_id,
                        c.chunk_index AS chunk_index,
                        c.chunk_text AS chunk_text,
                        d.id AS document_id,
                        d.title AS document_title,
                        e.text AS entity_text,
                        e.label AS entity_label
                    FROM entities e
                    JOIN chunk_entities ce ON ce.entity_id = e.id
                    JOIN chunks c ON c.id = ce.chunk_id
                    JOIN documents d ON d.id = c.document_id
                    WHERE LOWER(e.text) = LOWER(?) AND e.label = ?
                    ORDER BY c.id ASC;
                    """,
                    (entity_text, label),
                )
            else:
                cursor.execute(
                    """
                    SELECT
                        c.id AS chunk_id,
                        c.chunk_index AS chunk_index,
                        c.chunk_text AS chunk_text,
                        d.id AS document_id,
                        d.title AS document_title,
                        e.text AS entity_text,
                        e.label AS entity_label
                    FROM entities e
                    JOIN chunk_entities ce ON ce.entity_id = e.id
                    JOIN chunks c ON c.id = ce.chunk_id
                    JOIN documents d ON d.id = c.document_id
                    WHERE LOWER(e.text) = LOWER(?)
                    ORDER BY c.id ASC;
                    """,
                    (entity_text,),
                )
            return [dict(row) for row in cursor.fetchall()]

    def get_all_chunks_with_parent_info(self) -> List[Dict[str, Any]]:
        """Retrieves all chunks (including optional embedding blobs) joined with parent title."""
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT
                    c.id AS chunk_id,
                    c.chunk_index AS chunk_index,
                    c.chunk_text AS chunk_text,
                    c.embedding_blob AS embedding_blob,
                    d.id AS document_id,
                    d.title AS document_title
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
                ORDER BY c.id ASC;
                """
            )
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def update_chunk_embeddings(self, chunk_embeddings: List[Tuple[bytes, int]]) -> None:
        """Persists pre-computed float32 embedding blobs for chunks in a single transaction.

        Args:
            chunk_embeddings: List of (embedding_blob_bytes, chunk_id) tuples.
        """
        if not chunk_embeddings:
            return
        with db_session(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.executemany(
                """
                UPDATE chunks
                SET embedding_blob = ?
                WHERE id = ?;
                """,
                chunk_embeddings,
            )

    def count_documents(self) -> int:
        """Returns total count of stored parent documents."""
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) AS total FROM documents;")
            return int(cursor.fetchone()["total"])

    def count_chunks(self) -> int:
        """Returns total count of stored chunks."""
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) AS total FROM chunks;")
            return int(cursor.fetchone()["total"])

    def count_entities(self) -> int:
        """Returns total count of unique extracted NER entities."""
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) AS total FROM entities;")
            return int(cursor.fetchone()["total"])

    def count_chunk_entity_links(self) -> int:
        """Returns total count of N:M links between chunks and entities."""
        with get_db_connection(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) AS total FROM chunk_entities;")
            return int(cursor.fetchone()["total"])

