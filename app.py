from pathlib import Path
import re
from typing import Any, Dict, List

import streamlit as st

from src.chunker import TextChunker
from src.config import config
from src.database.repository import DatabaseRepository
from src.ner import NERExtractor
from src.search import TFIDFSearchEngine
from src.ui_helpers import DEFAULT_SNIPPET_MAX_CHARS, run_side_by_side_search


def initialize_session_state() -> None:
    """Initializes session state stores for documents and search engines."""
    if "repository" not in st.session_state:
        st.session_state.repository = DatabaseRepository(config.DB_PATH)

    if "search_engine" not in st.session_state:
        st.session_state.search_engine = TFIDFSearchEngine(config.DB_PATH)

    if "uploaded_docs" not in st.session_state:
        st.session_state.uploaded_docs = []

    if "ner_extractor" not in st.session_state:
        st.session_state.ner_extractor = NERExtractor()


def highlight_keyword(text: str, keyword: str) -> str:
    """Highlights keyword matches in snippet using HTML mark tags."""
    if not keyword or not keyword.strip():
        return text
    pattern = re.compile(rf"({re.escape(keyword.strip())})", re.IGNORECASE)
    return pattern.sub(r"**\1**", text)


def render_result_column(
    column: Any,
    header: str,
    subtitle: str,
    results: List[Dict[str, Any]],
    empty_message: str,
    error_message: str = "",
    show_match_count: bool = False,
) -> None:
    """Renders an independent column of search results with percentage scores and safe markdown."""
    with column:
        st.markdown(f"### {header}", unsafe_allow_html=False)
        st.caption(subtitle)
        st.divider()

        if error_message:
            st.error(error_message)
            return

        if not results:
            st.info(empty_message)
            return

        for rank, res in enumerate(results, start=1):
            with st.container(border=True):
                title_col, score_col = st.columns([3, 1])
                title_col.markdown(
                    f"**#{rank} 📄 {res['document_title']}**",
                    unsafe_allow_html=False,
                )
                score_col.markdown(
                    f"**{res['score_pct']}**",
                    unsafe_allow_html=False,
                )

                if show_match_count and "match_count" in res:
                    st.caption(f"Exact occurrences: {res['match_count']}")

                st.markdown(res["snippet"], unsafe_allow_html=False)

                with st.expander("Full chunk"):
                    st.markdown(res["chunk_text"], unsafe_allow_html=False)
                    st.caption(
                        f"Chunk #{res['chunk_index']} | "
                        f"Doc ID: {res['document_id']} | "
                        f"Chunk ID: {res['chunk_id']}"
                    )


def main() -> None:
    st.set_page_config(
        page_title="ML/DL Knowledge Base",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    initialize_session_state()
    repo: DatabaseRepository = st.session_state.repository
    searcher: TFIDFSearchEngine = st.session_state.search_engine

    # --- SIDEBAR: Upload & System Status ---
    with st.sidebar:
        st.title("⚙️ System Control")
        st.write("Intelligent Knowledge Base for ML & Deep Learning")

        doc_count = repo.count_documents()
        chunk_count = repo.count_chunks()

        col1, col2 = st.columns(2)
        col1.metric("Documents", doc_count)
        col2.metric("Chunks", chunk_count)

        st.divider()
        st.subheader("📤 Manual Document Ingestion")
        uploaded_file = st.file_uploader(
            "Upload `.txt` document to knowledge base",
            type=["txt"],
            help="File will be cleaned, chunked with 50-word overlap, and indexed.",
        )

        if uploaded_file is not None:
            file_name = uploaded_file.name
            raw_text = uploaded_file.read().decode("utf-8")
            title = Path(file_name).stem.replace("_", " ").title()

            if st.button("Process & Index Document", use_container_width=True):
                with st.spinner("Chunking, extracting NER entities, and saving to database..."):
                    chunker = TextChunker(
                        chunk_size=config.CHUNK_SIZE_WORDS,
                        overlap=config.CHUNK_OVERLAP_WORDS,
                    )
                    cleaned = chunker.clean_text(raw_text)
                    chunks = chunker.chunk_text(cleaned)

                    # Rule #2: Extract NER entities ONLY at ingestion time
                    chunk_entities = None
                    try:
                        ner_extractor: NERExtractor = st.session_state.ner_extractor
                        chunk_entities = ner_extractor.extract_entities_batch(chunks)
                    except (ImportError, OSError) as err:
                        st.warning(f"NER extraction skipped: {err}")

                    # Persist to SQLite (with N:M entity links if extracted)
                    doc_id = repo.ingest_document_with_chunks(
                        title=title,
                        raw_content=raw_text,
                        chunks=chunks,
                        chunk_entities=chunk_entities,
                    )

                    # Add to session state
                    st.session_state.uploaded_docs.append({
                        "id": doc_id,
                        "title": title,
                        "chunk_count": len(chunks),
                    })

                    # Reload search engine index
                    searcher.reload()
                    st.success(f"Ingested '{title}' (ID: {doc_id}) into {len(chunks)} chunks!")
                    st.rerun()

        st.caption(f"Storage path: `{config.DB_PATH.name}`")

    # --- MAIN VIEW: Tabs ---
    st.title("🧠 ML/DL Knowledge Base")
    st.markdown(
        "Explore and search machine learning knowledge across English Wikipedia articles "
        "using overlapping text chunking (300w / 50w overlap)."
    )

    tab_docs, tab_search = st.tabs(["📚 Documents", "🔍 Search"])

    # --- TAB 1: Documents Viewer ---
    with tab_docs:
        st.subheader("Stored Document Resources")

        all_chunks = repo.get_all_chunks_with_parent_info()
        if not all_chunks:
            st.info("No documents found in database. Ingest documents via the sidebar or run `populate_database.py`.")
        else:
            # Group chunks by document
            docs_summary: Dict[str, Dict[str, Any]] = {}
            for item in all_chunks:
                doc_title = item["document_title"]
                if doc_title not in docs_summary:
                    docs_summary[doc_title] = {
                        "Document ID": item["document_id"],
                        "Title": doc_title,
                        "Chunks Count": 0,
                        "First Chunk Preview": item["chunk_text"][:140] + "...",
                    }
                docs_summary[doc_title]["Chunks Count"] += 1

            summary_list = list(docs_summary.values())
            st.dataframe(
                summary_list,
                use_container_width=True,
                hide_index=True,
            )

            st.divider()
            st.subheader("📖 Document Chunk Inspector")
            selected_title = st.selectbox(
                "Select a document to inspect individual overlapping chunks:",
                options=list(docs_summary.keys()),
            )

            if selected_title:
                selected_chunks = [c for c in all_chunks if c["document_title"] == selected_title]
                st.write(f"Showing **{len(selected_chunks)} chunks** for: `{selected_title}`")

                for ch in selected_chunks:
                    with st.expander(f"Chunk #{ch['chunk_index']} (ID: {ch['chunk_id']})"):
                        st.markdown(ch["chunk_text"])
                        words = ch["chunk_text"].split()
                        st.caption(f"Word count: {len(words)} words")

    # --- TAB 2: Search (3-Column Side-by-Side Comparison) ---
    with tab_search:
        st.subheader("Side-by-Side Search Comparison")
        st.caption(
            "Press Enter in the search bar below to run Keyword, TF-IDF, and Semantic Search "
            "simultaneously across all indexed chunks."
        )

        # Wide bordered search frame
        with st.container(border=True):
            with st.form("comparison_search_form", border=False):
                input_col, topk_col, btn_col = st.columns([5, 1.5, 1.2])
                with input_col:
                    query = st.text_input(
                        "Search query:",
                        value=st.session_state.get("last_query", ""),
                        placeholder="Type a query and press Enter (e.g. 'artificial brain learning from data' or 'neural')...",
                        label_visibility="collapsed",
                    )
                with topk_col:
                    top_k = st.number_input(
                        "Top-K",
                        min_value=1,
                        max_value=20,
                        value=5,
                        step=1,
                        label_visibility="collapsed",
                    )
                with btn_col:
                    submitted = st.form_submit_button(
                        "🔍 Compare",
                        use_container_width=True,
                        type="primary",
                    )

        if submitted and query.strip():
            st.session_state.last_query = query.strip()

        active_query = st.session_state.get("last_query", "").strip()
        if active_query:
            with st.spinner("Evaluating Keyword, TF-IDF, and Semantic Search..."):
                comparison = run_side_by_side_search(
                    query=active_query,
                    searcher=searcher,
                    top_k=int(top_k),
                    snippet_chars=DEFAULT_SNIPPET_MAX_CHARS,
                )

            st.markdown(
                f"Showing top **{int(top_k)}** results per algorithm for: **`{active_query}`**",
                unsafe_allow_html=False,
            )

            col1, col2, col3 = st.columns(3, gap="medium")

            render_result_column(
                column=col1,
                header="🔤 Keyword",
                subtitle="Exact substring match (case-insensitive)",
                results=comparison["keyword"],
                empty_message=f"No exact substring match found for '{active_query}'.",
                show_match_count=True,
            )

            render_result_column(
                column=col2,
                header="📊 TF-IDF",
                subtitle="Sparse matrix • English stop-words removed",
                results=comparison["tfidf"],
                empty_message=f"No lexical TF-IDF match found for '{active_query}'.",
            )

            render_result_column(
                column=col3,
                header="🧠 Semantic",
                subtitle=f"Dense BERT vectors ({config.EMBEDDING_MODEL_NAME}) • Cosine Similarity",
                results=comparison["semantic"],
                empty_message=f"No semantic results available for '{active_query}'.",
                error_message=comparison["semantic_error"] or "",
            )
        else:
            st.info(
                "Enter a search phrase above and press **Enter** to compare Keyword, TF-IDF, "
                "and Semantic Search side by side."
            )


if __name__ == "__main__":
    main()
