"""Semantic layer vector store: ingest YAML definitions into ChromaDB for retrieval.

If the schema of stored documents changes (e.g. new metadata fields), delete the
``.chroma/`` directory at the project root so documents are re-ingested on next startup.
"""

from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from backend.semantic.loader import load_yaml

CHROMA_PERSIST_DIR = Path(__file__).resolve().parents[2] / ".chroma"
COLLECTION_NAME = "semantic_layer"


def _build_documents() -> list[Document]:  # pylint: disable=too-many-locals
    """Convert all semantic YAML files into LangChain Documents for ingestion."""
    docs: list[Document] = []

    # Glossary terms
    glossary = load_yaml("glossary.yaml")
    for term, info in glossary.items():
        synonyms = ", ".join(info.get("synonyms", []))
        text = (
            f"Glossary term: {term}\n"
            f"Definition: {info['definition']}\n"
            f"Table: {info.get('table', 'n/a')}\n"
        )
        if info.get("column"):
            text += f"Column: {info['column']}\n"
        if synonyms:
            text += f"Synonyms: {synonyms}\n"
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": "glossary",
                    "term": term,
                    # table stored in metadata so the join resolver can extract it
                    # without parsing page_content.
                    "table": info.get("table", ""),
                },
            )
        )

    # Metrics
    metrics = load_yaml("metrics.yaml")
    for metric in metrics:
        agg = metric.get("aggregation", "")
        col = metric.get("column", metric.get("expression", ""))
        table = metric.get("table", ", ".join(metric.get("tables", [])))
        text = (
            f"Metric: {metric['name']}\n"
            f"Description: {metric['description']}\n"
            f"Table(s): {table}\n"
        )
        if agg:
            text += f"Aggregation: {agg}({table}.{col})\n"
        else:
            text += f"Expression: {col}\n"
        if metric.get("note"):
            text += f"Note: {metric['note']}\n"
        # tables stored in metadata as a comma-separated string (ChromaDB requires
        # scalar metadata values) so callers can identify which tables this metric spans.
        tables_str = metric.get("table", ",".join(metric.get("tables", [])))
        docs.append(
            Document(
                page_content=text,
                metadata={"source": "metrics", "name": metric["name"], "tables": tables_str},
            )
        )

    # Joins
    joins = load_yaml("joins.yaml")
    for join in joins:
        # PyYAML 1.1 parses bare `on` as boolean True; YAML now uses `join_on` to avoid this.
        join_col = join.get("join_on") or join.get("on") or join.get(True, "n/a")
        text = (
            f"Join: {join['left']} {join['type']} JOIN {join['right']} ON {join_col}\n"
            f"Description: {join['description']}\n"
        )
        docs.append(
            Document(
                page_content=text,
                metadata={"source": "joins", "left": join["left"], "right": join["right"]},
            )
        )

    # SQL examples
    examples = load_yaml("examples.yaml")
    for ex in examples:
        text = f"Example question: {ex['question']}\nSQL:\n{ex['sql'].strip()}\n"
        docs.append(
            Document(
                page_content=text,
                metadata={"source": "examples", "question": ex["question"]},
            )
        )

    return docs


@lru_cache(maxsize=1)
def _get_vectorstore() -> Chroma:
    """Build and return the ChromaDB vector store, always re-ingesting on startup.

    The collection is deleted and rebuilt every time the process starts so that
    changes to the semantic layer YAML files are picked up automatically without
    needing to manually delete the ``.chroma/`` directory.
    The ``lru_cache`` ensures the rebuild happens exactly once per process.
    """
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PERSIST_DIR),
    )

    # Always wipe and rebuild so YAML edits take effect on next server restart.
    existing_ids = vectorstore.get()["ids"]
    if existing_ids:
        vectorstore.delete(ids=existing_ids)
    docs = _build_documents()
    vectorstore.add_documents(docs)

    return vectorstore


def get_type_retriever(source: str, k: int):
    """Return a retriever scoped to one semantic source type (glossary/metrics/examples).

    Uses ChromaDB metadata filtering so each type gets an independently tuned k
    and results are never crowded out by other types.

    Args:
        source: One of ``"glossary"``, ``"metrics"``, or ``"examples"``.
        k: Number of documents to return.

    Returns:
        A LangChain ``VectorStoreRetriever``.
    """
    return _get_vectorstore().as_retriever(
        search_kwargs={"k": k, "filter": {"source": source}}
    )


def get_joins_for_tables(table_names: set[str]) -> list[Document]:
    """Return join definitions that reference any of the supplied table names.

    Joins are resolved structurally (not by semantic similarity) — the correct
    join path is determined by which tables appear in the query, not by how
    similar the join description is to the user's question.

    Args:
        table_names: Set of table names extracted from retrieved glossary/metrics docs.
            When empty, all stored joins are returned.

    Returns:
        List of ``Document`` objects for relevant joins.
    """
    raw = _get_vectorstore().get(where={"source": "joins"})
    docs = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(raw["documents"], raw["metadatas"])
    ]
    if not table_names:
        return docs
    return [
        doc for doc in docs
        if doc.metadata.get("left") in table_names
        or doc.metadata.get("right") in table_names
    ]
