"""Retriever agent: fetches relevant semantic context from ChromaDB before SQL generation.

Uses a two-pass strategy that scales independently of dataset size:

Pass 1 — concurrent semantic similarity (per type, independently tuned k):
  - Glossary (k=5): maps business terms/synonyms to tables and columns
  - Metrics   (k=3): surfaces relevant KPI definitions and aggregation logic
  - Examples  (k=3): finds the most similar past question/SQL pairs
  All three queries run concurrently via ThreadPoolExecutor.

Pass 2 — structural join resolution:
  - Table names are extracted from the glossary hits' metadata
  - Only joins that connect those specific tables are returned
  - This avoids semantic mismatch (join descriptions don't resemble questions)
"""

from concurrent.futures import ThreadPoolExecutor

from backend.agents.state import AgentState, get_last_human_message
from backend.semantic.vectorstore import get_joins_for_tables, get_type_retriever


def make_retriever_node():
    """Build the retriever graph node."""

    def retriever_node(state: AgentState) -> dict:
        """Two-pass retrieval: concurrent similarity search then structural join resolution."""
        user_input = get_last_human_message(state)

        # Pass 1: run all three similarity searches concurrently.
        retrievers = {
            "glossary": get_type_retriever("glossary", k=5),
            "metrics":  get_type_retriever("metrics", k=3),
            "examples": get_type_retriever("examples", k=3),
        }
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = {key: pool.submit(r.invoke, user_input) for key, r in retrievers.items()}
            glossary_docs = futures["glossary"].result()
            metrics_docs  = futures["metrics"].result()
            examples_docs = futures["examples"].result()

        # Pass 2: structural join resolution using tables from glossary and metrics hits.
        table_names = {
            doc.metadata["table"]
            for doc in glossary_docs
            if doc.metadata.get("table")
        }
        # Also extract tables from metrics hits (metrics can reference multiple tables)
        for doc in metrics_docs:
            for t in doc.metadata.get("tables", "").split(","):
                t = t.strip()
                if t:
                    table_names.add(t)
        join_docs = get_joins_for_tables(table_names)

        # Assemble context with clearly labelled sections for the SQL agent.
        sections = []
        if glossary_docs:
            sections.append(
                "== GLOSSARY ==\n"
                + "\n\n".join(d.page_content for d in glossary_docs)
            )
        if metrics_docs:
            sections.append(
                "== METRICS ==\n"
                + "\n\n".join(d.page_content for d in metrics_docs)
            )
        if join_docs:
            sections.append(
                "== JOINS ==\n"
                + "\n\n".join(d.page_content for d in join_docs)
            )
        if examples_docs:
            sections.append(
                "== EXAMPLES ==\n"
                + "\n\n".join(d.page_content for d in examples_docs)
            )

        return {"semantic_context": "\n\n".join(sections), "next": "sql_agent"}

    return retriever_node
