"""Orchestrator: entry point that invokes the LangGraph supervisor agent graph."""

import json
import logging
from collections.abc import Generator

from langchain_core.messages import HumanMessage, SystemMessage

from backend.agents.graph import graph
from backend.core.config import MAX_HISTORY_TURNS, RECURSION_LIMIT
from backend.memory.query_history import get_session_history, store_turn

logger = logging.getLogger(__name__)

# Human-readable labels streamed to the frontend as each node starts.
_NODE_LABELS: dict[str, str] = {
    "supervisor":      "Thinking…",
    "retriever_agent": "Searching knowledge base…",
    "sql_agent":       "Querying database…",
    "plot_agent":      "Creating chart…",
    "summariser":      "Summarising…",
}


def _build_messages(question: str, session_id: str) -> list:
    """Build the message list (history SystemMessage + current HumanMessage)."""
    prior_turns = get_session_history(session_id, max_turns=MAX_HISTORY_TURNS)
    messages: list = []
    if prior_turns:
        history_lines = []
        for turn in prior_turns:
            history_lines.append(f"User: {turn['question']}")
            if turn.get("summary"):
                history_lines.append(f"Assistant: {turn['summary']}")
        messages.append(
            SystemMessage(
                content="Prior conversation context (for reference only):\n"
                + "\n".join(history_lines)
            )
        )
    messages.append(HumanMessage(content=question))
    return messages


def _build_response(question: str, session_id: str, result: dict) -> dict:
    """Parse a completed graph result into the API response dict and persist the turn."""
    sql_results_str = result.get("sql_results", "")
    chart_str = result.get("chart", "")
    summary = result.get("summary", "")

    rows = []
    if sql_results_str:
        try:
            rows = json.loads(sql_results_str)
        except json.JSONDecodeError:
            logger.warning("Failed to parse sql_results JSON; returning empty rows.")
            rows = []

    chart = None
    if chart_str:
        try:
            chart = json.loads(chart_str)
        except json.JSONDecodeError:
            logger.warning("Failed to parse chart JSON; returning null chart.")
            chart = None

    store_turn(
        session_id,
        question,
        summary,
        sql_results_str,
        result.get("response_type", "table"),
        chart_str,
    )

    return {
        "question": question,
        "rows": rows,
        "chart": chart,
        "summary": summary,
        "response_type": result.get("response_type", "table"),
    }


def run_pipeline(question: str, session_id: str = "default") -> dict:
    """Invoke the supervisor graph and return a structured response dict.

    Args:
        question: Natural-language question from the user.
        session_id: UUID identifying the current chat session.

    Returns:
        A dict with keys ``question``, ``rows``, ``chart``, ``summary``, and
        ``response_type``.
    """
    messages = _build_messages(question, session_id)
    try:
        result = graph.invoke({"messages": messages}, {"recursion_limit": RECURSION_LIMIT})
    except Exception as exc:
        logger.exception("Graph invocation failed for session %s", session_id)
        raise RuntimeError("Agent graph failed to produce a response.") from exc
    return _build_response(question, session_id, result)


def stream_pipeline(question: str, session_id: str = "default") -> Generator[str, None, None]:
    """Stream the pipeline as Server-Sent Events, one per completed graph node.

    Yields SSE-formatted strings.  The final event has ``type="result"`` and
    carries the full response payload; progress events have ``type="progress"``.

    Args:
        question: Natural-language question from the user.
        session_id: UUID identifying the current chat session.

    Yields:
        SSE lines (``data: <json>\\n\\n``).
    """
    messages = _build_messages(question, session_id)
    final_state: dict = {}

    for event in graph.stream(
        {"messages": messages},
        {"recursion_limit": RECURSION_LIMIT},
        stream_mode="updates",
    ):
        node_name = next(iter(event), None)
        if node_name is None:
            continue
        final_state.update(event[node_name])
        label = _NODE_LABELS.get(node_name, node_name)
        yield f"data: {json.dumps({'type': 'progress', 'label': label})}\n\n"

    response = _build_response(question, session_id, final_state)
    yield f"data: {json.dumps({'type': 'result', 'payload': response})}\n\n"
