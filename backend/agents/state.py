"""Shared LangGraph state definition and utilities for the supervisor agent graph."""

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State threaded through every node in the supervisor graph.

    Attributes:
        messages: Full conversation history; new messages are appended via the
            ``add_messages`` reducer so nodes never overwrite earlier turns.
        next: Name of the agent to invoke next, or ``"FINISH"`` to end the graph.
        sql_results: Raw JSON string produced by the SQL agent's ``execute_sql``
            tool call; passed to the plot agent so it can visualise the data.
        semantic_context: Relevant semantic layer documents retrieved from ChromaDB
            by the retriever agent; injected into the SQL agent's system prompt.
        chart: Plotly figure JSON string produced by the plot agent's
            ``create_plotly_chart`` tool call; surfaced in the API response.
        summary: Natural-language summary of the analysis produced by the
            summariser node before the graph terminates.
        response_type: Intent classification set by the supervisor on its first
            routing decision.  One of ``"text"`` (conceptual, no SQL),
            ``"scalar"`` (single value from SQL), ``"table"`` (multi-record
            result), or ``"chart"`` (aggregation — sql_agent then plot_agent).
    """

    messages: Annotated[list[BaseMessage], add_messages]
    next: str
    semantic_context: str
    sql_results: str
    chart: str
    summary: str
    response_type: str


def get_last_human_message(state: AgentState) -> str:
    """Return the content of the most recent HumanMessage in state, or empty string."""
    return next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        "",
    )


def invoke_react_agent(
    agent: Any, system_prompt: str, user_input: str
) -> tuple[list[BaseMessage], AIMessage]:
    """Invoke a pre-compiled ReAct agent and return its messages and final AIMessage.

    The final AIMessage is the last message without pending tool calls.  An empty
    AIMessage is returned as a safe fallback if no such message exists.
    """
    result = agent.invoke(
        {
            "messages": [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_input),
            ]
        }
    )
    messages: list[BaseMessage] = result["messages"]
    final_ai = next(
        (m for m in reversed(messages) if isinstance(m, AIMessage) and not m.tool_calls),
        AIMessage(content=""),
    )
    return messages, final_ai
