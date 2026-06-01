"""LangGraph graph construction: wires the supervisor, SQL agent, and plot agent together."""

from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, StateGraph

from backend.agents.plot_agent import make_plot_node
from backend.agents.retriever_agent import make_retriever_node
from backend.agents.sql_agent import make_sql_node
from backend.agents.state import AgentState
from backend.agents.supervisor import create_supervisor
from backend.core.llm import get_llm

# Summariser prompts keyed by response_type — selected at runtime inside summariser_node.
_SUMMARISER_PROMPTS: dict[str, str] = {
    "text": (
        "You are a concise analytics assistant for a water network asset management system."
        " Answer the user's question directly and clearly in 2-4 sentences using your domain"
        " knowledge. Do not refer to a database, SQL, or any data results."
    ),
    "scalar": (
        "You are a concise analytics assistant."
        " The query returned a single value. State the answer in one clear sentence that"
        " incorporates the specific number. Do not show tables or lists."
    ),
    "table": (
        "You are a concise analytics assistant."
        " The results are shown in the table below. Write one short sentence (10-15 words)"
        ' that simply references the table — for example "Here are the matching records:"'
        ' or "The table below shows the results."'
        " Do not summarise or describe the data values."
        " Do not include JSON, SQL, or code blocks."
    ),
    "chart": (
        "You are a concise analytics assistant."
        " The chart above shows the data. Write exactly one sentence highlighting the single"
        " most important insight — for example the highest category, the overall trend, or a"
        " notable outlier. Do not list all values; let the chart speak for itself."
    ),
}


def build_graph():
    """Construct and compile the supervisor multi-agent LangGraph graph.

    Graph topology::

        START → supervisor ─┬→ retriever_agent → sql_agent → supervisor
                            ├→ plot_agent → supervisor
                            └→ summariser → END

    The supervisor classifies ``response_type`` on its first routing decision,
    which governs whether the plot agent is invoked and which summariser prompt
    is used.

    Returns:
        A compiled ``langgraph.graph.CompiledGraph`` ready for ``.invoke()``.
    """
    llm = get_llm()

    supervisor_node = create_supervisor(llm)
    retriever_node = make_retriever_node()
    sql_node = make_sql_node(llm)
    plot_node = make_plot_node(llm)

    def summariser_node(state: AgentState) -> dict:
        """Generate a natural-language summary, framed by response_type."""
        rt = state.get("response_type", "table")
        prompt = _SUMMARISER_PROMPTS.get(rt, _SUMMARISER_PROMPTS["table"])
        messages = [SystemMessage(content=prompt)] + list(state["messages"])
        result = llm.invoke(messages)
        return {"summary": result.content}

    workflow = StateGraph(AgentState)

    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("retriever_agent", retriever_node)
    workflow.add_node("sql_agent", sql_node)
    workflow.add_node("plot_agent", plot_node)
    workflow.add_node("summariser", summariser_node)

    workflow.add_edge(START, "supervisor")

    workflow.add_conditional_edges(
        "supervisor",
        lambda state: state["next"],
        {
            "sql_agent": "retriever_agent",
            "plot_agent": "plot_agent",
            "FINISH": "summariser",
        },
    )

    workflow.add_edge("retriever_agent", "sql_agent")
    workflow.add_edge("sql_agent", "supervisor")
    workflow.add_edge("plot_agent", "summariser")
    workflow.add_edge("summariser", END)

    return workflow.compile()


# Module-level singleton — built once when the module is first imported by FastAPI.
try:
    graph = build_graph()
except Exception as _exc:
    raise RuntimeError(f"Failed to build agent graph at startup: {_exc}") from _exc
