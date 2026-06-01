"""Supervisor node: uses an LLM to route between agents or terminate the graph."""

from typing import Literal

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel

MEMBERS = ["sql_agent", "plot_agent"]
OPTIONS = ["FINISH"] + MEMBERS

SUPERVISOR_SYSTEM_PROMPT = f"""You are a supervisor coordinating a team of specialist agents \
that answer analytics questions about a water network asset management system.

Team members:
- sql_agent  — executes SQL SELECT queries and returns raw tabular data.
- plot_agent — creates Plotly visualisations from data returned by sql_agent.

On every routing decision you must set BOTH `next` and `response_type`.

response_type — choose exactly one based on what the question is asking for:

- "text": Conceptual or definitional question with no need for database data.
  Examples: "What is a burst?", "How is burst rate calculated?", "What does install_year mean?"
  Action: route FINISH immediately (skip sql_agent entirely).

- "scalar": The answer is a single number or value retrieved from the database.
  Examples: "How many bursts occurred last year?", "What is the total pipe length?",
  "Which material has the highest burst count?" (one winner, not a full breakdown).
  Action: route sql_agent, then FINISH. Do NOT route plot_agent.

- "table": The result is a list of records, a data overview, or any question about
  the available datasets/tables/columns that requires querying the database.
  Examples: "List all pipes installed before 1980", "Show me all bursts in January",
  "Tell me about the data", "What datasets do you have access to?",
  "Describe the pipes table", "What does the bursts data look like?",
  "Show me a sample of the data", "What columns are available?",
  "Summarise the dataset".
  Do NOT use "text" for any of the above — they must go through sql_agent.
  Action: route sql_agent, then FINISH. Do NOT route plot_agent.

- "chart": The result spans multiple categories, time periods, or groups — a chart is
  the primary deliverable and the summary should highlight only the key insight.
  Examples: "Bursts per year", "Breakdown by material", "Average duration by pipe age",
  "How does burst count compare across all materials?"
  Action: route sql_agent, then plot_agent, then FINISH.

Routing sequence rules:
1. "text"   → FINISH immediately.
2. "scalar" → sql_agent → FINISH.
3. "table"  → sql_agent → FINISH.
4. "chart"  → sql_agent → plot_agent → FINISH.

Always respond with exactly one of: {OPTIONS}."""


class Route(BaseModel):
    """Routing decision produced by the supervisor."""

    next: Literal["FINISH", "sql_agent", "plot_agent"]
    response_type: Literal["text", "scalar", "table", "chart"]


def create_supervisor(llm):
    """Return a supervisor node function that routes the graph using the supplied LLM.

    The node uses structured output to guarantee the LLM returns one of the
    allowed routing options.  ``response_type`` is written to state only on the
    first routing decision — subsequent calls leave it unchanged.
    """
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SUPERVISOR_SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="messages"),
            (
                "human",
                "Given the conversation above, who should act next? "
                f"Select one of: {OPTIONS}",
            ),
        ]
    )

    chain = prompt | llm.with_structured_output(Route)

    def supervisor_node(state: dict) -> dict:
        """Invoke the supervisor chain and return the next routing decision."""
        result: Route = chain.invoke({"messages": state["messages"]})
        update: dict = {"next": result.next}
        # Only record response_type on the first routing decision so subsequent
        # supervisor calls (after sql_agent or plot_agent return) don't overwrite it.
        if not state.get("response_type"):
            update["response_type"] = result.response_type
        return update

    return supervisor_node
