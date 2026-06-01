"""Plot agent: creates Plotly chart specifications from SQL query result data."""

import json
from io import StringIO

import pandas as pd
import plotly.express as px
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from backend.agents.state import AgentState, get_last_human_message, invoke_react_agent

PLOT_AGENT_SYSTEM_PROMPT = """
You are a data visualisation specialist for a water network analytics application.

You will be given query results as JSON. Your job is to call create_plotly_chart with the
most appropriate chart type, sensible column choices, and a descriptive title.

Supported chart types: bar, line, scatter, pie.

For multi-series charts (e.g. bursts per year split by material, or any query whose
results have a category column alongside a numeric column), always pass that category
column as color_column. This produces one line/bar series per category.
Example: year on x_column, burst_count on y_column, material on color_column.

Return only the result of the tool call; do not add any extra commentary."""


@tool
def create_plotly_chart(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    data_json: str,
    chart_type: str,
    x_column: str,
    y_column: str,
    title: str,
    color_column: str = "",
) -> str:
    """Create a Plotly chart from JSON data and return the Plotly figure as a JSON string.

    Args:
        data_json: JSON array of row objects (output of execute_sql).
        chart_type: One of ``bar``, ``line``, ``scatter``, or ``pie``.
        x_column: Column name to use for the x-axis (or ``names`` for pie).
        y_column: Column name to use for the y-axis (or ``values`` for pie).
        title: Descriptive chart title.
        color_column: Optional column used to split data into separate coloured
            series (e.g. ``material`` for a per-material breakdown). Leave empty
            for a single-series chart.

    Returns:
        Plotly figure serialised as a JSON string.
    """
    df = pd.read_json(StringIO(data_json))
    chart_type = chart_type.lower()
    color = color_column if color_column and color_column in df.columns else None

    if chart_type == "line":
        fig = px.line(df, x=x_column, y=y_column, color=color, title=title)
    elif chart_type == "scatter":
        fig = px.scatter(df, x=x_column, y=y_column, color=color, title=title)
    elif chart_type == "pie":
        fig = px.pie(df, names=x_column, values=y_column, title=title)
    else:
        fig = px.bar(df, x=x_column, y=y_column, color=color, title=title,
                     barmode="group")

    return fig.to_json()


plot_tools = [create_plotly_chart]


def make_plot_node(llm):
    """Build the plot_agent graph node using the supplied LLM.

    The ReAct agent is compiled once when this factory is called.  The dynamic
    ``sql_results`` are injected per-invocation as a ``SystemMessage`` so the
    agent always has the data in context without recompiling the graph.
    """
    agent = create_react_agent(llm, plot_tools)

    def plot_node(state: AgentState) -> dict:
        """Invoke the plot agent and surface the Plotly figure in state."""
        sql_results = state.get("sql_results", "") or "No data available."
        system_prompt = (
            PLOT_AGENT_SYSTEM_PROMPT.strip() + f"\n\nData to visualise (JSON):\n{sql_results}"
        )
        user_input = get_last_human_message(state)

        messages, final_ai = invoke_react_agent(agent, system_prompt, user_input)

        # Extract Plotly JSON from the create_plotly_chart ToolMessage.
        chart_json = ""
        for m in messages:
            if isinstance(m, ToolMessage) and m.name == "create_plotly_chart":
                try:
                    parsed = json.loads(m.content)
                    if isinstance(parsed, dict) and ("data" in parsed or "layout" in parsed):
                        chart_json = m.content
                except (json.JSONDecodeError, TypeError):
                    pass

        return {
            "messages": [AIMessage(content=final_ai.content, name="plot_agent")],
            "chart": chart_json,
        }

    return plot_node
