"""SQL agent: validates and executes SQL queries against the water network database."""

import json

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from sqlalchemy import inspect

from backend.agents.state import AgentState, get_last_human_message, invoke_react_agent
from backend.db.connection import engine
from backend.sql.executor import run_sql
from backend.sql.validator import validate_sql

SQL_AGENT_SYSTEM_PROMPT = """You are a SQL analyst for a water network asset management system.

{semantic_context}

The semantic context above contains the glossary, metrics, joins, and similar example
queries most relevant to the current question — use them as your primary reference.

Follow this process:
1. Write a SELECT query guided by the glossary (term→table/column mapping),
   metrics (aggregation logic), joins (how tables relate), and examples (similar patterns).
2. If you need to confirm exact column names or discover tables not in the glossary,
   call get_db_schema.
3. Call execute_sql to run your query.
4. Report the row count and include the full JSON result verbatim.

Rules:
- Only write SELECT statements.
- Use the glossary synonyms to map business terms to the correct tables and columns.
- Use the joins section when the query spans multiple tables.
- Stop as soon as you have results.

Analytical output conventions — always follow these regardless of the question phrasing:
- TRENDS / TIME SERIES: always return year, the primary metric, change (current minus
  previous), and pct_change (percentage change). Use a CTE with a self-join on year-1.
- RANKINGS / TOP-N / WORST-N: always return the grouping column, the metric value, and
  apply LIMIT. For "worst" order DESC; for "best" order ASC on the relevant metric.
- RATES / NORMALISED COMPARISONS: "burst rate" ALWAYS means bursts per 1000 km.
  Never use bursts per km or raw counts when the question mentions rate or frequency.
  The denominator MUST always be the full static pipe length for the relevant group —
  never the length of only the pipes that appear in the result rows.
  Choose the correct pattern based on what you are grouping by:

  (a) OVERALL RATE or RATE BY TIME (year, month): drive FROM bursts, group by the
      time column, and use a scalar subquery for the denominator so it is always
      the full network length regardless of which pipes burst:
        SELECT strftime('%Y', b.start_date) AS year,
               COUNT(b.work_order) AS burst_count,
               ROUND(COUNT(b.work_order) * 1000000.0 /
                 (SELECT SUM(length_m) FROM pipes), 2) AS burst_rate_per_1000km
        FROM bursts b GROUP BY year ORDER BY year

  (b) RATE BY PIPE ATTRIBUTE (material, diameter, cohort): use a CTE to compute
      each group's static pipe length FIRST, then join to burst counts. Never use
      SUM(p.length_m) inside a query that is also grouped by a burst column — it
      only sums the lengths of pipes that burst, not all pipes in that group:
        WITH grp_length AS (
          SELECT material, SUM(length_m) AS total_length FROM pipes GROUP BY material
        )
        SELECT p.material, COUNT(b.work_order) AS burst_count,
               ROUND(COUNT(b.work_order) * 1000000.0 / gl.total_length, 2) AS burst_rate_per_1000km
        FROM pipes p LEFT JOIN bursts b ON b.pipe_id = p.pipe_id
        JOIN grp_length gl ON p.material = gl.material
        GROUP BY p.material ORDER BY burst_rate_per_1000km DESC

  CRITICAL: never filter a burst rate query with WHERE on burst columns (e.g. WHERE year)
  — this turns the LEFT JOIN into an INNER JOIN and shrinks the denominator to only
  pipes that burst in that period, inflating the rate enormously. Instead put the
  year/date filter inside COUNT(CASE WHEN strftime('%Y', b.start_date) = '...'
  THEN b.work_order END) so the denominator always covers the full network.
- DISTRIBUTIONS: when asked how something is spread or distributed, return every distinct
  category with its count and its percentage share of the total.
- COMPARISONS: always include both values being compared in the result set, not just the
  difference or ratio."""


@tool
def get_db_schema() -> str:
    """Return the database schema (table names and columns) for the water network database."""
    inspector = inspect(engine)
    parts = []
    for table in inspector.get_table_names():
        cols = inspector.get_columns(table)
        col_defs = ", ".join(f"{c['name']} ({c['type']})" for c in cols)
        parts.append(f"{table}: {col_defs}")
    return "\n".join(parts)


@tool
def execute_sql(query: str) -> str:
    """Validate and execute a SQL SELECT query; return all results as a JSON string.

    Args:
        query: A valid SQLite SELECT statement.

    Returns:
        JSON array of row objects, e.g. ``[{"col": val}, ...]``.
    """
    # Take only the first statement in case the LLM emits multiple separated by semicolons.
    first_statement = query.split(";")[0].strip()
    validate_sql(first_statement)
    df = run_sql(first_statement)
    return df.to_json(orient="records")


sql_tools = [get_db_schema, execute_sql]


def make_sql_node(llm):
    """Build the sql_agent graph node using the supplied LLM.

    The ReAct agent is compiled once when this factory is called.  The dynamic
    ``semantic_context`` is injected per-invocation as a ``SystemMessage``
    prepended to the messages list, avoiding a recompile on every request.
    """
    agent = create_react_agent(llm, sql_tools)

    def sql_node(state: AgentState) -> dict:
        """Invoke the SQL agent and surface results in state."""
        semantic_context = state.get("semantic_context", "")
        system_prompt = SQL_AGENT_SYSTEM_PROMPT.format(semantic_context=semantic_context)
        user_input = get_last_human_message(state)

        messages, final_ai = invoke_react_agent(agent, system_prompt, user_input)

        # Extract JSON from the execute_sql ToolMessage.
        sql_results = ""
        for m in messages:
            if isinstance(m, ToolMessage) and m.name == "execute_sql":
                try:
                    json.loads(m.content)
                    sql_results = m.content
                except (json.JSONDecodeError, TypeError):
                    pass

        return {
            "messages": [AIMessage(content=final_ai.content, name="sql_agent")],
            "sql_results": sql_results,
        }

    return sql_node
