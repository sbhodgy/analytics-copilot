# Backend — Analytics Copilot

A FastAPI service that answers natural-language questions about a water network asset management database. Questions are handled by a **LangGraph multi-agent system** that orchestrates semantic retrieval, SQL querying, Plotly visualisation, and natural-language summarisation under a routing supervisor.

---

## Table of Contents

1. [Architecture](#architecture)
2. [Agent Architecture](#agent-architecture)
3. [Project Structure](#project-structure)
4. [Installation](#installation)
5. [Configuration](#configuration)
6. [Database Initialisation](#database-initialisation)
7. [Running the Server](#running-the-server)
8. [API Endpoints](#api-endpoints)
9. [Semantic Layer](#semantic-layer)
10. [Session Persistence](#session-persistence)

---

## Architecture

```
User question
      │
      ▼
┌──────────────┐
│   FastAPI    │  POST /chat/
│  chat route  │
└──────┬───────┘
       │  { question, session_id }
       ▼
┌──────────────────┐
│   Orchestrator   │  Loads prior turns from SQLite → builds message list
└──────┬───────────┘
       │
       ▼
┌─────────────────────────────────────────────────────────────────┐
│                       LangGraph Graph                           │
│                                                                 │
│  START → supervisor ──┬──→ retriever_agent → sql_agent ──┐     │
│                       ├──→ plot_agent ────────────────────┤     │
│                       └──→ summariser ──────────────────→ END   │
│                              ▲                            │     │
│                              └────────────────────────────┘     │
└─────────────────────────────────────────────────────────────────┘
       │
       ▼
┌──────────────────┐
│   Orchestrator   │  Stores turn in SQLite → returns response
└──────┬───────────┘
       │
       ▼
 { question, rows, chart, summary, response_type }
```

### Key design decisions

- **Stateless graph, stateful store** — the LangGraph graph itself carries no session state. Conversation history is loaded from SQLite before each invocation and injected as `HumanMessage`/`AIMessage` pairs, so the graph stays reusable and testable.
- **Intent classification first** — the supervisor classifies `response_type` (`text` / `scalar` / `table` / `chart`) on its first routing decision. All subsequent nodes and the summariser adapt their behaviour to that classification without re-asking the LLM.
- **ChromaDB for semantic retrieval** — domain knowledge is rebuilt into a vector store on every server restart. The retriever agent pulls only the most relevant glossary terms, metrics, and examples per question rather than injecting the entire semantic layer into every prompt.
- **Pre-compiled ReAct agents** — `make_sql_node` and `make_plot_node` compile their internal LangGraph once at startup. Dynamic context (semantic results, SQL data) is injected via `SystemMessage` at invocation time.

---

## Agent Architecture

### Graph topology

```
START
  │
  ▼
supervisor ──── response_type = "text" ────────────────────→ summariser → END
  │
  ├─ response_type = "scalar" / "table" ──→ retriever_agent → sql_agent ─┐
  │                                                                        │
  └─ response_type = "chart" ────────────→ retriever_agent → sql_agent ──┘
                                                                        │
                                                               supervisor
                                                                   │
                                            ┌──────────────────────┤
                                            │                       │
                                       plot_agent           summariser → END
                                            │
                                         supervisor
                                            │
                                       summariser → END
```

### Nodes

#### Supervisor (`agents/supervisor.py`)
An LLM chain with structured output (`Route` Pydantic model) that makes two decisions on each call:

| Field | Values | Meaning |
|---|---|---|
| `next` | `"sql_agent"`, `"plot_agent"`, `"FINISH"` | Which node to invoke next |
| `response_type` | `"text"`, `"scalar"`, `"table"`, `"chart"` | Intent classification (set once, on first call only) |

**Routing rules:**
- `text` → FINISH immediately (no SQL needed — conceptual or definitional question)
- `scalar` → sql_agent → FINISH (single numeric result, no chart)
- `table` → sql_agent → FINISH (multi-record list, no chart)
- `chart` → sql_agent → plot_agent → FINISH (aggregation or comparison, chart is the primary output)

#### Retriever Agent (`agents/retriever_agent.py`)
Two-pass semantic retrieval that runs before the SQL agent on every data question.

**Pass 1 — concurrent similarity search** (three ChromaDB queries run in parallel via `ThreadPoolExecutor`):
- Glossary (k=5) — maps business terms and synonyms to tables and columns
- Metrics (k=3) — surfaces relevant KPI definitions and aggregation expressions
- Examples (k=3) — finds the most similar prior question/SQL pairs for few-shot guidance

**Pass 2 — structural join resolution**:
- Table names are extracted from glossary hit metadata
- Join definitions connecting those specific tables are returned via a metadata filter (not similarity search), avoiding semantic mismatch

The assembled context is written to `state["semantic_context"]` under four labelled sections (`== GLOSSARY ==`, `== METRICS ==`, `== JOINS ==`, `== EXAMPLES ==`).

#### SQL Agent (`agents/sql_agent.py`)
A pre-compiled ReAct agent (compiled once at startup) with two tools:

| Tool | Description |
|---|---|
| `get_db_schema` | Introspects the live SQLite schema (table names and column types) |
| `execute_sql` | Validates (SELECT-only, no semicolons, no destructive keywords) and runs the query; returns a JSON array |

The `semantic_context` from the retriever is injected as a `SystemMessage` at invocation time. The agent writes its SQL result JSON to `state["sql_results"]`.

#### Plot Agent (`agents/plot_agent.py`)
A pre-compiled ReAct agent with one tool:

| Tool | Description |
|---|---|
| `create_plotly_chart` | Converts the SQL JSON result into a Plotly figure (bar, line, scatter, or pie). All chart types annotate data points with exact values. |

The SQL results are injected as a `SystemMessage`. The Plotly figure JSON is written to `state["chart"]`.

#### Summariser (`agents/graph.py`)
A focused LLM call (no tools, no ReAct loop) that produces a plain-English summary tailored to the `response_type`:

| response_type | Summariser behaviour |
|---|---|
| `text` | Answers the conceptual question directly in 2–4 sentences |
| `scalar` | States the single answer in one sentence with the exact number |
| `table` | Writes 1–2 sentences describing what the records show |
| `chart` | One sentence on the single most important insight; the chart speaks for itself |

### State (`agents/state.py`)

`AgentState` is a `TypedDict` threaded through every node:

| Field | Type | Description |
|---|---|---|
| `messages` | `list[BaseMessage]` | Full conversation history (append-only via `add_messages` reducer) |
| `next` | `str` | Next node to route to |
| `semantic_context` | `str` | Assembled retrieval context from the retriever agent |
| `sql_results` | `str` | Raw JSON string from `execute_sql` |
| `chart` | `str` | Plotly figure JSON string |
| `summary` | `str` | Final natural-language summary |
| `response_type` | `str` | Intent: `text`, `scalar`, `table`, or `chart` |

### Adding a new agent

1. Create `backend/agents/your_agent.py` with a `make_your_node(llm)` factory. Compile the ReAct agent once inside the factory, return a closure that calls it with a `SystemMessage` + `HumanMessage`.
2. Add the agent name to `MEMBERS` in `supervisor.py`, update `Route.next` literal type, and extend the routing rules in the supervisor prompt.
3. Register the node and edges in `graph.py`.

---

## Project Structure

```
backend/
├── agents/                  # LangGraph multi-agent system
│   ├── graph.py             # Graph construction and compiled singleton
│   ├── supervisor.py        # Routing + intent classification (response_type)
│   ├── retriever_agent.py   # Two-pass ChromaDB semantic retrieval
│   ├── sql_agent.py         # SQL ReAct agent (get_db_schema, execute_sql)
│   ├── plot_agent.py        # Plotly ReAct agent (create_plotly_chart)
│   └── state.py             # AgentState TypedDict + get_last_human_message()
│
├── api/                     # FastAPI layer
│   ├── app.py               # App factory, CORS middleware, router registration
│   └── routes/
│       ├── chat.py          # POST /chat/               — main question endpoint
│       ├── data.py          # GET  /data/               — table preview
│       ├── health.py        # GET  /health/             — liveness probe
│       ├── schema.py        # GET  /schema/             — semantic layer inspection
│       └── sessions.py      # GET|DELETE /sessions/...  — session management
│
├── core/                    # Cross-cutting concerns
│   ├── config.py            # Environment variable loading and validation
│   ├── llm.py               # Cached ChatOpenAI factory (get_llm, lru_cache)
│   └── orchestrator.py      # Pipeline entry point: history injection + graph invoke
│
├── db/                      # Water-network database
│   ├── connection.py        # SQLAlchemy engine (imports DB_PATH from config)
│   └── init_db.py           # Synthetic data generation and seeding
│
├── memory/
│   └── query_history.py     # SQLite session store (datasets/sessions.db)
│                            #   store_turn / get_session_history /
│                            #   get_all_sessions / get_full_session / delete_session
│
├── semantic/
│   ├── loader.py            # YAML loader for semantic_layer/ (cached)
│   └── vectorstore.py       # ChromaDB ingestion + per-type retrieval
│                            #   get_type_retriever(source, k) / get_joins_for_tables()
│
├── sql/
│   ├── executor.py          # run_sql() — executes SQL, returns DataFrame (capped at 5000 rows)
│   └── validator.py         # validate_sql() — SELECT-only, comment-stripped, no DDL
│
└── utils/
    └── generate.py          # Synthetic pipe and burst data generation
```

---

## Installation

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
# From the project root — installs all workspace member dependencies into a managed .venv
uv sync --all-packages
```

---

## Configuration

Create a `.env` file in the **project root** (see `.env.example` for a full reference):

```env
# Required
OPENAI_API_KEY=sk-...

# Optional — LLM model selection
MODEL_NAME=gpt-4.1-mini

# Optional — agent behaviour
MAX_HISTORY_TURNS=5      # Prior conversation turns injected per invocation
RECURSION_LIMIT=12       # LangGraph step cap to prevent runaway loops

# Optional — API server
CORS_ORIGINS=http://localhost:8501   # Comma-separated allowed origins

# Optional — LangSmith tracing
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=ls-...
LANGCHAIN_PROJECT=analytics-copilot
```

The server will **refuse to start** if `OPENAI_API_KEY` is missing.

---

## Database Initialisation

Run once from the project root to generate `datasets/water_network.db`:

```bash
uv run python -m backend.db.init_db
```

| Table | Rows (approx.) | Description |
|---|---|---|
| `pipes` | 200,000 | Pipe segments — material, length, diameter, install year |
| `bursts` | 80,000–95,000 | Burst events linked to pipes, with material/age-based failure rates |

The ChromaDB vector store (`.chroma/`) is rebuilt automatically on every server restart, so changes to the YAML files in `semantic_layer/` take effect after a server restart with no manual steps required.

---

## Running the Server

```bash
# Development (hot-reload)
uv run uvicorn backend.api.app:app --host 0.0.0.0 --port 8000 --reload

# Production
uv run uvicorn backend.api.app:app --host 0.0.0.0 --port 8000 --workers 4
```

Interactive API docs: `http://localhost:8000/docs`

---

## API Endpoints

### `POST /chat/`

Runs the full agent pipeline for a natural-language question.

**Request**

```json
{
  "question": "Which pipe material has the highest burst rate per km?",
  "session_id": "3f2a1b..."
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `question` | string | ✓ | Natural-language analytics question (1–2000 characters) |
| `session_id` | string | ✓ | UUID identifying the chat session (generated by the frontend) |

**Response**

```json
{
  "question": "Which pipe material has the highest burst rate per km?",
  "rows": [
    { "material": "Cast Iron", "burst_rate_per_km": 4.21 },
    { "material": "Ductile Iron", "burst_rate_per_km": 1.58 }
  ],
  "chart": { "data": [...], "layout": {...} },
  "summary": "Cast Iron has the highest burst rate at 4.21 per km...",
  "response_type": "chart"
}
```

| Field | Type | Description |
|---|---|---|
| `question` | string | Echo of the input question |
| `rows` | array | Query result rows as objects (empty for `text` responses) |
| `chart` | object \| null | Plotly figure JSON — pass directly to `plotly.io.from_json` |
| `summary` | string | Plain-English summary framed to the response type |
| `response_type` | string | `"text"`, `"scalar"`, `"table"`, or `"chart"` |

---

### `GET /sessions/`

Returns metadata for all stored sessions, newest first.

**Response**

```json
[
  {
    "session_id": "3f2a1b...",
    "title": "Which pipe material has the highest burst rate?",
    "last_active": "2026-05-25 14:03:22",
    "turn_count": 4
  }
]
```

---

### `GET /sessions/{session_id}`

Returns the full turn history for a session in chronological order. Returns `404` if the session does not exist.

**Response**

```json
{
  "session_id": "3f2a1b...",
  "turns": [
    {
      "question": "Which pipe material has the highest burst rate?",
      "summary": "Cast Iron has the highest burst rate...",
      "sql_results": "[{...}]",
      "response_type": "chart",
      "chart": "{...}"
    }
  ]
}
```

---

### `DELETE /sessions/{session_id}`

Permanently deletes all turns for a session. Returns `204 No Content`.

---

### `GET /health/`

Liveness probe.

```json
{ "status": "ok" }
```

---

### `GET /schema/`

Returns all semantic layer definitions. Useful for inspecting available domain knowledge.

```json
{
  "metrics": [...],
  "glossary": {...},
  "joins": [...],
  "examples": [...]
}
```

---

## Semantic Layer

Domain knowledge lives in `semantic_layer/` YAML files at the project root and is loaded by `backend/semantic/`.

| File | Purpose |
|---|---|
| `glossary.yaml` | Maps business terms (e.g. *burst*, *material*, *pipe age*) to tables and columns; includes synonyms |
| `metrics.yaml` | KPI definitions with aggregation expressions (e.g. `burst_rate_per_km = COUNT(*) / SUM(length_m) * 1000`) |
| `joins.yaml` | Canonical join paths between tables (e.g. `bursts INNER JOIN pipes ON pipe_id`) |
| `examples.yaml` | Example question → SQL pairs used for few-shot retrieval |

### Vector store (`semantic/vectorstore.py`)

All YAML entries are embedded into a **ChromaDB** collection (`.chroma/` at the project root) using `OpenAIEmbeddings`. The collection is wiped and rebuilt on every server restart, so changes to the YAML files take effect automatically after a restart with no manual steps required.

Retrieval is **per-type** using ChromaDB metadata filtering — each source type (`glossary`, `metrics`, `examples`, `joins`) has an independently tuned `k` and is never crowded out by other types. Joins are resolved **structurally** (by table-name metadata match) rather than by semantic similarity, which avoids false positives when join descriptions don't resemble the user's question.

**To refresh the vector store** after editing YAML files: simply restart the backend server.

---

## Session Persistence

Conversation turns are stored in `datasets/sessions.db` (SQLite, separate from the water-network database) by `memory/query_history.py`. The table is created automatically on first import.

```
conversation_turns(id, session_id, turn_order, question, summary,
                   sql_results, response_type, chart, created_at)
```

The orchestrator (`core/orchestrator.py`) loads the last 5 turns from this table before each graph invocation and injects them as alternating `HumanMessage`/`AIMessage` pairs, enabling follow-up questions that reference previous results (e.g. "which of those has the oldest pipes?"). The completed turn is written back after the graph exits.

Sessions are managed via the `/sessions/` API endpoints — list all sessions, retrieve a full turn history, or delete a session.

