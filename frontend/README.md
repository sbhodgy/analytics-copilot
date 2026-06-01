# Frontend — Analytics Copilot

A Streamlit chat interface for the Analytics Copilot backend.  Conversations stream in real time via Server-Sent Events, session history is persisted in the backend, and responses are rendered as text, scalar values, data tables, or interactive Plotly charts depending on the question type.

---

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (installed at the project root)
- The backend API running on `http://localhost:8000` (or the URL set by `BACKEND_URL`)

---

## Running

From the **project root**:

```bash
uv run streamlit run frontend/app/main.py
```

Open **http://localhost:8501** in your browser.

---

## Configuration

The frontend reads one environment variable from the project-root `.env` file:

| Variable | Default | Description |
|---|---|---|
| `BACKEND_URL` | `http://localhost:8000` | Base URL of the FastAPI backend |

Example `.env` entry:

```env
BACKEND_URL=http://localhost:8000
```

---

## UI Walkthrough

### Chat area

Type a question in the input bar at the bottom of the page.  Responses stream in real time — a status spinner shows which agent node is currently running (e.g. *Searching knowledge base…*, *Querying database…*).

Responses are rendered according to the `response_type` returned by the backend:

| response_type | What is shown |
|---|---|
| `text` | Plain-text summary only |
| `scalar` | Summary containing the single result value |
| `table` | Summary + sortable DataFrame |
| `chart` | Summary + interactive Plotly figure |

### Sidebar — session history

Past conversations are listed under date headings (**Today**, **Yesterday**, **Previous 7 days**, **Older**), matching the ChatGPT sidebar layout.

- Click a session title to reload that conversation.
- Click 🗑 next to a session to delete it.
- Click 🗑 in the **Chat history** header to delete all sessions.
- Click **＋ New chat** to start a fresh session with a new UUID.

Session history is stored in the backend (`datasets/sessions.db`) and survives page refreshes and browser restarts.

### Data preview

On the welcome screen (empty conversation), click **🔍 View Data** to open a modal showing a 20-row sample of every database table, one tab per table.

---

## Backend dependency

The frontend communicates exclusively via the backend REST API:

| Endpoint | Used for |
|---|---|
| `POST /chat/stream` | Streaming question/answer pipeline |
| `GET /sessions/` | Listing all sessions in the sidebar |
| `GET /sessions/{id}` | Loading a past session |
| `DELETE /sessions/{id}` | Deleting a single session |
| `DELETE /sessions/` | Deleting all sessions |
| `GET /data/tables` | Listing tables for the data preview dialog |
| `GET /data/{table}` | Fetching sample rows for the data preview dialog |

See [backend/README.md](../backend/README.md) for the full API reference.
