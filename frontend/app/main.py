"""Streamlit frontend for the Analytics Copilot — ChatGPT-style interface."""

import json
import os
import uuid
from datetime import date, timedelta

import pandas as pd
import plotly.io as pio
import requests
import streamlit as st

_BACKEND = os.getenv("BACKEND_URL", "http://localhost:8000")
BACKEND_URL = f"{_BACKEND}/chat/"
SESSIONS_URL = f"{_BACKEND}/sessions/"
DATA_URL = f"{_BACKEND}/data/"

st.set_page_config(
    page_title="Analytics Copilot",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar button styling — flat text links like ChatGPT ─────────────────────
st.markdown(
    """
    <style>
    section[data-testid="stSidebar"] [data-testid^="stBaseButton-secondary"] {
        border: none;
        background: transparent;
        text-align: left;
        justify-content: flex-start;
        padding: 4px 8px;
        font-size: 0.875rem;
        color: inherit;
    }
    section[data-testid="stSidebar"] [data-testid^="stBaseButton-secondary"]:hover {
        background: rgba(255,255,255,0.07) !important;
        border-radius: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state ─────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
# Incremented whenever the sessions list in the DB changes so the cached
# sidebar list is re-fetched exactly when needed, not on every rerender.
if "sessions_refresh" not in st.session_state:
    st.session_state.sessions_refresh = 0


# ── Session helpers ───────────────────────────────────────────────────────────
def _new_session() -> None:
    """Start a fresh conversation with a new UUID session ID."""
    st.session_state.history = []
    st.session_state.session_id = str(uuid.uuid4())


@st.cache_data(show_spinner=False)
def _fetch_all_sessions(refresh: int) -> list[dict]:  # noqa: ARG001  # pylint: disable=unused-argument
    """Fetch session metadata from the backend (newest first).

    ``refresh`` is a cache-bust counter stored in session_state; incrementing
    it forces a re-fetch without hitting the backend on every Streamlit rerun.
    """
    try:
        r = requests.get(SESSIONS_URL, timeout=5)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.RequestException:
        return []


def _load_session(session_id: str) -> None:
    """Load a past session's turns into session_state from the backend."""
    try:
        r = requests.get(f"{SESSIONS_URL}{session_id}", timeout=10)
        r.raise_for_status()
        session_data = r.json()
        turns = []
        for t in session_data.get("turns", []):
            rows = []
            if t.get("sql_results"):
                try:
                    rows = json.loads(t["sql_results"])
                except json.JSONDecodeError:
                    rows = []
            chart = None
            if t.get("chart"):
                try:
                    chart = json.loads(t["chart"])
                except json.JSONDecodeError:
                    chart = None
            turns.append(
                {
                    "question": t["question"],
                    "summary": t.get("summary", ""),
                    "rows": rows,
                    "chart": chart,
                    "response_type": t.get("response_type", "table"),
                }
            )
        st.session_state.history = turns
        st.session_state.session_id = session_id
    except requests.exceptions.HTTPError as exc:
        st.error(f"Could not load session: {exc}")


def _delete_session_by_id(session_id: str) -> None:
    """Delete a session from the backend; reset to a new session if it was active."""
    try:
        requests.delete(f"{SESSIONS_URL}{session_id}", timeout=10)
    except requests.exceptions.RequestException:
        pass
    st.session_state.sessions_refresh += 1
    if session_id == st.session_state.session_id:
        _new_session()


def _delete_all_sessions() -> None:
    """Delete every session from the backend and reset to a fresh session."""
    try:
        requests.delete(SESSIONS_URL, timeout=10)
    except requests.exceptions.RequestException:
        pass
    _fetch_all_sessions.clear()
    _new_session()
    st.session_state.sessions_refresh += 1


# ── Data preview helpers ─────────────────────────────────────────────────────
@st.cache_data(ttl=300, show_spinner=False)
def _fetch_table_names() -> list[str]:
    """Return the list of previewable table names from the backend (cached 5 min).

    Raises ``RuntimeError`` on failure so that ``st.cache_data`` does not store
    the error result — the next call will retry the backend.
    """
    r = requests.get(f"{DATA_URL}tables", timeout=5)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_table_data(table_name: str, limit: int = 500) -> list[dict]:
    """Return up to *limit* rows for *table_name* from the backend (cached 5 min).

    Raises on failure so that ``st.cache_data`` does not store the error result.
    """
    r = requests.get(f"{DATA_URL}{table_name}", params={"limit": limit}, timeout=15)
    r.raise_for_status()
    return r.json()


@st.dialog("Data Preview", width="large")
def _show_data_dialog() -> None:
    """Modal dialog showing a tabbed sample of every database table."""
    try:
        table_names = _fetch_table_names()
    except Exception:  # pylint: disable=broad-exception-caught
        st.error(
            "Could not reach the backend. "
            "Make sure the API server is running on port 8000, then click Retry."
        )
        if st.button("Retry"):
            _fetch_table_names.clear()
            st.rerun()
        return

    tabs = st.tabs([name.replace("_", " ").title() for name in table_names])
    for tab, table_name in zip(tabs, table_names):
        with tab:
            try:
                rows = _fetch_table_data(table_name, limit=20)
            except Exception:  # pylint: disable=broad-exception-caught
                st.warning(f"Could not load data for table '{table_name}'.")
                continue
            if rows:
                df = pd.DataFrame(rows)
                st.caption(f"Showing {len(df):,} sample records")
                st.dataframe(df, use_container_width=True, hide_index=True)
            else:
                st.info(f"No data returned for table '{table_name}'.")


# ── Helper: render one assistant response ─────────────────────────────────────
def render_response(turn_data: dict) -> None:
    """Render a single assistant turn (summary, table, and/or chart) in the chat."""
    rt = turn_data.get("response_type", "table")

    if turn_data.get("summary"):
        st.markdown(turn_data["summary"])

    if rt == "table" and turn_data.get("rows"):
        df = pd.DataFrame(turn_data["rows"])
        st.dataframe(df, use_container_width=True, hide_index=True)

    if rt == "chart" and turn_data.get("chart"):
        try:
            fig = pio.from_json(json.dumps(turn_data["chart"]))
            st.plotly_chart(fig, use_container_width=True)
        except (ValueError, json.JSONDecodeError) as exc:
            st.warning(f"Could not render chart: {exc}")

    if not turn_data.get("summary") and not turn_data.get("rows") and not turn_data.get("chart"):
        st.info("No results returned.")


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💧 Water Network Bot")
    st.caption("Analytics Co-Pilot")
    st.divider()

    if st.button("＋  New chat", use_container_width=True, type="primary"):
        _new_session()
        st.rerun()

    # Pre-warm data cache on every render so the dialog opens instantly.
    try:
        for _t in _fetch_table_names():
            _fetch_table_data(_t, limit=20)
    except Exception:  # pylint: disable=broad-exception-caught
        pass

    all_sessions = _fetch_all_sessions(st.session_state.sessions_refresh)

    if all_sessions:
        st.divider()
        col_hist, col_clear = st.columns([0.84, 0.16])
        col_hist.caption("Chat history")
        if col_clear.button("🗑", key="clear_all", help="Delete all chat history"):
            _delete_all_sessions()
            st.rerun()

        # Group sessions by recency, matching ChatGPT's sidebar sections.
        today = date.today()
        yesterday = today - timedelta(days=1)
        last_7 = today - timedelta(days=7)

        groups: list[tuple[str, list[dict]]] = [
            ("Today", []),
            ("Yesterday", []),
            ("Previous 7 days", []),
            ("Older", []),
        ]
        for s in all_sessions:
            try:
                s_date = date.fromisoformat(s["last_active"][:10])
            except (ValueError, KeyError):
                s_date = date.min
            if s_date == today:
                groups[0][1].append(s)
            elif s_date == yesterday:
                groups[1][1].append(s)
            elif s_date >= last_7:
                groups[2][1].append(s)
            else:
                groups[3][1].append(s)

        for group_label, group_sessions in groups:
            if not group_sessions:
                continue
            st.caption(group_label)
            for s in group_sessions:
                is_active = s["session_id"] == st.session_state.session_id
                title = s["title"]
                if len(title) > 34:
                    title = title[:34] + "…"
                label = f"**{title}**" if is_active else title

                col_t, col_d = st.columns([0.84, 0.16])
                if col_t.button(label, key=f"load_{s['session_id']}", use_container_width=True):
                    _load_session(s["session_id"])
                    st.rerun()
                if col_d.button("🗑", key=f"del_{s['session_id']}"):
                    _delete_session_by_id(s["session_id"])
                    st.rerun()


# ── Welcome screen (shown only when history is empty) ─────────────────────────
if not st.session_state.history:
    st.markdown(
        "<div style='text-align:center;padding:5rem 0 2rem'>"
        "<h2>What would you like to know?</h2>"
        "<p style='color:grey'>Ask anything about pipe bursts, "
        "materials, or network performance.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    col_left, col_mid, col_right = st.columns([1, 1, 1])
    with col_mid:
        if st.button("🔍  View Data", use_container_width=True):
            _show_data_dialog()

# ── Render conversation history ───────────────────────────────────────────────
for history_turn in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(history_turn["question"])
    with st.chat_message("assistant"):
        render_response(history_turn)

# ── Chat input (pinned to bottom by Streamlit) ────────────────────────────────
if question := st.chat_input("Ask anything about the water network…"):
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.status("Thinking…", expanded=False) as status:
            try:
                data: dict = {}
                with requests.post(
                    f"{BACKEND_URL}stream",
                    json={"question": question, "session_id": st.session_state.session_id},
                    stream=True,
                    timeout=120,
                ) as response:
                    response.raise_for_status()
                    for raw_line in response.iter_lines():
                        if not raw_line:
                            continue
                        line = raw_line if isinstance(raw_line, str) else raw_line.decode()
                        if not line.startswith("data: "):
                            continue
                        event = json.loads(line[6:])
                        if event["type"] == "progress":
                            status.update(label=event["label"])
                        elif event["type"] == "result":
                            data = event["payload"]
                status.update(label="Done", state="complete")
            except requests.exceptions.ConnectionError:
                st.error("Could not reach the backend. Is the API server running on port 8000?")
                st.stop()
            except requests.exceptions.HTTPError as exc:
                st.error(f"Backend error {exc.response.status_code}: {exc.response.text}")
                st.stop()
            except Exception as exc:  # pylint: disable=broad-exception-caught
                st.error(f"Unexpected error: {exc}")
                st.stop()

        turn = {
            "question": data.get("question", question),
            "summary": data.get("summary", ""),
            "rows": data.get("rows", []),
            "chart": data.get("chart"),
            "response_type": data.get("response_type", "table"),
        }
        render_response(turn)

    st.session_state.history.append(turn)
    # New turn stored in DB — bust the sidebar cache so the session list updates.
    st.session_state.sessions_refresh += 1
    st.rerun()
