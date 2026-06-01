"""Application configuration; loads environment variables and exposes shared settings."""

import os
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(_PROJECT_ROOT / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError(
        "OPENAI_API_KEY is not set. Add it to your .env file or environment before starting."
    )

DB_PATH = _PROJECT_ROOT / "datasets" / "water_network.db"
SESSIONS_DB_PATH = _PROJECT_ROOT / "datasets" / "sessions.db"

MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4.1-mini")
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "5"))
RECURSION_LIMIT = int(os.getenv("RECURSION_LIMIT", "12"))
CORS_ORIGINS = [
    o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:8501").split(",")
]

# LangSmith tracing — enabled when LANGCHAIN_TRACING_V2=true and LANGCHAIN_API_KEY are set.
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "false")
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY")
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "analytics-copilot")
