"""SQLAlchemy engine for the SQLite water-network database."""

from sqlalchemy import create_engine

from backend.core.config import DB_PATH

engine = create_engine(f"sqlite:///{DB_PATH}")
