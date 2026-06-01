"""Data route: serves row-level table previews from the water-network database."""

from functools import lru_cache

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import inspect, text

from backend.db.connection import engine

router = APIRouter()


@lru_cache(maxsize=1)
def _table_names() -> frozenset[str]:
    """Return the set of table names in the water-network database (cached)."""
    return frozenset(inspect(engine).get_table_names())


@router.get("/tables")
def list_tables() -> list[str]:
    """Return the names of all tables available for preview, sorted alphabetically."""
    return sorted(_table_names())


@router.get("/{table_name}")
def get_table_data(
    table_name: str,
    limit: int = Query(default=500, ge=1, le=2000),
) -> list[dict]:
    """Return up to *limit* rows from *table_name* as a list of row objects.

    Only tables that exist in the water-network database are accessible;
    anything else returns 404 to avoid exposing unrelated databases.
    """
    if table_name not in _table_names():
        raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found.")

    # table_name is validated against the database's own table list before use.
    query = text(f"SELECT * FROM {table_name} LIMIT :limit")  # noqa: S608
    with engine.connect() as conn:
        result = conn.execute(query, {"limit": limit})
        cols = list(result.keys())
        return [dict(zip(cols, row)) for row in result]
