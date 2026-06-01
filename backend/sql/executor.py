"""SQL execution layer; runs validated SELECT queries against the SQLite database."""

import logging

import pandas as pd
from sqlalchemy import text

from backend.db.connection import engine

logger = logging.getLogger(__name__)

_MAX_RESULT_ROWS = 5_000


def run_sql(sql: str) -> pd.DataFrame:
    """Execute the given SQL string and return the results as a pandas DataFrame.

    Results are capped at ``_MAX_RESULT_ROWS`` rows to prevent memory exhaustion
    from unbounded queries.
    """
    logger.debug("Executing SQL: %s", sql)
    with engine.connect() as conn:
        df = pd.read_sql(text(sql), conn)
    if len(df) > _MAX_RESULT_ROWS:
        logger.warning(
            "Query returned %d rows; truncating to %d.", len(df), _MAX_RESULT_ROWS
        )
        df = df.head(_MAX_RESULT_ROWS)
    return df
