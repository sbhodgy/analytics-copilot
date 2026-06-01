"""SQL safety validator; ensures generated queries are read-only SELECT statements."""

import re


def validate_sql(sql: str) -> None:
    """Raise ValueError if the SQL is not a safe, read-only SELECT statement.

    Comments are stripped before analysis to prevent injection bypasses such as
    ``SELECT 1 --; DROP TABLE pipes`` or ``SELECT 1 /* DROP TABLE pipes */ FROM t``.
    """
    # Strip single-line (--) and multi-line (/* ... */) SQL comments.
    cleaned = re.sub(r"--[^\n]*", "", sql)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL)

    normalised = cleaned.strip().rstrip(";").upper()

    if not (normalised.startswith("SELECT") or normalised.startswith("WITH")):
        raise ValueError("Only SELECT statements are allowed.")

    if ";" in normalised:
        raise ValueError("Multi-statement queries are not allowed.")

    for keyword in ("DELETE", "DROP", "INSERT", "UPDATE", "ALTER"):
        if re.search(rf"\b{keyword}\b", normalised):
            raise ValueError(f"Unsafe keyword in SQL: {keyword}")
