"""Read-Only SQL Safety Guardrail & Execution Tool for Agentic Workflows."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd

_FORBIDDEN_KEYWORDS: tuple[str, ...] = (
    "DROP",
    "DELETE",
    "INSERT",
    "UPDATE",
    "ALTER",
    "CREATE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "REPLACE",
    "TRUNCATE",
    "VACUUM",
    "REINDEX",
)


def validate_readonly_sql(sql: str, max_rows: int = 100) -> str:
    """Validate that an agent-generated SQL query is a single read-only SELECT/CTE statement."""
    if not sql or not sql.strip():
        raise ValueError("SQL query cannot be empty.")

    # Reject inline/block SQL comments that could hide unsafe payloads
    if "--" in sql or "/*" in sql or "*/" in sql:
        raise ValueError("SQL comments (-- or /* */) are blocked by the read-only guardrail.")

    cleaned = sql.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    # Prevent stacked multi-statement injection after trimming optional trailing semicolon
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are blocked by the read-only guardrail.")

    upper = cleaned.upper()
    if not re.match(r"^(SELECT|WITH)\b", upper):
        raise ValueError("Only read-only SELECT or WITH (CTE) queries are permitted.")

    for kw in _FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{kw}\b", upper):
            raise ValueError(f"Unsafe SQL keyword '{kw}' blocked by read-only guardrail.")

    if not re.search(r"\bLIMIT\s+\d+\b", upper):
        cleaned = f"{cleaned}\nLIMIT {max_rows}"

    return cleaned


def execute_guarded_sql(db_path: str | Path, sql: str, max_rows: int = 100) -> pd.DataFrame:
    """Execute a validated read-only SQL query against SQLite using a read-only URI connection."""
    safe_sql = validate_readonly_sql(sql, max_rows=max_rows)
    resolved = Path(db_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Database file not found: {resolved}")

    uri = f"file:{resolved.as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        return pd.read_sql_query(safe_sql, conn)
