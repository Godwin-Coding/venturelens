"""SQLite audit records for explicitly saved VentureLens cases."""
from __future__ import annotations

from datetime import datetime, timezone
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import uuid


def initialise(path: str | Path) -> None:
    with closing(sqlite3.connect(path)) as connection:
        with connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY,
                    saved_at_utc TEXT NOT NULL,
                    company_name TEXT,
                    model_version TEXT,
                    data_version TEXT,
                    record_json TEXT NOT NULL
                )
            """)


def save_case(
    path: str | Path, record: dict, model_version: str = "unknown",
    data_version: str = "unknown",
) -> str:
    """Persist a structured audit record. Raw deck bytes/text are intentionally excluded."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    initialise(path)
    case_id = str(uuid.uuid4())
    saved_at = datetime.now(timezone.utc).isoformat()
    payload = json.dumps(record, default=str, sort_keys=True)
    with closing(sqlite3.connect(path)) as connection:
        with connection:
            connection.execute(
                "INSERT INTO cases VALUES (?, ?, ?, ?, ?, ?)",
                (
                    case_id, saved_at, record.get("company_name", ""), model_version,
                    data_version, payload,
                ),
            )
    return case_id


def load_case(path: str | Path, case_id: str) -> dict:
    with closing(sqlite3.connect(path)) as connection:
        row = connection.execute(
            "SELECT record_json FROM cases WHERE case_id = ?", (case_id,),
        ).fetchone()
    if row is None:
        raise KeyError(case_id)
    return json.loads(row[0])
