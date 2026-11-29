"""SQLite telemetry persistence layer for edge vision inspection results."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from app.config import settings

CREATE_FRAME_TELEMETRY_SQL = """
CREATE TABLE IF NOT EXISTS frame_telemetry (
    frame_id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL,
    image_path TEXT NOT NULL,
    line_speed_mpm REAL NOT NULL,
    roller_temp_c REAL NOT NULL,
    defect_count INTEGER NOT NULL,
    total_defect_area_px REAL NOT NULL,
    max_defect_length_px REAL NOT NULL,
    detected_types TEXT NOT NULL,
    severity_flag TEXT NOT NULL,
    inference_latency_ms REAL NOT NULL
);
"""

INSERT_FRAME_TELEMETRY_SQL = """
INSERT INTO frame_telemetry (
    frame_id,
    batch_id,
    image_path,
    line_speed_mpm,
    roller_temp_c,
    defect_count,
    total_defect_area_px,
    max_defect_length_px,
    detected_types,
    severity_flag,
    inference_latency_ms
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
"""


def _resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve database path, creating parent directories if missing."""
    target = Path(db_path) if db_path is not None else Path(settings.DB_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


@contextmanager
def _get_connection(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with Row factory and guaranteed cleanup."""
    resolved_path = _resolve_db_path(db_path)
    conn = sqlite3.connect(str(resolved_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> None:
    """Initialize SQLite database and ensure frame_telemetry table exists."""
    with _get_connection(db_path) as conn:
        conn.execute(CREATE_FRAME_TELEMETRY_SQL)


def clear_and_insert_frames(
    records: list[dict[str, Any]],
    db_path: str | Path | None = None,
) -> None:
    """Replace existing frame telemetry rows with a fresh batch run."""
    with _get_connection(db_path) as conn:
        conn.execute(CREATE_FRAME_TELEMETRY_SQL)
        conn.execute("DELETE FROM frame_telemetry;")

        rows = []
        for record in records:
            raw_types = record.get("detected_types", record.get("defect_types_detected", []))
            detected_types_json = (
                raw_types if isinstance(raw_types, str) else json.dumps(list(raw_types))
            )
            rows.append(
                (
                    str(record["frame_id"]),
                    str(record["batch_id"]).strip().upper(),
                    str(record["image_path"]),
                    float(record["line_speed_mpm"]),
                    float(record["roller_temp_c"]),
                    int(record["defect_count"]),
                    float(record["total_defect_area_px"]),
                    float(record["max_defect_length_px"]),
                    detected_types_json,
                    str(record["severity_flag"]),
                    float(record["inference_latency_ms"]),
                )
            )

        conn.executemany(INSERT_FRAME_TELEMETRY_SQL, rows)


def get_batch_frames(
    batch_id: str,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Fetch all frame telemetry records for a given batch_id (case-insensitive)."""
    normalized_id = batch_id.strip().upper()
    with _get_connection(db_path) as conn:
        conn.execute(CREATE_FRAME_TELEMETRY_SQL)
        cursor = conn.execute(
            """
            SELECT
                frame_id,
                batch_id,
                image_path,
                line_speed_mpm,
                roller_temp_c,
                defect_count,
                total_defect_area_px,
                max_defect_length_px,
                detected_types,
                severity_flag,
                inference_latency_ms
            FROM frame_telemetry
            WHERE UPPER(batch_id) = ?
            ORDER BY frame_id ASC;
            """,
            (normalized_id,),
        )
        results: list[dict[str, Any]] = []
        for row in cursor.fetchall():
            item = dict(row)
            item["detected_types"] = json.loads(item["detected_types"])
            results.append(item)
        return results


def get_all_batch_ids(db_path: str | Path | None = None) -> list[str]:
    """Return sorted distinct batch IDs stored in frame_telemetry."""
    with _get_connection(db_path) as conn:
        conn.execute(CREATE_FRAME_TELEMETRY_SQL)
        cursor = conn.execute(
            "SELECT DISTINCT batch_id FROM frame_telemetry ORDER BY batch_id ASC;"
        )
        return [str(row["batch_id"]) for row in cursor.fetchall()]
