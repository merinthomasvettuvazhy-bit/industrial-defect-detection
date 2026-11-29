"""SQLite persistence for inspection history and analytics."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspection_history (
    inspection_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    image_filename       TEXT    NOT NULL,
    stored_image_path    TEXT    NOT NULL,
    inspected_at         TEXT    NOT NULL,
    prediction_status    TEXT    NOT NULL CHECK (prediction_status IN ('DEFECTIVE','NON-DEFECTIVE','UNCERTAIN')),
    product_category     TEXT    NOT NULL,
    defect_category      TEXT    NOT NULL,
    anomaly_score        REAL    NOT NULL,
    threshold            REAL    NOT NULL,
    defect_count         INTEGER NOT NULL,
    annotated_image_path TEXT    NOT NULL,
    boxes_json           TEXT    NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_inspected_at ON inspection_history (inspected_at);
"""


class DatabaseError(RuntimeError):
    pass


@contextmanager
def connect():
    try:
        conn = sqlite3.connect(config.DATABASE_PATH, timeout=10)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error as exc:
        raise DatabaseError(f"Cannot open database: {exc}") from exc
    try:
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        conn.rollback()
        raise DatabaseError(f"Database error: {exc}") from exc
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(SCHEMA)


def _row(r: sqlite3.Row) -> dict:
    d = dict(r)
    d["boxes"] = json.loads(d.pop("boxes_json") or "[]")
    return d


def add_inspection(*, image_filename: str, stored_image_path: str, status: str, product_category: str,
                   defect_category: str, anomaly_score: float, threshold: float, defect_count: int,
                   annotated_image_path: str, boxes: list) -> int:
    with connect() as conn:
        cur = conn.execute(
            """INSERT INTO inspection_history
               (image_filename, stored_image_path, inspected_at, prediction_status, product_category,
                defect_category, anomaly_score, threshold, defect_count, annotated_image_path, boxes_json)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (image_filename, stored_image_path, datetime.now().isoformat(timespec="seconds"), status,
             product_category, defect_category, anomaly_score, threshold, defect_count,
             annotated_image_path, json.dumps(boxes)))
        return int(cur.lastrowid)


def get_inspection(inspection_id: int) -> dict | None:
    with connect() as conn:
        r = conn.execute("SELECT * FROM inspection_history WHERE inspection_id=?", (inspection_id,)).fetchone()
    return _row(r) if r else None


def list_inspections(limit: int = 50, offset: int = 0) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM inspection_history ORDER BY inspection_id DESC LIMIT ? OFFSET ?",
            (limit, offset)).fetchall()
    return [_row(r) for r in rows]


def all_inspections() -> list[dict]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM inspection_history ORDER BY inspection_id ASC").fetchall()
    return [_row(r) for r in rows]


def count_inspections() -> int:
    with connect() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM inspection_history").fetchone()[0])


def stats() -> dict:
    with connect() as conn:
        total = conn.execute("SELECT COUNT(*) FROM inspection_history").fetchone()[0]
        by_status = {r["prediction_status"]: r["n"] for r in conn.execute(
            "SELECT prediction_status, COUNT(*) AS n FROM inspection_history GROUP BY prediction_status")}
        by_product = [dict(r) for r in conn.execute(
            """SELECT product_category AS label, COUNT(*) AS total,
                      SUM(prediction_status='DEFECTIVE') AS defective
               FROM inspection_history GROUP BY product_category ORDER BY total DESC""")]
        by_defect = [dict(r) for r in conn.execute(
            """SELECT defect_category AS label, COUNT(*) AS n FROM inspection_history
               WHERE prediction_status != 'NON-DEFECTIVE' GROUP BY defect_category ORDER BY n DESC""")]
        trend = [dict(r) for r in conn.execute(
            """SELECT substr(inspected_at,1,10) AS day, COUNT(*) AS total,
                      SUM(prediction_status='DEFECTIVE') AS defective,
                      SUM(prediction_status='NON-DEFECTIVE') AS normal,
                      SUM(prediction_status='UNCERTAIN') AS uncertain
               FROM inspection_history GROUP BY day ORDER BY day""")]
    return {
        "total": int(total),
        "defective": int(by_status.get("DEFECTIVE", 0)),
        "non_defective": int(by_status.get("NON-DEFECTIVE", 0)),
        "uncertain": int(by_status.get("UNCERTAIN", 0)),
        "by_product_category": by_product,
        "by_defect_category": by_defect,
        "trend": trend,
    }


def clear_all() -> list[str]:
    """Delete all records. Returns the image paths that were stored so the caller can remove the files."""
    with connect() as conn:
        rows = conn.execute("SELECT stored_image_path, annotated_image_path FROM inspection_history").fetchall()
        paths = [p for r in rows for p in (r[0], r[1])]
        conn.execute("DELETE FROM inspection_history")
        conn.execute("DELETE FROM sqlite_sequence WHERE name='inspection_history'")
    return paths
