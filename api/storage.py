import sqlite3
from contextlib import closing
from pathlib import Path


DB_PATH = Path(__file__).resolve().parents[1] / "data" / "readings.db"


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS readings (
                id INTEGER PRIMARY KEY,
                machine_id TEXT NOT NULL,
                recorded_at_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                product_type TEXT NOT NULL,
                air_temperature_k REAL NOT NULL,
                process_temperature_k REAL NOT NULL,
                rotational_speed_rpm INTEGER NOT NULL,
                torque_nm REAL NOT NULL,
                tool_wear_min INTEGER NOT NULL,
                failure_probability REAL NOT NULL,
                alert_threshold REAL NOT NULL,
                alert INTEGER NOT NULL CHECK (alert IN (0, 1))
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS readings_by_machine_time
            ON readings(machine_id, recorded_at_utc DESC, id DESC)
        """)


def save_reading(machine_id, reading, probability, threshold, alert):
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        cursor = conn.execute(
            """
            INSERT INTO readings (
                machine_id, product_type, air_temperature_k,
                process_temperature_k, rotational_speed_rpm,
                torque_nm, tool_wear_min, failure_probability,
                alert_threshold, alert
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                machine_id.strip(),
                reading.product_type,
                reading.air_temperature_k,
                reading.process_temperature_k,
                reading.rotational_speed_rpm,
                reading.torque_nm,
                reading.tool_wear_min,
                probability,
                threshold,
                int(alert),
            ),
        )
        return cursor.lastrowid


def get_machine_readings(machine_id, limit=50):
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT * FROM readings
            WHERE machine_id = ?
            ORDER BY recorded_at_utc DESC, id DESC
            LIMIT ?
            """,
            (machine_id.strip(), limit),
        ).fetchall()
        return [dict(row) for row in rows]


def get_latest_machine_readings():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""
            WITH ranked_readings AS (
                SELECT machine_id, id, recorded_at_utc, failure_probability,
                       alert_threshold, alert,
                       ROW_NUMBER() OVER (
                           PARTITION BY machine_id
                           ORDER BY recorded_at_utc DESC, id DESC
                       ) AS reading_rank
                FROM readings
            )
            SELECT machine_id, id, recorded_at_utc, failure_probability,
                   alert_threshold, alert
            FROM ranked_readings
            WHERE reading_rank = 1
            ORDER BY machine_id
        """).fetchall()
        return [dict(row) for row in rows]
