
import sqlite3
from pathlib import Path

DB_PATH = Path("data/storemind.db")


def initialize_database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                frame_number INTEGER NOT NULL,
                video_time REAL NOT NULL,
                confidence REAL NOT NULL,
                x1 REAL NOT NULL,
                y1 REAL NOT NULL,
                x2 REAL NOT NULL,
                y2 REAL NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS footfall_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                event_type TEXT NOT NULL,
                video_time REAL NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS recording_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                camera_id TEXT NOT NULL,
                video_path TEXT NOT NULL,
                started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                finished_at TEXT
            )
        """)
        # Upgrade existing tables without deleting old data.
    with sqlite3.connect(DB_PATH) as conn:
        for table in ("detections", "footfall_events"):
            columns = {
                row[1]
                for row in conn.execute(
                    f"PRAGMA table_info({table})"
                )
            }

            if "session_id" not in columns:
                conn.execute(
                    f"ALTER TABLE {table} "
                    "ADD COLUMN session_id INTEGER"
                )
    print("StoreMind database initialized!")


def save_detections(records, session_id):
    if not records:
        return

    rows = [
        (*record, session_id)
        for record in records
    ]

    with sqlite3.connect(DB_PATH) as conn:
        conn.executemany("""
            INSERT INTO detections (
                camera_id, track_id, frame_number,
                video_time, confidence,
                x1, y1, x2, y2, session_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, rows)
def save_footfall_event(
    camera_id,
    track_id,
    event_type,
    video_time,
    session_id
):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO footfall_events (
                camera_id, track_id, event_type,
                video_time, session_id
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            camera_id,
            track_id,
            event_type,
            video_time,
            session_id
        ))
def start_session(camera_id, video_path):
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute("""
            INSERT INTO recording_sessions (
                camera_id, video_path
            )
            VALUES (?, ?)
        """, (camera_id, video_path))

        return cursor.lastrowid


def finish_session(session_id):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            UPDATE recording_sessions
            SET finished_at = CURRENT_TIMESTAMP
            WHERE id = ?
        """, (session_id,))