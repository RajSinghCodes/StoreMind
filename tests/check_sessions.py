
import sqlite3

db = sqlite3.connect("data/storemind.db")

sessions = db.execute("""
    SELECT id, camera_id, started_at, finished_at
    FROM recording_sessions
    ORDER BY id DESC
    LIMIT 5
""").fetchall()

print("\n--- Recent recording sessions ---")

for session in sessions:
    session_id, camera_id, started, finished = session

    detections = db.execute("""
        SELECT COUNT(*)
        FROM detections
        WHERE session_id = ?
    """, (session_id,)).fetchone()[0]

    events = db.execute("""
        SELECT event_type, COUNT(*)
        FROM footfall_events
        WHERE session_id = ?
        GROUP BY event_type
    """, (session_id,)).fetchall()

    print(f"\nSession: {session_id}")
    print(f"Camera: {camera_id}")
    print(f"Started: {started}")
    print(f"Finished: {finished}")
    print(f"Detections: {detections}")
    print(f"Footfall events: {events}")

db.close()