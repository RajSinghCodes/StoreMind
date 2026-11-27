
import sqlite3

connection = sqlite3.connect("data/storemind.db")

# Check how many tracking observations we have
detections = connection.execute(
    "SELECT COUNT(*) FROM detections"
).fetchone()[0]

# Check how many entry and exit events we have
entries = connection.execute(
    "SELECT COUNT(*) FROM footfall_events WHERE event_type = 'IN'"
).fetchone()[0]

exits = connection.execute(
    "SELECT COUNT(*) FROM footfall_events WHERE event_type = 'OUT'"
).fetchone()[0]

print("\n--- StoreMind Database Report ---")
print(f"Tracking observations: {detections}")
print(f"Entries: {entries}")
print(f"Exits: {exits}")

print("\nLatest crossing events:")

events = connection.execute("""
    SELECT camera_id, track_id, event_type, video_time
    FROM footfall_events
    ORDER BY id DESC
    LIMIT 5
""").fetchall()

for event in events:
    print(event)

connection.close()