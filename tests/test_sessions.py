
from src.database import (
    initialize_database,
    start_session,
    finish_session,
)

initialize_database()

session_id = start_session(
    camera_id="TEST_CAM",
    video_path="test_video.avi",
)

print(f"Created session: {session_id}")

finish_session(session_id)

print("Session finished successfully!")