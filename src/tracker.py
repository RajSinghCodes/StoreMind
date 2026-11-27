
import cv2
from ultralytics import YOLO
from src.config import load_camera_config

from src.analytics.footfall import LineCounter
from src.database import (
    initialize_database,
    save_detections,
    save_footfall_event,
    start_session,
    finish_session,
)

def track_people(video_path=None, camera_id="CAM_01"):
    initialize_database()

    config = load_camera_config(camera_id)

    if video_path is None:
        video_path = config["video_path"]

    # 2. Load YOLO once
    model = YOLO("yolo26n.pt")

    # 3. Open the video
    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    session_id = start_session(camera_id, video_path)
    print(f"Recording session started: {session_id}")

    fps = video.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    frame_height = int(
        video.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    # 4. Create our entrance/exit counter
    # Initially, the virtual line is halfway down the video.
    counter = LineCounter(
    line_y=int(
        frame_height * config["entrance_line_ratio"]
    ),
    margin=config["line_margin"]
    )

    frame_number = 0
    batch = []
    saved_count = 0

    try:
        while True:
            # 5. Read the next frame
            success, frame = video.read()

            if not success:
                break

            frame_number += 1

            # 6. Detect and track people
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                imgsz=320,
                conf=0.25,
                device="cpu",
                verbose=False
            )

            result = results[0]
            boxes = result.boxes

            tracked_count = 0

            # 7. Extract tracking results
            if boxes is not None and boxes.id is not None:
                coordinates = boxes.xyxy.cpu().tolist()
                track_ids = boxes.id.int().cpu().tolist()
                confidences = boxes.conf.cpu().tolist()

                tracked_count = len(track_ids)

                # 8. Update entrance and exit counts
                events = counter.update(
                    coordinates,
                    track_ids
                )

                for event in events:
                    save_footfall_event(
                        camera_id=camera_id,
                        track_id=event["track_id"],
                        event_type=event["event_type"],
                        video_time=frame_number / fps,
                        session_id=session_id,
                    )
                # 9. Prepare observations for SQLite
                for coords, track_id, confidence in zip(
                    coordinates,
                    track_ids,
                    confidences
                ):
                    record = (
                        camera_id,
                        track_id,
                        frame_number,
                        frame_number / fps,
                        confidence,
                        *coords
                    )

                    batch.append(record)

            # 10. Save observations in batches
            if len(batch) >= 100:
                save_detections(batch, session_id)
                saved_count += len(batch)
                batch.clear()

            # 11. Draw tracking boxes and entrance line
            annotated = result.plot()
            annotated = counter.draw(annotated)

            # Resize the preview, not the source frame
            preview = cv2.resize(
                annotated,
                (640, 360)
            )

            cv2.putText(
                preview,
                f"Tracked people: {tracked_count}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                f"StoreMind - {camera_id}",
                preview
            )

            # Press Q to stop processing
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        # 12. Save remaining observations before exiting
        if batch:
            save_detections(batch, session_id)
            saved_count += len(batch)

        video.release()
        cv2.destroyAllWindows()
        finish_session(session_id)
        print(f"Recording session finished: {session_id}")

    # 13. Show the final results
    print("\n--- StoreMind Results ---")
    print(f"Camera: {camera_id}")
    print(f"Frames processed: {frame_number}")
    print(f"Observations saved: {saved_count}")
    print(f"Entries: {counter.entries}")
    print(f"Exits: {counter.exits}")