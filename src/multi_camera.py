import cv2
from ultralytics import YOLO

from src.config import load_camera_config
from src.database import (
    initialize_database,
    save_detections,
    save_footfall_event,
    start_session,
    finish_session,
)
from src.analytics.footfall import LineCounter


class MultiCameraEngine:
    def __init__(self, camera_ids):
        self.camera_ids = camera_ids

        # Load YOLO only ONCE
        self.model = YOLO("yolo26n.pt")

        self.cameras = {}

        for camera_id in camera_ids:
            config = load_camera_config(camera_id)

            video_path = config["video_path"]

            video = cv2.VideoCapture(video_path)

            if not video.isOpened():
                raise RuntimeError(
                    f"Cannot open video: {video_path}"
                )

            fps = video.get(cv2.CAP_PROP_FPS)

            if fps <= 0:
                fps = 30

            frame_height = int(
                video.get(cv2.CAP_PROP_FRAME_HEIGHT)
            )

            counter = LineCounter(
                line_y=int(
                    frame_height *
                    config["entrance_line_ratio"]
                ),
                margin=config["line_margin"]
            )

            session_id = start_session(
                camera_id,
                video_path
            )

            self.cameras[camera_id] = {
                "video": video,
                "fps": fps,
                "counter": counter,
                "session_id": session_id,
                "frame_number": 0,
                "batch": [],
                "saved_count": 0,
            }

            print(
                f"{camera_id}: session {session_id} started"
            )

    def run(self):
        try:
            while True:
                frames = []
                active_camera_ids = []

                # Read one frame from each camera
                for camera_id in self.camera_ids:
                    camera = self.cameras[camera_id]

                    success, frame = camera["video"].read()

                    if success:
                        frames.append(frame)
                        active_camera_ids.append(camera_id)

                # Stop when no camera has frames left
                if not frames:
                    break

                # ONE YOLO inference call
                results = self.model.track(
                    frames,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=[0],
                    imgsz=320,
                    conf=0.25,
                    device="cpu",
                    verbose=False
                )

                # Process each camera's result independently
                for camera_id, result in zip(
                    active_camera_ids,
                    results
                ):
                    self.process_camera_result(
                        camera_id,
                        result
                    )

                # Stop if Q is pressed
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        finally:
            self.close()

    def process_camera_result(
        self,
        camera_id,
        result
    ):
        camera = self.cameras[camera_id]

        camera["frame_number"] += 1

        frame_number = camera["frame_number"]
        fps = camera["fps"]
        counter = camera["counter"]
        session_id = camera["session_id"]

        boxes = result.boxes

        tracked_count = 0

        if boxes is not None and boxes.id is not None:

            coordinates = boxes.xyxy.cpu().tolist()

            track_ids = (
                boxes.id.int().cpu().tolist()
            )

            confidences = (
                boxes.conf.cpu().tolist()
            )

            tracked_count = len(track_ids)

            # Footfall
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

            # Detection records
            for coords, track_id, confidence in zip(
                coordinates,
                track_ids,
                confidences
            ):
                camera["batch"].append((
                    camera_id,
                    track_id,
                    frame_number,
                    frame_number / fps,
                    confidence,
                    *coords
                ))

        # Save in batches
        if len(camera["batch"]) >= 100:
            save_detections(
                camera["batch"],
                session_id
            )

            camera["saved_count"] += len(
                camera["batch"]
            )

            camera["batch"].clear()

        # Draw result
        annotated = result.plot()

        annotated = counter.draw(
            annotated
        )

        preview = cv2.resize(
            annotated,
            (640, 360)
        )

        cv2.putText(
            preview,
            f"Camera: {camera_id}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            preview,
            f"Tracked: {tracked_count}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow(
            f"StoreMind - {camera_id}",
            preview
        )

    def close(self):
        print("\n--- Multi-Camera Results ---")

        for camera_id in self.camera_ids:

            camera = self.cameras[camera_id]

            if camera["batch"]:
                save_detections(
                    camera["batch"],
                    camera["session_id"]
                )

                camera["saved_count"] += len(
                    camera["batch"]
                )

                camera["batch"].clear()

            camera["video"].release()

            finish_session(
                camera["session_id"]
            )

            print(
                f"\n{camera_id}"
            )

            print(
                f"Frames: "
                f"{camera['frame_number']}"
            )

            print(
                f"Observations: "
                f"{camera['saved_count']}"
            )

            print(
                f"Entries: "
                f"{camera['counter'].entries}"
            )

            print(
                f"Exits: "
                f"{camera['counter'].exits}"
            )

        cv2.destroyAllWindows()


def run_multi_camera():
    initialize_database()

    engine = MultiCameraEngine(
        ["CAM_01", "CAM_02"]
    )

    engine.run()