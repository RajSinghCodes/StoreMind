
import cv2


def inspect_video(video_path):
    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    fps = video.get(cv2.CAP_PROP_FPS)
    total_frames = video.get(cv2.CAP_PROP_FRAME_COUNT)
    width = video.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = video.get(cv2.CAP_PROP_FRAME_HEIGHT)

    print(f"Resolution: {int(width)} x {int(height)}")
    print(f"FPS: {fps:.2f}")
    print(f"Total frames: {int(total_frames)}")

    if fps > 0:
        print(f"Duration: {total_frames / fps:.2f} seconds")

    video.release()
    

from ultralytics import YOLO


def detect_people(video_path):
    # Load the lightweight YOLO model once
    model = YOLO("yolo26n.pt")

    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame_count = 0

    try:
        while True:
            success, frame = video.read()

            if not success:
                break

            frame_count += 1

            # Detect only people (COCO class 0)
            results = model.predict(
                frame,
                classes=[0],
                imgsz=320,
                conf=0.3,
                device="cpu",
                verbose=False
            )

            result = results[0]
            people_count = len(result.boxes)

            # Draw detection boxes
            annotated_frame = result.plot()

            # Resize only the preview window
            preview = cv2.resize(
                annotated_frame, (640, 360)
            )

            cv2.putText(
                preview,
                f"People detected: {people_count}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow("StoreMind - Person Detection", preview)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        video.release()
        cv2.destroyAllWindows()

    print(f"Processed {frame_count} frames")