
import cv2


class LineCounter:
    def __init__(self, line_y, margin=10):
        self.line_y = line_y
        self.margin = margin

        self.entries = 0
        self.exits = 0

        # Remember each tracked person's last known side
        self.last_side = {}

    def get_side(self, y):
        if y < self.line_y - self.margin:
            return "above"

        if y > self.line_y + self.margin:
            return "below"

        return None

    def update(self, boxes, track_ids):
        events = []

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box

            # Bottom of the bounding box approximates
            # the person's position on the ground.
            current_side = self.get_side(y2)

            if current_side is None:
                continue

            previous_side = self.last_side.get(track_id)

            if previous_side == "above" and current_side == "below":
                self.entries += 1

                events.append({
                    "track_id": track_id,
                    "event_type": "IN"
                })

                print(f"Person {track_id} entered")

            elif previous_side == "below" and current_side == "above":
                self.exits += 1

                events.append({
                    "track_id": track_id,
                    "event_type": "OUT"
                })

                print(f"Person {track_id} exited")

            self.last_side[track_id] = current_side

        return events

    def draw(self, frame):
        height, width = frame.shape[:2]

        cv2.line(
            frame,
            (0, self.line_y),
            (width, self.line_y),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"IN: {self.entries}  OUT: {self.exits}",
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        return frame