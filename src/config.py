
import json
from pathlib import Path


def load_camera_config(camera_id):
    config_path = Path("config/cameras.json")

    with config_path.open("r", encoding="utf-8") as file:
        cameras = json.load(file)

    if camera_id not in cameras:
        raise ValueError(f"Unknown camera: {camera_id}")

    config = cameras[camera_id]
    ratio = config["entrance_line_ratio"]

    if not 0 < ratio < 1:
        raise ValueError("entrance_line_ratio must be between 0 and 1")

    return config