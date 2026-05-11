import csv
from datetime import datetime

import cv2


_FPS_FIELDS = [
    "timestamp", "frame", "elapsed_sec", "overall_fps", "instant_fps",
    "smoke_fire_count", "rgb_person_count", "thermal_person_count",
    "mapped_humans", "robot_x_mm", "robot_y_mm", "robot_theta_deg",
    "not_clear", "use_both_rgb_and_thermal",
]
# CSV and video writers for testing and debugging 


class FpsLogger:
    def __init__(self, path):
        self.path = path
        self.file = open(path, "w", newline="")
        self.writer = csv.DictWriter(self.file, fieldnames=_FPS_FIELDS)
        self.writer.writeheader()
        self.file.flush()

    def write(self, **fields):
        row = {k: fields.get(k, "") for k in _FPS_FIELDS}
        row["timestamp"] = datetime.now().isoformat(timespec="seconds")
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        if self.file:
            self.file.close()
            self.file = None


class LazyVideoWriter:

    def __init__(self, path, fps, fourcc="MJPG"):
        self.path = path
        self.fps = fps
        self.fourcc = cv2.VideoWriter_fourcc(*fourcc)
        self.writer = None

    def write(self, frame):
        if self.writer is None:
            h, w = frame.shape[:2]
            self.writer = cv2.VideoWriter(self.path, self.fourcc, self.fps, (w, h))
            if not self.writer.isOpened():
                raise RuntimeError(f"could not open video writer: {self.path}")
            print(f"writing video -> {self.path}", flush=True)
        self.writer.write(frame)

    def release(self):
        if self.writer is not None:
            self.writer.release()
            print(f"saved {self.path}", flush=True)
            self.writer = None
