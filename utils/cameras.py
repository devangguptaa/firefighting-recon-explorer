import cv2
from .config import RGB_DEVICE, THERMAL_DEVICE

# helper function to safely open rgb and thermal camera 

def _open(device, fourcc, w, h, fps):
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"could not open {device}")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        raise RuntimeError(f"{device} opened but read failed")
    print(f"{device}: {frame.shape} {frame.dtype}", flush=True)
    return cap


def open_rgb():
    return _open(RGB_DEVICE, "MJPG", 640, 480, 30)


def open_thermal():
    return _open(THERMAL_DEVICE, "BGR3", 160, 120, 9)
