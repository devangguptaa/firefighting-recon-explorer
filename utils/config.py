import os
from datetime import datetime

# slam parametsers
MAP_SIZE_PIXELS = 500
MAP_SIZE_METERS = 10
MIN_SAMPLES = 100

# LiDAR
LIDAR_DEVICE = "/dev/ttyUSB0"
LIDAR_BAUDRATE = 115200

# Camera 
RGB_DEVICE     = "/dev/video0"
THERMAL_DEVICE = "/dev/video1"


# model paths
RGB_SMOKE_FIRE_ENGINE  = "/projects/yolov8n_fire/best_fp16.engine"
RGB_PERSON_ENGINE      = "/projects/yolov8n_rgb/yolov8n_fp16.engine"
THERMAL_PERSON_ENGINE  = "/projects/yolov8n_thermal/best_fp16.engine"

# reduced inference size 
SMOKE_FIRE_INPUT  = (320, 320)
RGB_PERSON_INPUT  = (320, 320)
THERMAL_PERSON_INPUT = (320, 320)

# confidence thresholds
SMOKE_FIRE_CONF = 0.40
PERSON_CONF     = 0.40
IOU_THRESH      = 0.45

SMOKE_FIRE_CLASSES = ["fire", "smoke"]
PERSON_CLASSES = ["person"]
NOT_CLEAR_CLASS_IDS = [0, 1] 

# human marker properties
RGB_HFOV_DEG = 70.0
THERMAL_HFOV_DEG = 82.0
RGB_LIDAR_YAW_OFFSET_DEG = 0.0
THERMAL_LIDAR_YAW_OFFSET_DEG = 0.0
RGB_BEARING_SIGN = 1.0
THERMAL_BEARING_SIGN = 1.0

# marker params
LIDAR_ANGLE_WINDOW_DEG = 6.0
HUMAN_MERGE_DIST_MM    = 1000
HUMAN_FORGET_AFTER_SEC = 15.0
MIN_PERSON_RANGE_MM    = 300
MAX_PERSON_RANGE_MM    = 8000

# testing flags
USE_BOTH_RGB_AND_THERMAL = False
THERMAL_HOLD_SEC = 3.0     


ROBOT_PATH_MAX_POINTS  = 2000
ROBOT_PATH_MIN_DIST_MM = 50

# logging and debugging
WARMUP_ITERS = 5
LOG_EVERY    = 30
MAX_FRAMES   = None 

# Output
RUN_TS = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = "/projects/output"

OUTPUT_VIDEO_PATH      = os.path.join(OUTPUT_DIR, f"{RUN_TS}_rgb_thermal_slam.avi")
SMOKE_FIRE_VIDEO_PATH  = os.path.join(OUTPUT_DIR, f"{RUN_TS}_rgb_smoke_fire.avi")
OUTPUT_MAP_PNG_PATH    = os.path.join(OUTPUT_DIR, f"{RUN_TS}_slam_human_map.png")
FPS_LOG_PATH           = os.path.join(OUTPUT_DIR, f"{RUN_TS}_fps_log.csv")

OUTPUT_VIDEO_FPS = 5.0
VIDEO_WRITE_EVERY_N_FRAMES = 3
SMOKE_FIRE_VIDEO_WRITE_EVERY_N_FRAMES = 5
SAVE_MAP_EVERY_N_FRAMES = 60

SAVE_OUTPUT_VIDEO     = True
SAVE_SMOKE_FIRE_VIDEO = True
SAVE_MAP_PNG          = True
SAVE_FPS_LOG          = True

