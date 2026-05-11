[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/IOMMwxQu)
# E6792 Spring 2026: Final Project

## FIRE: Firefighting Indoor Reconnaissance Explorer

FIRE is a compact edge-deployed robotic reconnaissance system for indoor
fire-response scenarios. It combines RGB fire/smoke detection, RGB and thermal
human detection, LiDAR-based SLAM, human marker projection, and joystick
teleoperation on a Jetson Nano 2GB platform.

## Highlights

- Runs on low-cost embedded hardware: NVIDIA Jetson Nano 2GB plus ESP32 motor
  controller.
- Uses lightweight YOLOv8n object detectors exported to ONNX and deployed as
  FP16 TensorRT engines.
- Detects fire and smoke from RGB frames.
- Uses RGB person detection in clear visibility.
- Switches to thermal person detection when fire or smoke indicates degraded
  visibility.
- Builds a 2D occupancy map using RPLIDAR A1 scans and BreezySLAM.
- Projects human detections into the SLAM map using camera bearing and nearby
  LiDAR range measurements.
- Saves debug videos, FPS logs, and final map visualizations for evaluation.

## Repository Structure

```text
.
├── Jetson_Pipeline.py
├── requirements.txt
├── models/
│   ├── yolov8n_fire_smoke_best_fp16.engine
│   ├── yolov8n_rgb_person_best_fp16.engine
│   └── yolov8n_thermal_person_best_fp16.engine
├── utils/
│   ├── cameras.py
│   ├── config.py
│   ├── detectors.py
│   ├── lidar.py
│   ├── logging_utils.py
│   ├── mapping.py
│   ├── trt_model.py
│   └── viz.py
├── esp32-teleoperation/
│   └── car_joystick_control.ino
├── output/
│   ├── *_rgb_thermal_slam_output.avi
│   ├── *_rgb_smoke_fire_output.avi
│   ├── *_slam_human_map_final.png
│   └── *_fps_log.csv
├── yolov8n_fire_detector/
├── yolov8n_rgb_detector/
├── yolov8n_thermal_detector/
└── yolov8n_thermal_detector_indoor_dataset/
```

## Installation

The project targets a Jetson Nano 2GB - JetPack 4.6 environment. Some packages are supplied by JetPack or the container image. 

```bash
sudo apt install python3-opencv

pip install -r requirements.txt

#Install breezyslam

git clone https://github.com/simondlevy/BreezySLAM.git 
cd BreezySLAM/python 
sudo python3 setup.py install

```

Additional setup notes:

- Install OpenCV through the Jetson system packages or container image.
- Install TensorRT through JetPack or an NVIDIA TensorRT container.
- Install PyCUDA in the same environment as TensorRT.
- Ensure the runtime user can access `/dev/video*` and `/dev/ttyUSB0`.

## Configuration

Runtime settings are included in `utils/config.py`.

Important defaults:

- RGB camera: `/dev/video0`
- Thermal camera: `/dev/video1`
- LiDAR: `/dev/ttyUSB0`
- LiDAR baud rate: `115200`

The current config uses deployment-style model paths under `/projects/...`.
This repository also includes TensorRT engines under `models/`, so update `utils/config.py` if running directly from this checkout.

## Running

1. Connect the RGB camera, thermal camera, and RPLIDAR A1.
2. Confirm the model engine paths in `utils/config.py`.
3. Confirm the output directory exists or can be created.

```bash
python3 Jetson_Pipeline.py
```

The script prints model loading messages, camera information LiDAR health, and periodic runtime summaries with FPS and detection counts.

## Outputs

The pipeline writes artifacts to the configured output directory. Sample outputs are included under `output/`.

- `*_rgb_thermal_slam_output.avi`: combined RGB and thermal debug video
- `*_rgb_smoke_fire_output.avi`: smoke/fire detection detections video
- `*_slam_human_map_final.png`: final occupancy map with robot path and human markers
- `*_fps_log.csv`: per-frame FPS, detection counts, robot pose, and detector mode information


## Training Directories

Training notebooks and experiment outputs are organized by detector:

- `yolov8n_fire_detector/YOLOv8n_Fire_Detector.ipynb`
- `yolov8n_rgb_detector/Yolov8n_RGB_Human_Detector.ipynb`
- `yolov8n_thermal_detector/YOLOv8n_Thermal_Imaging.ipynb`
- `yolov8n_thermal_detector_indoor_dataset YOLOv8n_Thermal_Imaging_Indoor_Dataset.ipynb`

The `runs/detect/...` directories contain validation plots, confusion matrices, prediction examples, training curves, exported `.pt` weights, and `.onnx` exports used before TensorRT conversion.

### Dataset Download for Training 

Each dataset is downloaded at the time of training and their respective commands are included in the corresponding jupyter notebook. 

## ESP32 Robot Teleoperation

The ESP32 firmware is in :

```text
esp32-teleoperation/car_joystick_control.ino
```

Flash the ESP32 using the Arduino IDE and connect the motor to the corresponding GPIO pins. 
