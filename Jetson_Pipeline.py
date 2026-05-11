import os
import time
from contextlib import ExitStack

import cv2

from breezyslam.algorithms import RMHC_SLAM
from breezyslam.sensors import RPLidarA1 as LaserModel

import utils.config as cfg
from utils.trt_model import TRTModel
from utils.detectors import run_smoke_fire, run_rgb_person, run_thermal_person
from utils.lidar import reset_lidar, LidarScanReader
from utils.mapping import HumanMap, detection_to_world, update_robot_path
from utils.cameras import open_rgb, open_thermal
from utils.viz import draw_detections, build_debug_frame, render_map
from utils.logging_utils import FpsLogger, LazyVideoWriter

import numpy as np


def warmup(model, h, w):
    dummy = np.zeros((1, 3, h, w), dtype=np.float32)
    for _ in range(cfg.WARMUP_ITERS):
        model.infer(dummy)


def main():
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    print("loading engines")
    sf_model = TRTModel(cfg.RGB_SMOKE_FIRE_ENGINE, "smoke/fire")
    rgb_model = TRTModel(cfg.RGB_PERSON_ENGINE, "rgb-person")
    th_model = TRTModel(cfg.THERMAL_PERSON_ENGINE, "thermal-person")

    # warming up the models with dummy data to avoid first-run overhead during timing-critical loop
    print("warming up")
    warmup(sf_model, *cfg.SMOKE_FIRE_INPUT[::-1])
    warmup(rgb_model, *cfg.RGB_PERSON_INPUT[::-1])
    warmup(th_model, *cfg.THERMAL_PERSON_INPUT[::-1])

    print("opening cameras")
    rgb_cap = open_rgb()
    th_cap = open_thermal()

    print("starting lidar")
    lidar = reset_lidar(cfg.LIDAR_DEVICE, cfg.LIDAR_BAUDRATE)
    print("lidar info:  ", lidar.get_info())
    print("lidar health:", lidar.get_health())
    lidar.start_motor()
    time.sleep(2.0)

    reader = LidarScanReader(lidar)
    reader.start()

    slam = RMHC_SLAM(LaserModel(), cfg.MAP_SIZE_PIXELS, cfg.MAP_SIZE_METERS)
    mapbytes = bytearray(cfg.MAP_SIZE_PIXELS * cfg.MAP_SIZE_PIXELS)

    humans = HumanMap()
    robot_path = []
    prev_dist, prev_ang = None, None
    last_not_clear = 0.0
    last_frame_t = None
    last_map_img = None
    frame = 0
    t0 = time.time()

    fps_log = FpsLogger(cfg.FPS_LOG_PATH) if cfg.SAVE_FPS_LOG else None
    video = LazyVideoWriter(cfg.OUTPUT_VIDEO_PATH, cfg.OUTPUT_VIDEO_FPS) if cfg.SAVE_OUTPUT_VIDEO else None
    sf_video = LazyVideoWriter(cfg.SMOKE_FIRE_VIDEO_PATH, cfg.OUTPUT_VIDEO_FPS) if cfg.SAVE_SMOKE_FIRE_VIDEO else None

    print("running")
    try:
        while True:
            if cfg.MAX_FRAMES is not None and frame >= cfg.MAX_FRAMES:
                break

            ok_rgb, rgb = rgb_cap.read()
            ok_th, thermal = th_cap.read()
            if not ok_rgb or rgb is None:
                print("rgb stream ended"); break
            if not ok_th or thermal is None:
                print("thermal stream ended"); break

            # SLAM update from latest scan, falling back to previous if reader is stale.
            items = reader.get_latest_scan(max_age_sec=0.5)
            if items is not None:
                distances = [it[2] for it in items]
                angles    = [it[1] for it in items]
                if len(distances) > cfg.MIN_SAMPLES:
                    slam.update(distances, scan_angles_degrees=angles)
                    prev_dist, prev_ang = distances[:], angles[:]
                elif prev_dist is not None:
                    slam.update(prev_dist, scan_angles_degrees=prev_ang)
            elif prev_dist is not None:
                slam.update(prev_dist, scan_angles_degrees=prev_ang)
                items = [(15, prev_ang[i], prev_dist[i]) for i in range(len(prev_dist))]
            else:
                time.sleep(0.02)
                continue

            robot_x, robot_y, robot_theta = slam.getpos()
            update_robot_path(robot_path, robot_x, robot_y)

            # Smoke/fire detector always runs
            # person detector picks RGB or thermal based on smoke fire detector outputs
            sf_dets = run_smoke_fire(sf_model, rgb)
            sf_dbg = draw_detections(rgb, sf_dets, "RGB SMOKE/FIRE")

            now = time.time()
            if any(d["class_id"] in cfg.NOT_CLEAR_CLASS_IDS for d in sf_dets):
                last_not_clear = now
            not_clear = (now - last_not_clear) <= cfg.THERMAL_HOLD_SEC

            rgb_p_dets, th_p_dets = [], []
            # use both rgb and thermal is only for testing
            if cfg.USE_BOTH_RGB_AND_THERMAL:
                rgb_p_dets = run_rgb_person(rgb_model, rgb)
                th_p_dets  = run_thermal_person(th_model, thermal)
            elif not_clear:
                # uses thermal when fire or smoke detected
                th_p_dets = run_thermal_person(th_model, thermal)
            else:
                # uses rgb detector when no fire or smoke detected
                rgb_p_dets = run_rgb_person(rgb_model, rgb)

            # Project person detections into the world map.
            for d in rgb_p_dets:
                pt = detection_to_world(d, rgb.shape[1], "rgb", items,
                                        robot_x, robot_y, robot_theta)
                if pt is not None:
                    humans.update(pt[0], pt[1], now)

            for d in th_p_dets:
                pt = detection_to_world(d, thermal.shape[1], "thermal", items,
                                        robot_x, robot_y, robot_theta)
                if pt is not None:
                    humans.update(pt[0], pt[1], now)

            humans.prune(now)

            # Render map and debug frames.
            slam.getmap(mapbytes)
            map_img = render_map(mapbytes, robot_x, robot_y, robot_theta, robot_path, humans.people)
            last_map_img = map_img

            if cfg.SAVE_MAP_PNG and frame % cfg.SAVE_MAP_EVERY_N_FRAMES == 0:
                cv2.imwrite(cfg.OUTPUT_MAP_PNG_PATH, map_img)

            combined = build_debug_frame(rgb, thermal, sf_dets, rgb_p_dets, th_p_dets,
                                         frame, len(humans.people))

            if video and frame % cfg.VIDEO_WRITE_EVERY_N_FRAMES == 0:
                video.write(combined)
            if sf_video and frame % cfg.SMOKE_FIRE_VIDEO_WRITE_EVERY_N_FRAMES == 0:
                sf_video.write(sf_dbg)

            # Per-frame timing.
            t_now = time.time()
            inst_fps = 0.0 if last_frame_t is None else 1.0 / max(t_now - last_frame_t, 1e-6)
            last_frame_t = t_now

            if fps_log:
                elapsed = t_now - t0
                fps_log.write(
                    frame=frame,
                    elapsed_sec=f"{elapsed:.3f}",
                    overall_fps=f"{(frame + 1) / max(elapsed, 1e-6):.3f}",
                    instant_fps=f"{inst_fps:.3f}",
                    smoke_fire_count=len(sf_dets),
                    rgb_person_count=len(rgb_p_dets),
                    thermal_person_count=len(th_p_dets),
                    mapped_humans=len(humans.people),
                    robot_x_mm=f"{robot_x:.1f}",
                    robot_y_mm=f"{robot_y:.1f}",
                    robot_theta_deg=f"{robot_theta:.1f}",
                    not_clear=int(not_clear),
                    use_both_rgb_and_thermal=int(cfg.USE_BOTH_RGB_AND_THERMAL),
                )

            frame += 1
            if frame % cfg.LOG_EVERY == 0:
                fps = frame / max(time.time() - t0, 1e-6)
                print(f"frame {frame} | {fps:.2f} fps | sf {len(sf_dets)} "f"| rgb {len(rgb_p_dets)} | th {len(th_p_dets)} "f"| mapped {len(humans.people)}")

    except KeyboardInterrupt:
        print("interrupted.")

    finally:
        print("cleaning up")
        reader.stop()
        try:
            lidar.stop()
            lidar.stop_motor()
            lidar.disconnect()
        except Exception as e:
            print(f"lidar cleanup: {e}")

        rgb_cap.release()
        th_cap.release()

        if video:    video.release()
        if sf_video: sf_video.release()

        if cfg.SAVE_MAP_PNG and last_map_img is not None:
            cv2.imwrite(cfg.OUTPUT_MAP_PNG_PATH, last_map_img)
            print(f"saved {cfg.OUTPUT_MAP_PNG_PATH}")

        for m in (sf_model, rgb_model, th_model):
            m.destroy()

        if fps_log:
            fps_log.close()
            print(f"saved {cfg.FPS_LOG_PATH}")

        cv2.destroyAllWindows()
        print("done.")


if __name__ == "__main__":
    main()
