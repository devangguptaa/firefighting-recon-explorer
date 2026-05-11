import cv2
import numpy as np

from .config import MAP_SIZE_PIXELS
from .mapping import world_to_pixel


_FONT = cv2.FONT_HERSHEY_SIMPLEX
# helpers for drawing frames and SLAM maps

def draw_detections(frame, dets, title):
    out = frame.copy()
    cv2.putText(out, title, (15, 30), _FONT, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    for d in dets:
        x1, y1, x2, y2 = d["box"].astype(int)
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(out, f"{d['label']} {d['score']:.2f}", (x1, max(20, y1 - 8)), _FONT, 0.55, (0, 255, 0), 2, cv2.LINE_AA)
    return out


def stack_rgb_thermal(rgb, thermal):
    h_rgb = rgb.shape[0]
    h_t, w_t = thermal.shape[:2]
    if h_t <= 0 or w_t <= 0:
        return rgb
    new_w = int(w_t * h_rgb / h_t)
    return np.hstack([rgb, cv2.resize(thermal, (new_w, h_rgb))])


def build_debug_frame(rgb, thermal, sf_dets, rgb_p_dets, t_p_dets, frame_idx, n_humans):
    # combines rbg and thermal frame for demo 

    rgb_dbg = draw_detections(rgb, sf_dets + rgb_p_dets, "RGB")
    th_dbg  = draw_detections(thermal, t_p_dets, "THERMAL")
    combined = stack_rgb_thermal(rgb_dbg, th_dbg)
    cv2.putText(combined,f"Frame {frame_idx} | RGB ppl {len(rgb_p_dets)} | "f"Thermal ppl {len(t_p_dets)} | Mapped {n_humans}",(15, combined.shape[0] - 18), _FONT, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
    return combined


def render_map(mapbytes, robot_x, robot_y, robot_theta_deg, robot_path, humans):

    arr = np.frombuffer(mapbytes, dtype=np.uint8).reshape((MAP_SIZE_PIXELS, MAP_SIZE_PIXELS))
    img = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

    # robot path based on tracked robot positions ove time 
    for i in range(1, len(robot_path)):
        p1 = world_to_pixel(*robot_path[i - 1])
        p2 = world_to_pixel(*robot_path[i])
        cv2.line(img, p1, p2, (173, 216, 230), 1, cv2.LINE_AA)

    # Start marker
    if robot_path:
        sp = world_to_pixel(*robot_path[0])
        cv2.circle(img, sp, 5, (0, 255, 0), -1)
        cv2.putText(img, "START", (sp[0] + 6, sp[1] - 6), _FONT, 0.4, (0, 255, 0), 1, cv2.LINE_AA)

    # final robot position and orientation

    rp = world_to_pixel(robot_x, robot_y)
    cv2.circle(img, rp, 4, (0, 0, 255), -1)
    th = np.deg2rad(robot_theta_deg)
    end = (int(rp[0] + 15 * np.cos(th)), int(rp[1] - 15 * np.sin(th)))
    cv2.line(img, rp, end, (0, 0, 255), 2)

    # marks human detections using world coordinates 
    for p in humans:
        hp = world_to_pixel(p["x"], p["y"])
        cv2.circle(img, hp, 6, (255, 0, 0), -1)
        cv2.putText(img, f"H{p['id']}", (hp[0] + 7, hp[1] - 7),_FONT, 0.45, (255, 0, 0), 1, cv2.LINE_AA)

    cv2.putText(img, f"Humans: {len(humans)}", (10, 25),_FONT, 0.65, (255, 0, 0), 2, cv2.LINE_AA)
    return img
