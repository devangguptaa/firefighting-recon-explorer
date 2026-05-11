import numpy as np

from .config import RGB_HFOV_DEG, THERMAL_HFOV_DEG,RGB_LIDAR_YAW_OFFSET_DEG, THERMAL_LIDAR_YAW_OFFSET_DEG,RGB_BEARING_SIGN, THERMAL_BEARING_SIGN,LIDAR_ANGLE_WINDOW_DEG, MIN_PERSON_RANGE_MM, MAX_PERSON_RANGE_MM,HUMAN_MERGE_DIST_MM, HUMAN_FORGET_AFTER_SEC,MAP_SIZE_PIXELS, MAP_SIZE_METERS,ROBOT_PATH_MAX_POINTS, ROBOT_PATH_MIN_DIST_MM


class HumanMap:
    # class to track 3D coords of detected huamns and delete stale markers 
    def __init__(self):
        self.people = [] # stores each detected and mapped person 
        self.next_id = 1

    def update(self, wx, wy, now):
        # find lidar points closest to the detection within a fixed angle 

        best_i, best_d = None, float("inf")
        for i, p in enumerate(self.people):
            d = np.hypot(wx - p["x"], wy - p["y"])
            if d < best_d:
                best_d, best_i = d, i

        if best_i is not None and best_d < HUMAN_MERGE_DIST_MM:
            p = self.people[best_i]
            alpha = 0.35
            p["x"] = (1 - alpha) * p["x"] + alpha * wx
            p["y"] = (1 - alpha) * p["y"] + alpha * wy
            p["last_seen"] = now
            p["hits"] += 1
        else:
            self.people.append({
                "id": self.next_id, "x": wx, "y": wy,
                "last_seen": now, "hits": 1,
            })
            self.next_id += 1

    def prune(self, now):
        self.people = [p for p in self.people if now - p["last_seen"] <= HUMAN_FORGET_AFTER_SEC]


def _angle_diff_deg(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def _detection_bearing(det, image_width, source):
    x1, _, x2, _ = det["box"]
    cx = 0.5 * (x1 + x2)
    if source == "rgb":
        hfov, offset, sign = RGB_HFOV_DEG, RGB_LIDAR_YAW_OFFSET_DEG, RGB_BEARING_SIGN
    else:
        hfov, offset, sign = THERMAL_HFOV_DEG, THERMAL_LIDAR_YAW_OFFSET_DEG, THERMAL_BEARING_SIGN
    norm = (cx - image_width / 2.0) / (image_width / 2.0)
    return sign * norm * (hfov / 2.0) + offset


def _range_for_angle(scan_items, target_deg):
    candidates = []
    for _, angle, distance in scan_items:
        if not (MIN_PERSON_RANGE_MM <= distance <= MAX_PERSON_RANGE_MM):
            continue
        if abs(_angle_diff_deg(angle, target_deg)) <= LIDAR_ANGLE_WINDOW_DEG:
            candidates.append(distance)
    return float(np.median(candidates)) if candidates else None


def _robot_to_world(rx, ry, robot_x, robot_y, robot_theta_deg):
    t = np.deg2rad(robot_theta_deg)
    wx = robot_x + rx * np.cos(t) - ry * np.sin(t)
    wy = robot_y + rx * np.sin(t) + ry * np.cos(t)
    return wx, wy


def detection_to_world(det, image_width, source, scan_items, robot_x, robot_y, robot_theta_deg):
    # convert 2D to world coordinates to project them onto slam map 
    bearing = _detection_bearing(det, image_width, source)
    rng = _range_for_angle(scan_items, bearing)
    if rng is None:
        return None
    b = np.deg2rad(bearing)
    rx, ry = rng * np.cos(b), rng * np.sin(b) 
    return _robot_to_world(rx, ry, robot_x, robot_y, robot_theta_deg)


def world_to_pixel(wx_mm, wy_mm):
    px = int(wx_mm / 1000.0 / MAP_SIZE_METERS * MAP_SIZE_PIXELS)
    py = MAP_SIZE_PIXELS - int(wy_mm / 1000.0 / MAP_SIZE_METERS * MAP_SIZE_PIXELS)
    return (max(0, min(MAP_SIZE_PIXELS - 1, px)),
            max(0, min(MAP_SIZE_PIXELS - 1, py)))


def update_robot_path(path, x, y):
    if not path:
        path.append((x, y))
        return
    if np.hypot(x - path[-1][0], y - path[-1][1]) >= ROBOT_PATH_MIN_DIST_MM:
        path.append((x, y))
    if len(path) > ROBOT_PATH_MAX_POINTS:
        del path[: len(path) - ROBOT_PATH_MAX_POINTS]
