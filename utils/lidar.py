############################
# The following code/file has been copied from

# Name of the external resource: simondlevy/BreezySLAM (Github Repository)

# Link to the external resource: https://github.com/simondlevy/BreezySLAM

# File: examples/rpslam.py

# The lidar read and iterator sections are adopted from the example 
##################################


import threading
import time

import rplidar as _rp
from rplidar import RPLidar, RPLidarException


# breezyslam is unreliable with RPLIDAR A1. The stock _process_scan throws on flag-bit mismatches that the A1 sometimes emits. Re-decode the packet ourselves instead of dropping it.
_orig_process_scan = _rp._process_scan

def _tolerant_process_scan(raw):
    try:
        return _orig_process_scan(raw)
    except RPLidarException:
        new_scan = bool(raw[0] & 0b1)
        quality  = raw[0] >> 2
        angle    = ((raw[1] >> 1) + (raw[2] << 7)) / 64.0
        distance = (raw[3] + (raw[4] << 8)) / 4.0
        return new_scan, quality, angle, distance

_rp._process_scan = _tolerant_process_scan


def reset_lidar(device, baudrate=115200):
    # hard resets lidar at boot to in case preivous runs left it in a bad state. This is needed as during testing we often interrupt the program with Ctrl-C which can leave the lidar in a bad state

    lidar = RPLidar(device, baudrate=baudrate)
    try:
        lidar.stop()
        lidar.stop_motor()
        lidar.disconnect()
    except Exception:
        pass
    time.sleep(0.5)

    lidar = RPLidar(device, baudrate=baudrate)
    try:
        lidar._serial.dtr = True
        lidar._serial.rts = True
        time.sleep(0.5)
        lidar._serial.reset_input_buffer()
    except Exception:
        pass
    return lidar


def _make_iterator(lidar):
    it = lidar.iter_scans()
    # warm up the ldar and iterator 
    for _ in range(3):
        try:
            next(it)
        except Exception:
            pass
    return it


class LidarScanReader:

    def __init__(self, lidar):
        self.lidar = lidar
        self.iterator = None
        self.lock = threading.Lock()
        self.latest_scan = None
        self.latest_time = 0.0
        self.running = False
        self.thread = None
        self.bad_scan_count = 0

    def start(self):
        self.running = True
        self.iterator = _make_iterator(self.lidar)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _reset_stream(self):
        try:
            self.lidar.stop()
        except Exception:
            pass
        try:
            self.lidar.clear_input()
        except Exception:
            pass
        try:
            ser = getattr(self.lidar, "_serial", None)
            if ser is not None:
                ser.reset_input_buffer()
                ser.reset_output_buffer()
        except Exception:
            pass
        time.sleep(0.2)
        try:
            self.iterator = _make_iterator(self.lidar)
        except Exception as e:
            print(f"lidar reader restart failed: {e}", flush=True)
            time.sleep(0.5)

    def _run(self):
        while self.running:
            try:
                items = list(next(self.iterator))
                if not items:
                    continue
                with self.lock:
                    self.latest_scan = items
                    self.latest_time = time.time()
            except (RPLidarException, StopIteration) as e:
                self.bad_scan_count += 1
                print(f"lidar reader: {e!r}", flush=True)
                self._reset_stream()
            except Exception as e:
                self.bad_scan_count += 1
                print(f"lidar reader: {e!r}", flush=True)
                self._reset_stream()

    def get_latest_scan(self, max_age_sec=0.5):
        with self.lock:
            if self.latest_scan is None:
                return None
            if time.time() - self.latest_time > max_age_sec:
                return None
            return list(self.latest_scan)

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
