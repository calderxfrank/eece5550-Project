"""
Northeastern University
EECE 5550 - Mobile Robotics

eskf_lidar.py

ESKF with LiDAR scan-matching corrections (Level 2 LiDAR fusion).

This subclasses ErrorStateKalmanFilter from eskf.py and leaves its
prediction, accelerometer, and IMU-yaw updates unchanged. It only adds
update_velodyne_sync().

LiDAR correction (scan-to-keyframe):
    * Each processed scan is flattened to 2D and matched with ICP against
      a keyframe scan. The ICP seed is the relative pose the filter
      predicts between the keyframe and the scan time.
    * keyframe_pose (+) icp_pose gives a measured pose [x, y, yaw] at the
      scan time. It is shifted forward to the current filter time using
      the filter's own motion since the scan, then fused as a direct
      x, y, yaw measurement on error-state indices 0, 1, 4 (the same yaw
      index eskf.py uses).
    * Scans are matched to the filter's pose by utime through a short pose
      history, so the correction is correct even if the LiDAR stream runs
      slightly ahead of or behind the odometry stream.
    * A new keyframe is taken after KEYFRAME_DIST metres or KEYFRAME_ANGLE
      of motion. Matching against a keyframe instead of the previous scan
      keeps small ICP errors from adding up at 10 Hz.
    * Bad matches are rejected by ICP quality checks (overlap, RMSE) and a
      chi-square gate on the innovation.

Note: the keyframe pose comes from the filter itself, so the measurement
is correlated with the state. SIGMA_LIDAR_* is set larger than the raw
ICP accuracy to account for this. This corrects local drift (wheel slip,
heading error) but is not loop closure, so global drift is reduced, not
removed.

Usage (live, with data_stream.py running):
    python eskf_lidar.py
    python eskf_lidar.py --no-lidar           # same as eskf.py
Offline (much faster): see run_offline.py
"""

import argparse
import csv
import math
import time
from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from ekf import STREAM_PORTS, _build_readers
from eskf import ErrorStateKalmanFilter
from lidar_scan_matcher import (
    icp_2d, scan_to_2d, se2_between, se2_compose, se2_inverse, wrap_angle,
)


class LidarErrorStateKalmanFilter(ErrorStateKalmanFilter):

    SIGMA_LIDAR_XY = 0.08                 # m
    SIGMA_LIDAR_YAW = math.radians(1.0)   # rad

    # Overrides eskf.py's 0.08 for this subclass only. eskf.py adds
    # SIGMA_ODOM_V**2 * dt**2 of position noise per 100 Hz step, which tells
    # the filter odometry drifts under 1 cm/s, so it would ignore LiDAR
    # position corrections. Without LiDAR nothing else corrects position, so
    # this value has no effect on ESKF-only runs (checked: identical output).
    SIGMA_ODOM_V = 1.0

    LIDAR_MIN_INTERVAL_S = 0.5            # process at most 2 scans per second
    KEYFRAME_DIST = 2.0                   # m
    KEYFRAME_ANGLE = math.radians(15.0)   # rad
    GATE_CHI2 = 16.27                     # chi-square, 3 dof, 99.9%
    MAX_CONSECUTIVE_REJECTS = 5           # then re-anchor the keyframe
    POSE_HISTORY_S = 10.0
    POSE_LOOKUP_TOL_S = 0.05

    def __init__(self, output_csv="eskf_lidar_results.csv",
                 lidar_log_csv="lidar_updates.csv", use_lidar=True):
        super().__init__(output_csv=output_csv)
        self.use_lidar = use_lidar

        self._pose_hist = deque()            # (utime, x, y, yaw)
        self._kf_points = None
        self._kf_tree = None
        self._kf_pose = None
        self._last_scan_utime = None
        self._consecutive_rejects = 0
        self.lidar_stats = {}

        self._lidar_log_file = open(lidar_log_csv, "w", newline="")
        self._lidar_log = csv.writer(self._lidar_log_file)
        self._lidar_log.writerow([
            "utime", "status", "n_points", "icp_iters", "inlier_frac", "icp_rmse",
            "mahalanobis_d2", "innov_x", "innov_y", "innov_yaw",
        ])
        print(f"LiDAR scan matching {'ENABLED' if use_lidar else 'DISABLED'}.")

    # --------------------------------------------------------------
    # Pose history (filled after each odometry step)
    # --------------------------------------------------------------

    def _current_pose(self) -> np.ndarray:
        return np.array([self._position[0], self._position[1], self._get_euler()[2]])

    def update_odometry(self, record):
        super().update_odometry(record)
        with self._lock:
            if self._closed or self._position is None:
                return
            ut = self._prev_odom.utime
            if self._pose_hist and self._pose_hist[-1][0] >= ut:
                return
            p = self._current_pose()
            self._pose_hist.append((ut, p[0], p[1], p[2]))
            cutoff = ut - self.POSE_HISTORY_S * 1e6
            while self._pose_hist and self._pose_hist[0][0] < cutoff:
                self._pose_hist.popleft()

    def _pose_at(self, utime):
        """Filter pose at utime by interpolating the history. None if unavailable."""
        h = self._pose_hist
        if not h:
            return None
        tol = self.POSE_LOOKUP_TOL_S * 1e6
        if utime < h[0][0] or utime > h[-1][0] + tol:
            return None
        if utime >= h[-1][0]:
            return np.array(h[-1][1:])
        # Binary search on the deque (converted lazily; history is short).
        times = [e[0] for e in h]
        j = int(np.searchsorted(times, utime))
        if times[j] == utime:
            return np.array(h[j][1:])
        t0, x0, y0, a0 = h[j - 1]
        t1, x1, y1, a1 = h[j]
        w = (utime - t0) / (t1 - t0)
        return np.array([
            x0 + w * (x1 - x0),
            y0 + w * (y1 - y0),
            wrap_angle(a0 + w * wrap_angle(a1 - a0)),
        ])

    # --------------------------------------------------------------
    # LiDAR update
    # --------------------------------------------------------------

    def _log(self, utime, status, n=0, res=None, d2=float("nan"), innov=None):
        self.lidar_stats[status] = self.lidar_stats.get(status, 0) + 1
        if self._closed:
            return
        iv = innov if innov is not None else [float("nan")] * 3
        self._lidar_log.writerow([
            utime, status, n,
            res.iterations if res else 0,
            f"{res.inlier_frac:.4f}" if res else "nan",
            f"{res.rmse:.4f}" if res else "nan",
            f"{d2:.4f}", f"{iv[0]:.4f}", f"{iv[1]:.4f}", f"{iv[2]:.5f}",
        ])

    def _set_keyframe(self, pts, pose):
        self._kf_points = pts
        self._kf_tree = cKDTree(pts)
        self._kf_pose = np.asarray(pose, dtype=float)
        self._consecutive_rejects = 0

    def wants_scan(self, utime) -> bool:
        """Cheap check so callers can skip decoding scans that will be ignored."""
        if not self.use_lidar:
            return False
        return (self._last_scan_utime is None or
                utime - self._last_scan_utime >= self.LIDAR_MIN_INTERVAL_S * 1e6)

    def update_velodyne_sync(self, scan):
        if not self.wants_scan(scan.utime):
            return

        with self._lock:
            if self._closed or self._position is None:
                return
            pose_scan = self._pose_at(scan.utime)
            if pose_scan is None:
                self._log(scan.utime, "no_pose")
                return

        # Heavy work outside the lock so odometry/IMU threads keep running.
        pts = scan_to_2d(scan.points)
        self._last_scan_utime = scan.utime

        if self._kf_points is None:
            with self._lock:
                self._set_keyframe(pts, pose_scan)
                self._log(scan.utime, "keyframe_init", len(pts))
            return

        init = se2_between(self._kf_pose, pose_scan)
        res = icp_2d(pts, self._kf_points, self._kf_tree, init)

        with self._lock:
            if self._closed:
                return
            if not res.ok:
                # Re-anchor so we don't keep matching against a stale keyframe.
                self._log(scan.utime, "icp_" + res.reason, len(pts), res)
                if len(pts) >= 150:
                    self._set_keyframe(pts, pose_scan)
                return

            z_scan = se2_compose(self._kf_pose, res.pose)   # measured pose at scan time

            # Shift the measurement to the current filter time using the
            # filter's own motion since the scan.
            pose_scan_now = self._pose_at(scan.utime)
            if pose_scan_now is None:
                pose_scan_now = pose_scan
            cur = self._current_pose()
            delta = se2_between(pose_scan_now, cur)
            z_now = se2_compose(z_scan, delta)

            innov = np.array([
                z_now[0] - cur[0],
                z_now[1] - cur[1],
                wrap_angle(z_now[2] - cur[2]),
            ])
            H = np.zeros((3, self.STATE_SIZE))
            H[0, 0] = 1.0
            H[1, 1] = 1.0
            H[2, 4] = 1.0
            R = np.diag([self.SIGMA_LIDAR_XY ** 2,
                         self.SIGMA_LIDAR_XY ** 2,
                         self.SIGMA_LIDAR_YAW ** 2])
            S = H @ self._P @ H.T + R
            d2 = float(innov @ np.linalg.solve(S, innov))

            if d2 > self.GATE_CHI2:
                self._consecutive_rejects += 1
                self._log(scan.utime, "gated", len(pts), res, d2, innov)
                if self._consecutive_rejects >= self.MAX_CONSECUTIVE_REJECTS:
                    self._set_keyframe(pts, pose_scan)
                return

            self._measurement_update(H, R, innov)
            self._consecutive_rejects = 0
            self._log(scan.utime, "accepted", len(pts), res, d2, innov)

            # Posterior pose at scan time, used to anchor the next keyframe.
            post_scan = se2_compose(self._current_pose(), se2_inverse(delta))
            rel = se2_between(self._kf_pose, post_scan)
            if math.hypot(rel[0], rel[1]) > self.KEYFRAME_DIST or \
                    abs(rel[2]) > self.KEYFRAME_ANGLE:
                self._set_keyframe(pts, post_scan)

    def finish(self, plot_path="eskf_lidar_trajectory.png"):
        super().finish(plot_path=plot_path)
        try:
            self._lidar_log_file.flush()
            self._lidar_log_file.close()
        except ValueError:
            pass
        if self.lidar_stats:
            print("LiDAR update summary:", dict(sorted(self.lidar_stats.items())))


def main():
    parser = argparse.ArgumentParser(description="ESKF with LiDAR scan matching (live streams).")
    parser.add_argument("--print", dest="print_stream", metavar="STREAM",
                        choices=list(STREAM_PORTS.keys()), default=None)
    parser.add_argument("--output-csv", default="eskf_lidar_results.csv")
    parser.add_argument("--output-plot", default="eskf_lidar_trajectory.png")
    parser.add_argument("--lidar-log", default="lidar_updates.csv")
    parser.add_argument("--no-lidar", action="store_true")
    args = parser.parse_args()

    eskf = LidarErrorStateKalmanFilter(output_csv=args.output_csv,
                                       lidar_log_csv=args.lidar_log,
                                       use_lidar=not args.no_lidar)
    readers = _build_readers(args.print_stream, eskf)
    for r in readers:
        r.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Shutting down ESKF+LiDAR...")
        for r in readers:
            r.stop()
        eskf.finish(plot_path=args.output_plot)


if __name__ == "__main__":
    main()