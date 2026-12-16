"""
Northeastern University
EECE 5550 - Mobile Robotics

run_offline.py

Run the ESKF (with or without LiDAR) directly from the NCLT files,
without data_stream.py or sockets. Records from all sensors are merged
by utime and passed to the same filter methods the live readers call
(update_imu, update_imu_euler, update_odometry, update_velodyne_sync),
so the filter code is unchanged. A full session takes minutes instead
of the length of the recording.

Usage:
    python run_offline.py                          # ESKF + LiDAR
    python run_offline.py --no-lidar               # ESKF only
    python run_offline.py --max-seconds 300        # quick test on first 5 min
"""

import argparse
import heapq
import os
import time
from pathlib import Path

import numpy as np

from ekf import (
    VelodyneSyncScan, _decode_imu, _decode_imu_euler, _decode_odometry,
)
from eskf_lidar import LidarErrorStateKalmanFilter

DATASET_DIR = "nclt_dataset"
SESSION = "2012-09-28"

VEL_DTYPE = np.dtype([("x", "<u2"), ("y", "<u2"), ("z", "<u2"),
                      ("i", "u1"), ("l", "i1")])
SCALE, BIAS = 0.005, -100.0


def read_csv_records(path, decode_fn):
    """Read a sensor CSV into a list of decoded records (skips a header if present)."""
    records = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            delim = "\t" if "\t" in line else ","
            try:
                records.append(decode_fn(line.split(delim)))
            except (ValueError, IndexError):
                continue          # header or malformed row
    return records


def read_vel_sync_scan(path: Path) -> VelodyneSyncScan:
    raw = np.fromfile(path, dtype=VEL_DTYPE)
    pts = np.column_stack([
        raw["x"] * SCALE + BIAS,
        raw["y"] * SCALE + BIAS,
        raw["z"] * SCALE + BIAS,
        raw["i"].astype(float),
        raw["l"].astype(float),
    ])
    return VelodyneSyncScan(utime=int(path.stem), num_pts=len(raw), points=pts)


def build_events(odom, imu, euler, scan_files):
    """Yield (utime, kind, payload) in time order.

    At equal utime, IMU records come before odometry so the buffered IMU
    sample is used on that odometry step, as in the live system.
    """
    order = {"imu": 0, "imu_euler": 1, "velodyne_sync": 2, "odometry": 3}
    streams = [
        ((r.utime, order["odometry"], "odometry", r) for r in odom),
        ((r.utime, order["imu"], "imu", r) for r in imu),
        ((r.utime, order["imu_euler"], "imu_euler", r) for r in euler),
        ((int(p.stem), order["velodyne_sync"], "velodyne_sync", p) for p in scan_files),
    ]
    for ut, _, kind, payload in heapq.merge(*streams, key=lambda e: (e[0], e[1])):
        yield ut, kind, payload


def run(filt, odom, imu, euler, scan_files, max_seconds=None, feed=None, verbose=True):
    """Feed all events to `filt`.

    `feed(kind, record)` may be passed to intercept records (used later for
    fault injection and ablation). It returns the record to deliver, or
    None to drop it. Scans are passed as file paths and only decoded if
    the filter wants them.
    """
    t0_wall = time.time()
    t_start = None
    n_odom = 0
    for ut, kind, payload in build_events(odom, imu, euler, scan_files):
        if t_start is None:
            t_start = ut
        if max_seconds is not None and ut - t_start > max_seconds * 1e6:
            break

        if kind == "velodyne_sync":
            if not filt.wants_scan(ut):
                continue
            payload = read_vel_sync_scan(payload)

        if feed is not None:
            payload = feed(kind, payload)
            if payload is None:
                continue

        if kind == "odometry":
            filt.update_odometry(payload)
            n_odom += 1
            if verbose and n_odom % 20000 == 0:
                print(f"  t={(ut - t_start) / 1e6:8.1f}s  "
                      f"({time.time() - t0_wall:.0f}s wall)")
        elif kind == "imu":
            filt.update_imu(payload)
        elif kind == "imu_euler":
            filt.update_imu_euler(payload)
        elif kind == "velodyne_sync":
            filt.update_velodyne_sync(payload)

    if verbose:
        print(f"Done: {n_odom:,} odometry steps in {time.time() - t0_wall:.1f}s wall time")


def load_session(dataset_dir=DATASET_DIR, session=SESSION):
    sen = Path(dataset_dir) / "sensor_data" / session
    vel = Path(dataset_dir) / "velodyne_data" / session / "velodyne_sync"
    print("Loading sensor CSVs...")
    odom = read_csv_records(sen / "odometry_mu_100hz.csv", _decode_odometry)
    imu = read_csv_records(sen / "ms25.csv", _decode_imu)
    euler = read_csv_records(sen / "ms25_euler.csv", _decode_imu_euler)
    scan_files = sorted(vel.glob("*.bin"), key=lambda p: int(p.stem)) if vel.is_dir() else []
    print(f"  odometry {len(odom):,} | imu {len(imu):,} | euler {len(euler):,} | "
          f"velodyne_sync scans {len(scan_files):,}")
    if not scan_files:
        print(f"  WARNING: no scans found in {vel}")
    return odom, imu, euler, scan_files


def main():
    ap = argparse.ArgumentParser(description="Offline ESKF / ESKF+LiDAR runner.")
    ap.add_argument("--dataset-dir", default=DATASET_DIR)
    ap.add_argument("--session", default=SESSION)
    ap.add_argument("--no-lidar", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--output-csv", default=None)
    ap.add_argument("--output-plot", default=None)
    ap.add_argument("--lidar-log", default="lidar_updates.csv")
    args = ap.parse_args()

    tag = "eskf" if args.no_lidar else "eskf_lidar"
    out_csv = args.output_csv or f"{tag}_offline_results.csv"
    out_png = args.output_plot or f"{tag}_offline_trajectory.png"

    odom, imu, euler, scans = load_session(args.dataset_dir, args.session)
    filt = LidarErrorStateKalmanFilter(output_csv=out_csv,
                                       lidar_log_csv=args.lidar_log,
                                       use_lidar=not args.no_lidar)
    run(filt, odom, imu, euler, scans, max_seconds=args.max_seconds)
    filt.finish(plot_path=out_png)
    print(f"Results: {os.path.abspath(out_csv)}")


if __name__ == "__main__":
    main()