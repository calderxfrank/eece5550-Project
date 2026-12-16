"""
Northeastern University
EECE 5550 - Mobile Robotics

level3.py

Level 3 robustness study for the ESKF + LiDAR filter:
    1. Sensor fault and degradation analysis (noise, bias, dropout injected
       into one sensor at a time during a fault window).
    2. Sensor ablation (filter run with sensors removed).

Faults are injected by intercepting records in run_offline.run() before
they reach the filter, so eskf.py / eskf_lidar.py are not modified.

Alignment: every run is aligned to ground truth with a least-squares
SE(2) fit over the pre-fault interval only, then that same alignment is
used for the rest of the run. This way the fit cannot hide the fault.

Outputs (all in level3_results/):
    fault_results.csv       one row per fault condition
    ablation_results.csv    one row per sensor combination
    fault_error_over_time.png
    fault_summary.png
    ablation_summary.png

Usage:
    python level3.py                       # both studies, first 900 s
    python level3.py --only faults
    python level3.py --only ablation
    python level3.py --severity 2          # double every fault magnitude
"""

import os
os.environ.setdefault("MPLBACKEND", "Agg")   # worker processes must not open windows

import argparse
import math
import multiprocessing as mp
import tempfile
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from compare_ekf_and_baslines import (
    GROUND_TRUTH_FILE, calculate_rpe, interpolate_angle, load_ground_truth, wrap_angle,
)

# ------------------------------------------------------------------
# Experiment definitions
# ------------------------------------------------------------------
# Each fault: sensor group, kind, parameters. Magnitudes are multiplied by
# --severity (dropouts are not scaled). "window" overrides the default
# fault window as (start offset, duration) in seconds, relative to
# --fault-start.

FAULTS = {
    # Wheel odometry
    "odom_noise":          dict(group="Wheel odometry", stream="odometry", kind="noise",
                                ds_sigma=0.005, dh_sigma=0.0005),   # m and rad per 100 Hz step
    "odom_scale_bias":     dict(group="Wheel odometry", stream="odometry", kind="scale", scale=0.10),
    "odom_heading_drift":  dict(group="Wheel odometry", stream="odometry", kind="heading_drift",
                                rate=math.radians(0.05)),           # rad/s
    "odom_dropout_10s":    dict(group="Wheel odometry", stream="odometry", kind="dropout",
                                window=(0.0, 10.0)),
    # IMU (ms25: gyro + accelerometer share one stream)
    "gyro_bias":           dict(group="IMU", stream="imu", kind="gyro_bias", bias=0.02),      # rad/s
    "gyro_noise":          dict(group="IMU", stream="imu", kind="gyro_noise", sigma=0.05),    # rad/s
    "accel_bias":          dict(group="IMU", stream="imu", kind="accel_bias", bias=0.5),      # m/s^2
    "accel_noise":         dict(group="IMU", stream="imu", kind="accel_noise", sigma=1.0),    # m/s^2
    "imu_dropout":         dict(group="IMU", stream="imu", kind="dropout"),
    # IMU Euler yaw
    "euler_yaw_bias":      dict(group="IMU Euler yaw", stream="imu_euler", kind="yaw_bias",
                                bias=math.radians(10.0)),
    "euler_yaw_noise":     dict(group="IMU Euler yaw", stream="imu_euler", kind="yaw_noise",
                                sigma=math.radians(10.0)),
    "euler_dropout":       dict(group="IMU Euler yaw", stream="imu_euler", kind="dropout"),
    # LiDAR
    "lidar_noise":         dict(group="LiDAR", stream="velodyne_sync", kind="point_noise", sigma=0.15),  # m
    "lidar_dropout":       dict(group="LiDAR", stream="velodyne_sync", kind="dropout"),
}

# Ablation: which inputs the filter receives. Odometry is always required
# because both filters propagate from it.
ABLATIONS = {
    "full (odom+gyro+accel+euler+lidar)": dict(lidar=True,  imu=True,  accel=True,  euler=True),
    "no lidar":                           dict(lidar=False, imu=True,  accel=True,  euler=True),
    "no euler yaw":                       dict(lidar=True,  imu=True,  accel=True,  euler=False),
    "no accelerometer":                   dict(lidar=True,  imu=True,  accel=False, euler=True),
    "no IMU (gyro+accel)":                dict(lidar=True,  imu=False, accel=False, euler=True),
    "odom + lidar only":                  dict(lidar=True,  imu=False, accel=False, euler=False),
    "odom only":                          dict(lidar=False, imu=False, accel=False, euler=False),
}


# ------------------------------------------------------------------
# Fault injection
# ------------------------------------------------------------------

class FaultInjector:
    """Callable used as run_offline.run(feed=...). Returns the record to deliver or None."""

    def __init__(self, fault, t0_utime, start_s, end_s, severity, seed):
        self.f = fault
        self.t0 = t0_utime
        self.start = t0_utime + start_s * 1e6
        self.end = t0_utime + end_s * 1e6
        self.sev = severity
        self.rng = np.random.default_rng(seed)
        # Odometry corruption state: corrupted pose = true pose with an error
        # that only grows inside the window and is kept afterwards (as real
        # odometry error would be).
        self._prev = None        # previous true odometry record
        self._c = None           # corrupted [x, y, heading]
        self._eh = 0.0           # accumulated heading error

    def _active(self, utime):
        return self.start <= utime < self.end

    def __call__(self, kind, rec):
        f = self.f
        if kind != f["stream"]:
            return rec
        if f["kind"] == "dropout":
            return None if self._active(rec.utime) else rec
        if kind == "odometry":
            return self._odom(rec)
        if not self._active(rec.utime):
            return rec

        s, k = self.sev, f["kind"]
        if k == "gyro_bias":
            b = f["bias"] * s
            return replace(rec, p=rec.p + b, q=rec.q + b, r=rec.r + b)
        if k == "gyro_noise":
            n = self.rng.normal(0, f["sigma"] * s, 3)
            return replace(rec, p=rec.p + n[0], q=rec.q + n[1], r=rec.r + n[2])
        if k == "accel_bias":
            return replace(rec, ax=rec.ax + f["bias"] * s)
        if k == "accel_noise":
            n = self.rng.normal(0, f["sigma"] * s, 3)
            return replace(rec, ax=rec.ax + n[0], ay=rec.ay + n[1], az=rec.az + n[2])
        if k == "yaw_bias":
            return replace(rec, heading=wrap_angle(rec.heading + f["bias"] * s))
        if k == "yaw_noise":
            return replace(rec, heading=wrap_angle(rec.heading + self.rng.normal(0, f["sigma"] * s)))
        if k == "point_noise":
            pts = np.array(rec.points, dtype=float, copy=True)
            pts[:, :3] += self.rng.normal(0, f["sigma"] * s, (len(pts), 3))
            return replace(rec, points=pts)
        raise ValueError(f"unknown fault kind {k}")

    def _odom(self, rec):
        if self._prev is None:
            self._prev = rec
            self._c = np.array([rec.x, rec.y, rec.heading], dtype=float)
            return rec

        p = self._prev
        self._prev = rec
        dx, dy = rec.x - p.x, rec.y - p.y
        dt = (rec.utime - p.utime) / 1e6
        dh_true = wrap_angle(rec.heading - p.heading)
        active = self._active(rec.utime)
        s, k = self.sev, self.f["kind"]

        scale = 1.0
        if active and k == "scale":
            scale += self.f["scale"] * s
        if active and k == "heading_drift" and dt > 0:
            self._eh += self.f["rate"] * s * dt
        if active and k == "noise":
            self._eh += self.rng.normal(0, self.f["dh_sigma"] * s)

        # Rotate the true increment by the accumulated heading error and scale it.
        c, sn = math.cos(self._eh), math.sin(self._eh)
        ix = scale * (c * dx - sn * dy)
        iy = scale * (sn * dx + c * dy)
        if active and k == "noise":
            h = self._c[2]
            ds = self.rng.normal(0, self.f["ds_sigma"] * s)
            ix += ds * math.cos(h)
            iy += ds * math.sin(h)

        self._c[0] += ix
        self._c[1] += iy
        self._c[2] = wrap_angle(rec.heading + self._eh)
        return replace(rec, x=self._c[0], y=self._c[1], heading=self._c[2])


class AblationFilter:
    """Feed callable that removes inputs for the ablation study."""

    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, kind, rec):
        if kind == "imu":
            if not self.cfg["imu"]:
                return None
            if not self.cfg["accel"]:
                # Non-finite acceleration makes eskf.py skip the accelerometer
                # update while still using the gyro for propagation.
                return replace(rec, ax=float("nan"), ay=float("nan"), az=float("nan"))
        if kind == "imu_euler" and not self.cfg["euler"]:
            return None
        return rec


# ------------------------------------------------------------------
# Worker
# ------------------------------------------------------------------

_DATA = None


def _init_worker(dataset_dir):
    global _DATA
    from run_offline import load_session
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        _DATA = load_session(dataset_dir)


def _first_utime(data):
    odom, imu, euler, scans = data
    firsts = [lst[0].utime for lst in (odom, imu, euler) if lst]
    if scans:
        firsts.append(int(scans[0].stem))
    return min(firsts)


def run_one(job):
    """Run one configuration. Returns (name, utime, x, y, yaw, lidar_stats)."""
    import contextlib, io
    from eskf_lidar import LidarErrorStateKalmanFilter
    from run_offline import run

    name, study, cfg, args = job
    data = _DATA
    t0 = _first_utime(data)

    if study == "fault":
        use_lidar = True
        if cfg is None:
            feed = None
        else:
            ws, wd = cfg.get("window", (0.0, args["fault_duration"]))
            start = args["fault_start"] + ws
            feed = FaultInjector(cfg, t0, start, start + wd, args["severity"],
                                 seed=zlib.crc32(name.encode()))
    else:
        use_lidar = cfg["lidar"]
        feed = AblationFilter(cfg)

    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        out = os.path.join(tmp, "r.csv")
        f = LidarErrorStateKalmanFilter(output_csv=out,
                                        lidar_log_csv=os.path.join(tmp, "l.csv"),
                                        use_lidar=use_lidar)
        run(f, *data, max_seconds=args["max_seconds"], feed=feed, verbose=False)
        f.finish(plot_path=os.path.join(tmp, "p.png"))
        d = pd.read_csv(out)
    return (name, d["utime"].to_numpy(), d["eskf_x"].to_numpy(),
            d["eskf_y"].to_numpy(), d["yaw"].to_numpy(), dict(f.lidar_stats))


# ------------------------------------------------------------------
# Evaluation
# ------------------------------------------------------------------

def fit_se2(x, y, gx, gy):
    P = np.column_stack([x, y]); Q = np.column_stack([gx, gy])
    mp_, mq = P.mean(axis=0), Q.mean(axis=0)
    U, _, Vt = np.linalg.svd((P - mp_).T @ (Q - mq))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[1, :] *= -1
        R = Vt.T @ U.T
    return R, mq - R @ mp_


def evaluate(utime, x, y, yaw, gt, t0_utime, align_end_s):
    t = utime / 1e6
    keep = (t >= gt["time"].min()) & (t <= gt["time"].max())
    t, x, y, yaw = t[keep], x[keep], y[keep], yaw[keep]
    gx = np.interp(t, gt["time"], gt["gt_x"])
    gy = np.interp(t, gt["time"], gt["gt_y"])
    gyaw = interpolate_angle(gt["time"].to_numpy(), gt["gt_yaw"].to_numpy(), t)
    rel = t - t0_utime / 1e6

    m = rel < align_end_s
    R, tr = fit_se2(x[m], y[m], gx[m], gy[m])
    A = np.column_stack([x, y]) @ R.T + tr
    ax, ay = A[:, 0], A[:, 1]
    ayaw = wrap_angle(yaw + math.atan2(R[1, 0], R[0, 0]))

    e = np.hypot(ax - gx, ay - gy)
    yaw_e = np.degrees(np.abs(wrap_angle(ayaw - gyaw)))
    rpe_t, _ = calculate_rpe(rel, ax, ay, ayaw, gx, gy, gyaw, interval_s=1.0)
    gt_dist = np.sum(np.hypot(np.diff(gx), np.diff(gy)))
    return dict(rel=rel, e=e, yaw_e=yaw_e, rpe=np.sqrt(np.mean(rpe_t ** 2)),
                gt_dist=gt_dist)


def rmse(v):
    return float(np.sqrt(np.mean(v ** 2))) if len(v) else float("nan")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Level 3 fault and ablation study.")
    ap.add_argument("--dataset-dir", default="nclt_dataset")
    ap.add_argument("--gt", default=str(GROUND_TRUTH_FILE))
    ap.add_argument("--max-seconds", type=float, default=900.0)
    ap.add_argument("--fault-start", type=float, default=300.0)
    ap.add_argument("--fault-duration", type=float, default=120.0)
    ap.add_argument("--severity", type=float, default=1.0)
    ap.add_argument("--only", choices=["faults", "ablation"], default=None)
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out-dir", default="level3_results")
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(exist_ok=True)
    shared = dict(max_seconds=a.max_seconds, fault_start=a.fault_start,
                  fault_duration=a.fault_duration, severity=a.severity)

    jobs = []
    if a.only in (None, "faults"):
        jobs.append(("baseline (no fault)", "fault", None, shared))
        jobs += [(n, "fault", c, shared) for n, c in FAULTS.items()]
    if a.only in (None, "ablation"):
        jobs += [(n, "ablation", c, shared) for n, c in ABLATIONS.items()]

    print(f"Running {len(jobs)} configurations on {a.workers} worker(s), "
          f"first {a.max_seconds:.0f} s of the session...")
    from run_offline import load_session
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        t0 = _first_utime(load_session(a.dataset_dir))
    gt = load_ground_truth(Path(a.gt))

    results = {}
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, initializer=_init_worker, initargs=(a.dataset_dir,)) as pool:
        for i, (name, ut, x, y, yaw, stats) in enumerate(pool.imap_unordered(run_one, jobs), 1):
            results[name] = (ut, x, y, yaw, stats)
            print(f"  [{i}/{len(jobs)}] {name}")

    ev = {n: evaluate(*r[:4], gt, t0, a.fault_start) for n, r in results.items()}

    def lidar_rate(stats):
        tried = sum(v for k, v in stats.items() if k not in ("keyframe_init", "no_pose"))
        return f"{stats.get('accepted', 0)}/{tried}" if tried else "off"

    # ---------------- Fault table ----------------
    if a.only in (None, "faults"):
        base = ev["baseline (no fault)"]
        rows = []
        for name in ["baseline (no fault)"] + list(FAULTS):
            cfg = FAULTS.get(name, {})
            ws, wd = cfg.get("window", (0.0, a.fault_duration))
            s, e_ = a.fault_start + ws, a.fault_start + ws + wd
            r = ev[name]
            during = (r["rel"] >= s) & (r["rel"] < e_)
            after = r["rel"] >= e_
            bd = (base["rel"] >= s) & (base["rel"] < e_)
            ba = base["rel"] >= e_
            rows.append({
                "condition": name,
                "sensor": cfg.get("group", "-"),
                "window (s)": f"{s:.0f}-{e_:.0f}",
                "ATE RMSE before (m)": rmse(r["e"][r["rel"] < a.fault_start]),
                "ATE RMSE during (m)": rmse(r["e"][during]),
                "ATE RMSE after (m)": rmse(r["e"][after]),
                "during / baseline": rmse(r["e"][during]) / rmse(base["e"][bd]),
                "after / baseline": rmse(r["e"][after]) / rmse(base["e"][ba]),
                "final err (m)": float(r["e"][-1]),
                "drift (%)": 100 * float(r["e"][-1]) / r["gt_dist"],
                "yaw RMSE (deg)": rmse(r["yaw_e"]),
                "RPE trans (m)": r["rpe"],
                "LiDAR accepted": lidar_rate(results[name][4]),
            })
        ft = pd.DataFrame(rows)
        ft.to_csv(out_dir / "fault_results.csv", index=False)
        print("\nFAULT STUDY (fault window shown per row)\n")
        print(ft.drop(columns=["ATE RMSE before (m)"]).to_string(
            index=False, float_format=lambda v: f"{v:.3f}"))
        if ft["ATE RMSE during (m)"].isna().any():
            print("\nNaN 'during' = the filter produced no estimates in that window "
                  "(it only outputs on odometry steps).")

        # Error over time, one panel per sensor group.
        groups = list(dict.fromkeys(c["group"] for c in FAULTS.values()))
        fig, axes = plt.subplots(len(groups), 1, figsize=(11, 3.0 * len(groups)), sharex=True)
        for ax, g in zip(np.atleast_1d(axes), groups):
            step = max(1, len(base["rel"]) // 4000)
            ax.plot(base["rel"][::step], base["e"][::step], color="0.4", lw=1.6,
                    label="baseline (no fault)")
            for name, cfg in FAULTS.items():
                if cfg["group"] != g:
                    continue
                r = ev[name]
                ax.plot(r["rel"][::step], r["e"][::step], lw=1.0, label=name)
            ax.axvspan(a.fault_start, a.fault_start + a.fault_duration, color="red", alpha=0.08,
                       label="fault window")
            ax.set_title(g, fontsize=10, loc="left")
            ax.set_ylabel("position error (m)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7, loc="upper left")
        np.atleast_1d(axes)[-1].set_xlabel("time since start (s)")
        fig.suptitle(f"Position error under injected faults (severity x{a.severity:g})")
        fig.tight_layout()
        fig.savefig(out_dir / "fault_error_over_time.png", dpi=200)
        plt.close(fig)

        # Summary bars: during / after RMSE per fault.
        fr = ft.iloc[1:]
        xs = np.arange(len(fr))
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(xs - 0.2, fr["ATE RMSE during (m)"], 0.4, label="during fault")
        ax.bar(xs + 0.2, fr["ATE RMSE after (m)"], 0.4, label="after fault")
        ax.axhline(ft.iloc[0]["ATE RMSE during (m)"], color="0.3", ls="--", lw=1,
                   label="baseline, same window")
        ax.set_xticks(xs)
        ax.set_xticklabels(fr["condition"], rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("ATE RMSE (m)")
        ax.set_title("ESKF+LiDAR error during and after each fault")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fault_summary.png", dpi=200)
        plt.close(fig)

    # ---------------- Ablation table ----------------
    if a.only in (None, "ablation"):
        rows = []
        for name, cfg in ABLATIONS.items():
            r = ev[name]
            rows.append({
                "configuration": name,
                "ATE RMSE (m)": rmse(r["e"]),
                "final err (m)": float(r["e"][-1]),
                "drift (%)": 100 * float(r["e"][-1]) / r["gt_dist"],
                "yaw RMSE (deg)": rmse(r["yaw_e"]),
                "RPE trans (m)": r["rpe"],
                "LiDAR accepted": lidar_rate(results[name][4]),
            })
        at = pd.DataFrame(rows)
        full = at.iloc[0]["ATE RMSE (m)"]
        at.insert(2, "ATE vs full (%)", 100 * (at["ATE RMSE (m)"] / full - 1))
        at.to_csv(out_dir / "ablation_results.csv", index=False)
        print("\nABLATION STUDY\n")
        print(at.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        ys = np.arange(len(at))[::-1]
        axes[0].barh(ys, at["ATE RMSE (m)"])
        axes[0].set_xlabel("ATE RMSE (m)")
        axes[1].barh(ys, at["yaw RMSE (deg)"], color="tab:orange")
        axes[1].set_xlabel("yaw RMSE (deg)")
        for ax in axes:
            ax.set_yticks(ys)
            ax.set_yticklabels(at["configuration"], fontsize=8)
            ax.grid(True, axis="x", alpha=0.3)
        axes[1].set_yticklabels([])
        fig.suptitle("Sensor ablation (ESKF)")
        fig.tight_layout()
        fig.savefig(out_dir / "ablation_summary.png", dpi=200)
        plt.close(fig)

    print(f"\nSaved results to {out_dir.resolve()}")


if __name__ == "__main__":
    main()