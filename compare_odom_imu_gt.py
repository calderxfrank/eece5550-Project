"""
compare_odom_imu_gt.py

Compare raw wheel odometry and an IMU-heading trajectory against
NCLT ground truth.

Dataset:
    NCLT session 2012-09-28

Expected input files (adjust paths via CLI flags if stored elsewhere):
    nclt_dataset/odometry/odometry_mu_100hz.csv   (utime, x, y, z, r, p, h)
    nclt_dataset/imu/ms25_euler.csv                (utime, r, p, h)
    nclt_dataset/ground_truth/groundtruth_2012-09-28.csv

Outputs:
    odom_imu_gt_results/
        evaluation_metrics.csv
        aligned_trajectories.csv
        rpe_results.csv
        trajectory_comparison.png
        position_error.png
        yaw_error.png
        rpe_error.png
        rpe_rotation_error.png
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ODOM_FILE = BASE_DIR / "nclt_dataset" / "2012-09-28" / "odometry_mu_100hz.csv"
DEFAULT_IMU_EULER_FILE = BASE_DIR / "nclt_dataset" / "2012-09-28" / "ms25_euler.csv"
DEFAULT_GT_FILE = BASE_DIR / "nclt_dataset" / "ground_truth" / "groundtruth_2012-09-28.csv"
DEFAULT_OUTPUT_DIR = BASE_DIR / "odom_imu_gt_results"


# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------
def wrap_angle(angle):
    """Wrap angles to [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def load_odometry(filename: Path) -> pd.DataFrame:
    """Load NCLT odometry_mu_100hz.csv (utime, x, y, z, roll, pitch, heading)."""
    if not filename.exists():
        raise FileNotFoundError(f"Odometry file was not found: {filename}")

    columns = ["utime", "odom_x", "odom_y", "odom_z", "odom_roll", "odom_pitch", "odom_yaw"]
    df = pd.read_csv(filename, header=None, names=columns, usecols=range(7), skipinitialspace=True)

    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=columns)
    if df.empty:
        raise ValueError("Odometry file contains no valid records.")

    df["utime"] = df["utime"].astype(np.int64)
    return df.sort_values("utime").drop_duplicates(subset="utime", keep="last").reset_index(drop=True)


def load_imu_euler(filename: Path) -> pd.DataFrame:
    """Load NCLT ms25_euler.csv (utime, roll, pitch, heading)."""
    if not filename.exists():
        raise FileNotFoundError(f"IMU Euler file was not found: {filename}")

    columns = ["utime", "imu_roll", "imu_pitch", "imu_yaw"]
    df = pd.read_csv(filename, header=None, names=columns, usecols=range(4), skipinitialspace=True)

    for col in columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=columns)
    if df.empty:
        raise ValueError("IMU Euler file contains no valid records.")

    df["utime"] = df["utime"].astype(np.int64)
    return df.sort_values("utime").drop_duplicates(subset="utime", keep="last").reset_index(drop=True)


def load_ground_truth(filename: Path) -> pd.DataFrame:
    """Load NCLT ground truth CSV (utime, x, y, z, roll, pitch, yaw)."""
    if not filename.exists():
        raise FileNotFoundError(f"Ground-truth file was not found: {filename}")

    columns = ["utime", "gt_x", "gt_y", "gt_z", "gt_roll", "gt_pitch", "gt_yaw"]
    gt = pd.read_csv(filename, header=None, names=columns, usecols=range(7), skipinitialspace=True)

    for col in columns:
        gt[col] = pd.to_numeric(gt[col], errors="coerce")

    gt = gt.replace([np.inf, -np.inf], np.nan).dropna(subset=columns)
    if gt.empty:
        raise ValueError("Ground-truth file contains no valid records.")

    gt["utime"] = gt["utime"].astype(np.int64)
    return gt.sort_values("utime").drop_duplicates(subset="utime", keep="last").reset_index(drop=True)

# ------------------------------------------------------------
# Timestamp interpolation & planar integration
# ------------------------------------------------------------
def relative_seconds(source_times, reference_time):
    """Convert microsecond timestamps to relative seconds."""
    return (np.asarray(source_times, dtype=np.int64) - int(reference_time)) / 1_000_000.0

def interpolate_column(source_times, source_values, target_times):
    """Linearly interpolate a scalar column."""
    source_times = np.asarray(source_times, dtype=np.int64)
    source_values = np.asarray(source_values, dtype=float)
    target_times = np.asarray(target_times, dtype=np.int64)

    ref_t = int(source_times[0])
    src_s = relative_seconds(source_times, ref_t)
    tgt_s = relative_seconds(target_times, ref_t)
    return np.interp(tgt_s, src_s, source_values)

def interpolate_angle(source_times, source_angles, target_times):
    """Interpolate an angle without crossing +/- pi discontinuities."""
    unwrapped = np.unwrap(np.asarray(source_angles, dtype=float))
    interpolated = interpolate_column(source_times, unwrapped, target_times)
    return wrap_angle(interpolated)

def integrate_imu_with_odom_speed(
    utime: np.ndarray,
    odom_x: np.ndarray,
    odom_y: np.ndarray,
    imu_yaw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Integrate a 2D trajectory using IMU yaw and odometry step speed.
    Isolates heading differences from accelerometer double-integration drift.
    """
    n = len(utime)
    imu_x = np.zeros(n, dtype=float)
    imu_y = np.zeros(n, dtype=float)

    for i in range(1, n):
        dt = (int(utime[i]) - int(utime[i - 1])) / 1_000_000.0
        if dt > 0:
            dist = np.hypot(odom_x[i] - odom_x[i - 1], odom_y[i] - odom_y[i - 1])
            speed = dist / dt
            yaw_step = 0.5 * (imu_yaw[i - 1] + imu_yaw[i])
            imu_x[i] = imu_x[i - 1] + speed * np.cos(yaw_step) * dt
            imu_y[i] = imu_y[i - 1] + speed * np.sin(yaw_step) * dt
        else:
            imu_x[i] = imu_x[i - 1]
            imu_y[i] = imu_y[i - 1]

    return imu_x, imu_y

# ------------------------------------------------------------
# Coordinate-frame alignment & metrics
# ------------------------------------------------------------
def align_to_ground_truth(x, y, yaw, gt_x, gt_y, gt_yaw):
    """Align a trajectory using its initial position and heading only."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    yaw = np.asarray(yaw, dtype=float)

    delta_yaw = wrap_angle(gt_yaw[0] - yaw[0])
    cos_a = np.cos(delta_yaw)
    sin_a = np.sin(delta_yaw)
    rel_x = x - x[0]
    rel_y = y - y[0]

    aligned_x = gt_x[0] + cos_a * rel_x - sin_a * rel_y
    aligned_y = gt_y[0] + sin_a * rel_x + cos_a * rel_y
    aligned_yaw = wrap_angle(yaw + delta_yaw)
    return aligned_x, aligned_y, aligned_yaw

def calculate_path_length(x, y):
    """Calculate total 2D distance traveled along a trajectory."""
    dx = np.diff(x)
    dy = np.diff(y)
    return float(np.sum(np.hypot(dx, dy)))

def calculate_ate(est_x, est_y, gt_x, gt_y):
    """Calculate translational Absolute Trajectory Error at each sample."""
    return np.hypot(est_x - gt_x, est_y - gt_y)

def calculate_rpe(time_s, est_x, est_y, est_yaw, gt_x, gt_y, gt_yaw, interval_s=1.0):
    """Calculate full SE(2) Relative Pose Error (RPE) over interval_s."""
    time_s = np.asarray(time_s, dtype=float)
    est_x = np.asarray(est_x, dtype=float)
    est_y = np.asarray(est_y, dtype=float)
    est_yaw = np.asarray(est_yaw, dtype=float)
    gt_x = np.asarray(gt_x, dtype=float)
    gt_y = np.asarray(gt_y, dtype=float)
    gt_yaw = np.asarray(gt_yaw, dtype=float)

    def interpolate_yaw(times, yaw, query_times):
        unwrapped = np.unwrap(yaw)
        interpolated = np.interp(query_times, times, unwrapped)
        return np.arctan2(np.sin(interpolated), np.cos(interpolated))

    def pose_to_se2(x, y, yaw):
        c = np.cos(yaw)
        s = np.sin(yaw)
        return np.array([
            [c, -s, x],
            [s,  c, y],
            [0.0, 0.0, 1.0],
        ])

    start_mask = time_s + interval_s <= time_s[-1]
    start_indices = np.where(start_mask)[0]
    if len(start_indices) == 0:
        raise ValueError(f"Trajectory is too short for an RPE interval of {interval_s} seconds.")

    rpe_time_s = time_s[start_indices]
    end_times = rpe_time_s + interval_s

    est_x_end = np.interp(end_times, time_s, est_x)
    est_y_end = np.interp(end_times, time_s, est_y)
    est_yaw_end = interpolate_yaw(time_s, est_yaw, end_times)

    gt_x_end = np.interp(end_times, time_s, gt_x)
    gt_y_end = np.interp(end_times, time_s, gt_y)
    gt_yaw_end = interpolate_yaw(time_s, gt_yaw, end_times)

    translation_errors = []
    rotation_errors_deg = []

    for k, i in enumerate(start_indices):
        T_est_start = pose_to_se2(est_x[i], est_y[i], est_yaw[i])
        T_est_end = pose_to_se2(est_x_end[k], est_y_end[k], est_yaw_end[k])
        T_gt_start = pose_to_se2(gt_x[i], gt_y[i], gt_yaw[i])
        T_gt_end = pose_to_se2(gt_x_end[k], gt_y_end[k], gt_yaw_end[k])

        T_est_rel = np.linalg.inv(T_est_start) @ T_est_end
        T_gt_rel = np.linalg.inv(T_gt_start) @ T_gt_end
        E = np.linalg.inv(T_gt_rel) @ T_est_rel

        translation_errors.append(np.hypot(E[0, 2], E[1, 2]))
        rotation_errors_deg.append(abs(np.degrees(np.arctan2(E[1, 0], E[0, 0]))))

    return rpe_time_s, np.asarray(translation_errors), np.asarray(rotation_errors_deg)


def calculate_metrics(name, est_x, est_y, est_yaw, gt_x, gt_y, gt_yaw, times, rpe_interval_seconds):
    """Calculate evaluation metrics for one aligned trajectory."""
    ate = calculate_ate(est_x, est_y, gt_x, gt_y)
    yaw_error = wrap_angle(est_yaw - gt_yaw)
    path_length = calculate_path_length(est_x, est_y)
    final_position_error = float(ate[-1])

    if path_length > 1e-9:
        final_drift_rate = (final_position_error / path_length) * 100.0
        rmse_drift_rate = (np.sqrt(np.mean(ate**2)) / path_length) * 100.0
    else:
        final_drift_rate = np.nan
        rmse_drift_rate = np.nan

    _, rpe_translation, rpe_rotation = calculate_rpe(
        times, est_x, est_y, est_yaw, gt_x, gt_y, gt_yaw, rpe_interval_seconds
    )

    return {
        "Trajectory": name,
        "Distance Traveled (m)": path_length,
        "ATE RMSE (m)": float(np.sqrt(np.mean(ate**2))),
        "ATE MAE (m)": float(np.mean(ate)),
        "ATE Median (m)": float(np.median(ate)),
        "ATE Max (m)": float(np.max(ate)),
        "Final Position Error (m)": final_position_error,
        "Final Drift Rate (%)": final_drift_rate,
        "RMSE Drift Rate (%)": rmse_drift_rate,
        "Yaw RMSE (deg)": float(np.degrees(np.sqrt(np.mean(yaw_error**2)))),
        "Yaw MAE (deg)": float(np.degrees(np.mean(np.abs(yaw_error)))),
        "Final Yaw Error (deg)": float(abs(np.degrees(yaw_error[-1]))),
        "RPE Translation RMSE (m)": float(np.sqrt(np.mean(rpe_translation**2))),
        "RPE Translation MAE (m)": float(np.mean(rpe_translation)),
        "RPE Yaw RMSE (deg)": float(np.sqrt(np.mean(rpe_rotation**2))),
        "RPE Interval (s)": rpe_interval_seconds,
        "RPE Sample Count": len(rpe_translation),
    }


# ------------------------------------------------------------
# Plotting
# ------------------------------------------------------------
def plot_all(data: pd.DataFrame, rpe_data: dict, output_dir: Path, rpe_interval: float) -> None:
    # 1. Trajectory comparison
    plt.figure(figsize=(10, 8))
    plt.plot(data["gt_x"], data["gt_y"], label="Ground Truth", linewidth=2.5)
    plt.plot(data["odom_x_aligned"], data["odom_y_aligned"], label="Wheel Odometry", linewidth=1.3, alpha=0.85)
    plt.plot(data["imu_x_aligned"], data["imu_y_aligned"], label="IMU (Euler Yaw + Odom Speed)", linewidth=1.3, alpha=0.85)
    plt.scatter(data["gt_x"].iloc[0], data["gt_y"].iloc[0], marker="o", s=65, label="Initial Position", zorder=5)
    plt.xlabel("X Position (m)")
    plt.ylabel("Y Position (m)")
    plt.title("Odometry vs. IMU vs. Ground Truth")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "trajectory_comparison.png", dpi=300)
    plt.close()

    # 2. Position error over time
    plt.figure(figsize=(11, 5))
    plt.plot(data["time_s"], data["odom_position_error_m"], label="Wheel Odometry", linewidth=1.1)
    plt.plot(data["time_s"], data["imu_position_error_m"], label="IMU", linewidth=1.1)
    plt.xlabel("Time Since Start (s)")
    plt.ylabel("Position Error (m)")
    plt.title("Position Error Over Time")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "position_error.png", dpi=300)
    plt.close()

    # 3. Yaw error over time
    plt.figure(figsize=(11, 5))
    plt.plot(data["time_s"], data["odom_yaw_error_deg"], label="Wheel Odometry", linewidth=1.0)
    plt.plot(data["time_s"], data["imu_yaw_error_deg"], label="IMU", linewidth=1.0)
    plt.xlabel("Time Since Start (s)")
    plt.ylabel("Absolute Yaw Error (degrees)")
    plt.title("Yaw Error Over Time")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "yaw_error.png", dpi=300)
    plt.close()

    # 4. RPE translation error
    plt.figure(figsize=(11, 5))
    plt.plot(rpe_data["rpe_time_s"], rpe_data["odom_rpe_m"], label="Wheel Odometry", linewidth=1.0)
    plt.plot(rpe_data["rpe_time_s"], rpe_data["imu_rpe_m"], label="IMU", linewidth=1.0)
    plt.xlabel("Time Since Start (s)")
    plt.ylabel("Relative Translation Error (m)")
    plt.title(f"SE(2) RPE Translation Error ({rpe_interval:g}-Second Interval)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "rpe_error.png", dpi=300)
    plt.close()

    # 5. RPE rotation error
    plt.figure(figsize=(11, 5))
    plt.plot(rpe_data["rpe_time_s"], rpe_data["odom_rpe_yaw_deg"], label="Wheel Odometry", linewidth=1.0)
    plt.plot(rpe_data["rpe_time_s"], rpe_data["imu_rpe_yaw_deg"], label="IMU", linewidth=1.0)
    plt.xlabel("Time Since Start (s)")
    plt.ylabel("Relative Rotation Error (degrees)")
    plt.title(f"SE(2) RPE Rotation Error ({rpe_interval:g}-Second Interval)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "rpe_rotation_error.png", dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Compare odometry, IMU, and ground truth.")
    parser.add_argument("--odom", type=Path, default=DEFAULT_ODOM_FILE, help="Path to odometry CSV")
    parser.add_argument("--imu-euler", type=Path, default=DEFAULT_IMU_EULER_FILE, help="Path to ms25_euler.csv")
    parser.add_argument("--gt", type=Path, default=DEFAULT_GT_FILE, help="Path to ground truth CSV")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--rpe-interval", type=float, default=1.0, help="RPE interval in seconds (default: 1.0)")
    args = parser.parse_args()

    if args.rpe_interval <= 0:
        raise ValueError("--rpe-interval must be greater than zero.")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    odom_df = load_odometry(args.odom)
    imu_df = load_imu_euler(args.imu_euler)
    gt_df = load_ground_truth(args.gt)

    start_time = max(int(odom_df["utime"].min()), int(imu_df["utime"].min()), int(gt_df["utime"].min()))
    end_time = min(int(odom_df["utime"].max()), int(imu_df["utime"].max()), int(gt_df["utime"].max()))
    if end_time <= start_time:
        raise ValueError("Odometry, IMU Euler, and ground truth have no overlapping timestamp window.")

    eval_times = odom_df.loc[
        (odom_df["utime"] >= start_time) & (odom_df["utime"] <= end_time),
        "utime",
    ].to_numpy(dtype=np.int64)
    if len(eval_times) < 2:
        raise ValueError("Not enough common timestamps for evaluation.")

    odom_x = interpolate_column(odom_df["utime"], odom_df["odom_x"], eval_times)
    odom_y = interpolate_column(odom_df["utime"], odom_df["odom_y"], eval_times)
    odom_yaw = interpolate_angle(odom_df["utime"], odom_df["odom_yaw"], eval_times)

    imu_yaw = interpolate_angle(imu_df["utime"], imu_df["imu_yaw"], eval_times)
    imu_x, imu_y = integrate_imu_with_odom_speed(eval_times, odom_x, odom_y, imu_yaw)

    gt_x = interpolate_column(gt_df["utime"], gt_df["gt_x"], eval_times)
    gt_y = interpolate_column(gt_df["utime"], gt_df["gt_y"], eval_times)
    gt_yaw = interpolate_angle(gt_df["utime"], gt_df["gt_yaw"], eval_times)

    odom_x_al, odom_y_al, odom_yaw_al = align_to_ground_truth(odom_x, odom_y, odom_yaw, gt_x, gt_y, gt_yaw)
    imu_x_al, imu_y_al, imu_yaw_al = align_to_ground_truth(imu_x, imu_y, imu_yaw, gt_x, gt_y, gt_yaw)

    odom_ate = calculate_ate(odom_x_al, odom_y_al, gt_x, gt_y)
    imu_ate = calculate_ate(imu_x_al, imu_y_al, gt_x, gt_y)

    odom_yaw_err = wrap_angle(odom_yaw_al - gt_yaw)
    imu_yaw_err = wrap_angle(imu_yaw_al - gt_yaw)
    time_s = relative_seconds(eval_times, int(eval_times[0]))

    rpe_time_s, odom_rpe, odom_rpe_yaw = calculate_rpe(
        time_s, odom_x, odom_y, odom_yaw, gt_x, gt_y, gt_yaw, args.rpe_interval
    )
    _, imu_rpe, imu_rpe_yaw = calculate_rpe(
        time_s, imu_x, imu_y, imu_yaw, gt_x, gt_y, gt_yaw, args.rpe_interval
    )

    metrics_df = pd.DataFrame([
        calculate_metrics("Wheel Odometry", odom_x_al, odom_y_al, odom_yaw_al, gt_x, gt_y, gt_yaw, time_s, args.rpe_interval),
        calculate_metrics("IMU (Euler Yaw)", imu_x_al, imu_y_al, imu_yaw_al, gt_x, gt_y, gt_yaw, time_s, args.rpe_interval),
    ])
    metrics_df.to_csv(args.out_dir / "evaluation_metrics.csv", index=False)

    aligned_df = pd.DataFrame({
        "utime": eval_times,
        "time_s": time_s,
        "gt_x": gt_x,
        "gt_y": gt_y,
        "gt_yaw": gt_yaw,
        "odom_x_aligned": odom_x_al,
        "odom_y_aligned": odom_y_al,
        "odom_yaw_aligned": odom_yaw_al,
        "odom_position_error_m": odom_ate,
        "odom_yaw_error_deg": np.degrees(np.abs(odom_yaw_err)),
        "imu_x_aligned": imu_x_al,
        "imu_y_aligned": imu_y_al,
        "imu_yaw_aligned": imu_yaw_al,
        "imu_position_error_m": imu_ate,
        "imu_yaw_error_deg": np.degrees(np.abs(imu_yaw_err)),
    })
    aligned_df.to_csv(args.out_dir / "aligned_trajectories.csv", index=False)

    rpe_df = pd.DataFrame({
        "time_s": rpe_time_s,
        "odom_rpe_translation_m": odom_rpe,
        "odom_rpe_rotation_deg": odom_rpe_yaw,
        "imu_rpe_translation_m": imu_rpe,
        "imu_rpe_rotation_deg": imu_rpe_yaw,
    })
    rpe_df.to_csv(args.out_dir / "rpe_results.csv", index=False)

    plot_all(
        aligned_df,
        {
            "rpe_time_s": rpe_time_s,
            "odom_rpe_m": odom_rpe,
            "imu_rpe_m": imu_rpe,
            "odom_rpe_yaw_deg": odom_rpe_yaw,
            "imu_rpe_yaw_deg": imu_rpe_yaw,
        },
        args.out_dir,
        args.rpe_interval,
    )

    display_cols = [
        "Trajectory",
        "Distance Traveled (m)",
        "ATE RMSE (m)",
        "ATE MAE (m)",
        "Final Position Error (m)",
        "Final Drift Rate (%)",
        "Yaw RMSE (deg)",
        "RPE Translation RMSE (m)",
        "RPE Yaw RMSE (deg)",
    ]
    print(metrics_df[display_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved outputs to {args.out_dir}")


if __name__ == "__main__":
    main()