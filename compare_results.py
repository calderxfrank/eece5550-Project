"""
compare_results.py

Evaluate raw wheel odometry, conventional EKF, and ESKF trajectories
against NCLT ground truth.

Dataset:
    NCLT session 2012-09-28

Input files:
    ekf_results.csv
    eskf_results.csv
    nclt_dataset/ground_truth/groundtruth_2012-09-28.csv

Outputs:
    comparison_results/
        evaluation_metrics.csv
        aligned_trajectories.csv
        rpe_results.csv
        trajectory_comparison.png
        position_error.png
        yaw_error.png
        rpe_error.png
        rpe_rotation_error.png

Metrics:
    - Absolute Trajectory Error (ATE)
    - Position RMSE, MAE, median, and maximum poaisiton error
    - Relative Pose Error (RPE)
    - RPE translation RMSE and MAE
    - RPE rotation RMSE
    - Yaw RMSE and MAE
    - Final position error
    - Final drift rate
    - RMSE-based drift rate

Important:
    Each estimated trajectory is aligned to ground truth using its
    initial position and heading only. The rest of the trajectory is
    not fitted to ground truth, so accumulated drift remains visible.

    RPE is calculated over a configurable time interval (default: 1 s).
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
EKF_FILE = BASE_DIR / "ekf_results.csv"
ESKF_FILE = BASE_DIR / "eskf_results.csv"
GROUND_TRUTH_FILE = (
    BASE_DIR
    / "nclt_dataset"
    / "ground_truth"
    / "groundtruth_2012-09-28.csv"
)
OUTPUT_DIR = BASE_DIR / "comparison_results"

# ------------------------------------------------------------
# Utility functions
# ------------------------------------------------------------
def wrap_angle(angle):
    """Wrap angles to [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi

def load_filter_csv(filename, filter_name):
    """
    Load one filter's output CSV.

    Required columns:
        utime
        odom_x, odom_y, odom_psi
        <filter>_x, <filter>_y, <filter>_psi
    """
    if not filename.exists():
        raise FileNotFoundError(
            f"{filename.name} was not found. "
            "Run the corresponding filter first."
        )

    df = pd.read_csv(filename)
    required_columns = ["utime", "odom_x", "odom_y", "odom_psi", f"{filter_name}_x", f"{filter_name}_y", f"{filter_name}_psi"]
    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"{filename.name} is missing columns: {missing}")

    df = df[required_columns].copy()
    for column in required_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=required_columns)

    if df.empty:
        raise ValueError(f"{filename.name} contains no valid trajectory records.")

    # NCLT timestamps are in microseconds.
    df["utime"] = df["utime"].astype(np.int64)
    df = df.sort_values("utime").drop_duplicates(subset="utime", keep="last").reset_index(drop=True)

    return df

def load_ground_truth(filename):
    """
    Load NCLT ground truth.

    Expected columns:
        0: timestamp (microseconds)
        1: x
        2: y
        3: z
        4: roll
        5: pitch
        6: yaw
    """
    if not filename.exists():
        raise FileNotFoundError(f"Ground-truth file was not found: {filename}")

    columns = ["utime", "gt_x", "gt_y", "gt_z", "gt_roll", "gt_pitch", "gt_yaw"]
    gt = pd.read_csv(filename, header=None, names=columns, usecols=range(7), skipinitialspace=True)

    for column in columns:
        gt[column] = pd.to_numeric(gt[column], errors="coerce")

    gt = gt.replace([np.inf, -np.inf], np.nan)
    gt = gt.dropna(subset=columns)

    if gt.empty:
        raise ValueError(
            "Ground-truth file contains no valid records."
        )

    gt["utime"] = gt["utime"].astype(np.int64)
    gt = gt.sort_values("utime").drop_duplicates(subset="utime", keep="last").reset_index(drop=True)

    return gt

# ------------------------------------------------------------
# Timestamp interpolation
# ------------------------------------------------------------
def relative_seconds(source_times, reference_time):
    """
    Convert microsecond timestamps to relative seconds.
    Subtract integer timestamps before converting to float.
    """
    return (np.asarray(source_times, dtype=np.int64) - int(reference_time)) / 1_000_000.0

def interpolate_column(source_times, source_values, target_times):
    """Linearly interpolate a scalar column."""
    source_times = np.asarray(source_times, dtype=np.int64)
    source_values = np.asarray(source_values, dtype=float)
    target_times = np.asarray(target_times, dtype=np.int64)

    reference_time = int(source_times[0])
    source_seconds = relative_seconds(source_times, reference_time)
    target_seconds = relative_seconds(target_times, reference_time)

    return np.interp(target_seconds, source_seconds, source_values)

def interpolate_angle(source_times, source_angles, target_times):
    """
    Interpolate an angle without crossing the +/- pi discontinuity.
    """
    unwrapped = np.unwrap(np.asarray(source_angles, dtype=float))
    interpolated = interpolate_column(source_times, unwrapped, target_times)

    return wrap_angle(interpolated)

# ------------------------------------------------------------
# Coordinate-frame alignment
# ------------------------------------------------------------
def align_to_ground_truth(x, y, yaw, gt_x, gt_y, gt_yaw):
    """
    Align an estimated trajectory using its initial pose only.

    The initial estimated position and heading are transformed
    to the initial ground-truth position and heading.

    No whole-trajectory optimization is performed.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    yaw = np.asarray(yaw, dtype=float)
    delta_yaw = wrap_angle(gt_yaw[0] - yaw[0])
    cos_angle = np.cos(delta_yaw)
    sin_angle = np.sin(delta_yaw)
    relative_x = x - x[0]
    relative_y = y - y[0]

    aligned_x = gt_x[0] + cos_angle * relative_x - sin_angle * relative_y
    aligned_y = gt_y[0] + sin_angle * relative_x + cos_angle * relative_y
    aligned_yaw = wrap_angle(yaw + delta_yaw)

    return aligned_x, aligned_y, aligned_yaw

# ------------------------------------------------------------
# Trajectory metrics
# ------------------------------------------------------------
def calculate_path_length(x, y):
    """Calculate total 2D distance traveled along a trajectory."""
    dx = np.diff(x)
    dy = np.diff(y)

    return float(np.sum(np.sqrt(dx**2 + dy**2)))

def calculate_ate(est_x, est_y, gt_x, gt_y):
    """
    Calculate translational Absolute Trajectory Error.

    ATE is the Euclidean position difference at corresponding
    timestamps after initial-pose alignment.
    """
    position_error = np.sqrt((est_x - gt_x)**2 + (est_y - gt_y)**2)

    return position_error

def calculate_rpe(time_s, est_x, est_y, est_yaw, gt_x, gt_y, gt_yaw, interval_s=1.0):
    """
    Calculate full SE(2) Relative Pose Error (RPE).

    Args:
        time_s: Common timestamps in seconds.
        est_x, est_y, est_yaw: Estimated trajectory.
        gt_x, gt_y, gt_yaw: Ground-truth trajectory.
        interval_s: Time interval between relative poses.

    Returns:
        rpe_time_s: Starting timestamps of evaluated intervals.
        translation_errors: SE(2) translation error magnitudes (m).
        rotation_errors_deg: SE(2) rotation errors (degrees).
    """
    time_s = np.asarray(time_s, dtype=float)
    est_x = np.asarray(est_x, dtype=float)
    est_y = np.asarray(est_y, dtype=float)
    est_yaw = np.asarray(est_yaw, dtype=float)
    gt_x = np.asarray(gt_x, dtype=float)
    gt_y = np.asarray(gt_y, dtype=float)
    gt_yaw = np.asarray(gt_yaw, dtype=float)

    arrays = [est_x, est_y, est_yaw, gt_x, gt_y, gt_yaw]

    if any(len(a) != len(time_s) for a in arrays):
        raise ValueError("All trajectory arrays must have the same length.")

    if len(time_s) < 2:
        raise ValueError("At least two trajectory samples are required.")

    if interval_s <= 0:
        raise ValueError("interval_s must be positive.")

    # Interpolate yaw without discontinuities at +/- pi.
    def interpolate_yaw(times, yaw, query_times):
        unwrapped = np.unwrap(yaw)
        interpolated = np.interp(query_times, times, unwrapped)
        return np.arctan2(np.sin(interpolated), np.cos(interpolated))

    # Construct a homogeneous SE(2) transformation matrix.
    def pose_to_se2(x, y, yaw):
        c = np.cos(yaw)
        s = np.sin(yaw)

        return np.array([
            [c, -s, x],
            [s,  c, y],
            [0.0, 0.0, 1.0],
        ])

    # Find intervals that have a valid ending timestamp.
    start_mask = time_s + interval_s <= time_s[-1]
    start_indices = np.where(start_mask)[0]

    if len(start_indices) == 0:
        raise ValueError(f"Trajectory is too short for an RPE interval of {interval_s} seconds.")

    rpe_time_s = time_s[start_indices]
    end_times = rpe_time_s + interval_s

    # Interpolate estimated and ground-truth poses at interval endpoints.
    est_x_end = np.interp(end_times, time_s, est_x)
    est_y_end = np.interp(end_times, time_s, est_y)
    est_yaw_end = interpolate_yaw(time_s, est_yaw, end_times)

    gt_x_end = np.interp(end_times, time_s, gt_x)
    gt_y_end = np.interp(end_times, time_s, gt_y)
    gt_yaw_end = interpolate_yaw(time_s, gt_yaw, end_times)

    translation_errors = []
    rotation_errors_deg = []

    for k, i in enumerate(start_indices):
        # Estimated starting and ending poses.
        T_est_start = pose_to_se2(est_x[i], est_y[i], est_yaw[i])
        T_est_end = pose_to_se2(est_x_end[k], est_y_end[k], est_yaw_end[k])

        # Ground-truth starting and ending poses.
        T_gt_start = pose_to_se2(gt_x[i], gt_y[i], gt_yaw[i])
        T_gt_end = pose_to_se2(gt_x_end[k], gt_y_end[k], gt_yaw_end[k])

        # Relative transformations.
        T_est_relative = np.linalg.inv(T_est_start) @ T_est_end
        T_gt_relative = np.linalg.inv(T_gt_start) @ T_gt_end

        # Full SE(2) relative pose error.
        E = np.linalg.inv(T_gt_relative) @ T_est_relative

        # Extract translation and rotation components.
        translation_error = np.hypot(E[0, 2], E[1, 2])

        rotation_error = np.arctan2(E[1, 0], E[0, 0])
        rotation_error_deg = abs(np.degrees(rotation_error))

        translation_errors.append(translation_error)
        rotation_errors_deg.append(rotation_error_deg)

    return (rpe_time_s, np.asarray(translation_errors), np.asarray(rotation_errors_deg))

def calculate_metrics(name, est_x, est_y, est_yaw, gt_x, gt_y, gt_yaw, times, rpe_interval_seconds):
    """Calculate all evaluation metrics for one trajectory."""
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

    _, rpe_translation, rpe_rotation = calculate_rpe(times, est_x, est_y, est_yaw, gt_x, gt_y, gt_yaw, rpe_interval_seconds)

    if len(rpe_translation) > 0:
        rpe_rmse = float(np.sqrt(np.mean(rpe_translation**2)))
        rpe_mae = float(np.mean(rpe_translation))
        rpe_yaw_rmse_deg = float(np.sqrt(np.mean(rpe_rotation ** 2)))
    else:
        rpe_rmse = np.nan
        rpe_mae = np.nan
        rpe_yaw_rmse_deg = np.nan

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
        # Heading error
        "Yaw RMSE (deg)": float(np.degrees(np.sqrt(np.mean(yaw_error**2)))),
        "Yaw MAE (deg)": float(np.degrees(np.mean(np.abs(yaw_error)))),
        "Final Yaw Error (deg)": float(abs(np.degrees(yaw_error[-1]))),
        # Relative pose error
        "RPE Translation RMSE (m)": rpe_rmse,
        "RPE Translation MAE (m)": rpe_mae,
        "RPE Yaw RMSE (deg)": rpe_yaw_rmse_deg,
        "RPE Interval (s)": rpe_interval_seconds,
        "RPE Sample Count": len(rpe_translation),
    }

# ------------------------------------------------------------
# Plotting
# ------------------------------------------------------------
def plot_trajectories(data, output_dir):
    """Plot all aligned trajectories and ground truth."""
    plt.figure(figsize=(10, 8))
    plt.plot(
        data["gt_x"],
        data["gt_y"],
        label="Ground Truth",
        linewidth=2.5
    )
    plt.plot(
        data["odom_x_aligned"],
        data["odom_y_aligned"],
        label="Wheel Odometry",
        linewidth=1.3,
        alpha=0.85
    )
    plt.plot(
        data["ekf_x_aligned"],
        data["ekf_y_aligned"],
        label="Conventional EKF",
        linewidth=1.3
    )
    plt.plot(
        data["eskf_x_aligned"],
        data["eskf_y_aligned"],
        label="ESKF",
        linewidth=1.3
    )

    plt.scatter(
        data["gt_x"].iloc[0],
        data["gt_y"].iloc[0],
        marker="o",
        s=65,
        label="Initial Position",
        zorder=5
    )

    plt.xlabel("X Position (m)")
    plt.ylabel("Y Position (m)")
    plt.title("Trajectory Comparison Against Ground Truth")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "trajectory_comparison.png", dpi=300)
    plt.close()

def plot_position_error(data, output_dir):
    """Plot position error over time."""
    plt.figure(figsize=(11, 5))
    plt.plot(
        data["time_s"],
        data["odom_position_error_m"],
        label="Wheel Odometry",
        linewidth=1.1
    )
    plt.plot(
        data["time_s"],
        data["ekf_position_error_m"],
        label="Conventional EKF",
        linewidth=1.1
    )
    plt.plot(
        data["time_s"],
        data["eskf_position_error_m"],
        label="ESKF",
        linewidth=1.1
    )
    plt.xlabel("Time Since Start (s)")
    plt.ylabel("Position Error (m)")
    plt.title("Position Error Over Time")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "position_error.png", dpi=300)
    plt.close()

def plot_yaw_error(data, output_dir):
    """Plot absolute yaw error over time."""
    plt.figure(figsize=(11, 5))
    plt.plot(
        data["time_s"],
        data["odom_yaw_error_deg"],
        label="Wheel Odometry",
        linewidth=1.0
    )
    plt.plot(
        data["time_s"],
        data["ekf_yaw_error_deg"],
        label="Conventional EKF",
        linewidth=1.0
    )
    plt.plot(
        data["time_s"],
        data["eskf_yaw_error_deg"],
        label="ESKF",
        linewidth=1.0
    )
    plt.xlabel("Time Since Start (s)")
    plt.ylabel("Absolute Yaw Error (degrees)")
    plt.title("Yaw Error Over Time")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "yaw_error.png", dpi=300)
    plt.close()


def plot_rpe(data, output_dir, rpe_interval):
    """Plot relative translation and rotation errors over time."""

    # Relative translation error
    plt.figure(figsize=(11, 5))

    plt.plot(
        data["rpe_time_s"],
        data["odom_rpe_m"],
        label="Wheel Odometry",
        linewidth=1.0
    )
    plt.plot(
        data["rpe_time_s"],
        data["ekf_rpe_m"],
        label="Conventional EKF",
        linewidth=1.0
    )
    plt.plot(
        data["rpe_time_s"],
        data["eskf_rpe_m"],
        label="ESKF",
        linewidth=1.0
    )

    plt.xlabel("Time Since Start (s)")
    plt.ylabel("Relative Translation Error (m)")
    plt.title(f"SE(2) RPE Translation Error ({rpe_interval:g}-Second Interval)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "rpe_error.png", dpi=300)
    plt.close()

    # Relative rotation error
    plt.figure(figsize=(11, 5))

    plt.plot(
        data["rpe_time_s"],
        data["odom_rpe_yaw_deg"],
        label="Wheel Odometry",
        linewidth=1.0
    )
    plt.plot(
        data["rpe_time_s"],
        data["ekf_rpe_yaw_deg"],
        label="Conventional EKF",
        linewidth=1.0
    )
    plt.plot(
        data["rpe_time_s"],
        data["eskf_rpe_yaw_deg"],
        label="ESKF",
        linewidth=1.0
    )

    plt.xlabel("Time Since Start (s)")
    plt.ylabel("Relative Rotation Error (degrees)")
    plt.title(f"SE(2) RPE Rotation Error ({rpe_interval:g}-Second Interval)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "rpe_rotation_error.png", dpi=300)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description=("Compare wheel odometry, EKF, and ESKF against NCLT ground truth."))
    parser.add_argument(
        "--rpe-interval",
        type=float,
        default=1.0,
        help=(
            "Relative pose evaluation interval in seconds "
            "(default: 1.0)."
        )
    )
    args = parser.parse_args()

    if args.rpe_interval <= 0:
        raise ValueError("--rpe-interval must be greater than zero.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading trajectory files...")
    ekf_df = load_filter_csv(EKF_FILE, "ekf")
    eskf_df = load_filter_csv(ESKF_FILE, "eskf")
    gt_df = load_ground_truth(GROUND_TRUTH_FILE)

    print(f"EKF records:  {len(ekf_df):,}")
    print(f"ESKF records: {len(eskf_df):,}")
    print(f"GT records:   {len(gt_df):,}")

    # --------------------------------------------------------
    # Find common timestamp interval
    # --------------------------------------------------------
    start_time = max(
        int(ekf_df["utime"].min()),
        int(eskf_df["utime"].min()),
        int(gt_df["utime"].min())
    )
    end_time = min(
        int(ekf_df["utime"].max()),
        int(eskf_df["utime"].max()),
        int(gt_df["utime"].max())
    )

    if end_time <= start_time:
        raise ValueError("The EKF, ESKF, and ground truth do not have a common timestamp interval.")

    # Use EKF timestamps as the common evaluation timestamps.
    # ESKF and ground truth are interpolated onto these times.
    eval_times = ekf_df.loc[
        (ekf_df["utime"] >= start_time)
        & (ekf_df["utime"] <= end_time),
        "utime"
    ].to_numpy(dtype=np.int64)

    if len(eval_times) < 2:
        raise ValueError("Not enough common timestamps for evaluation.")

    print(f"\nCommon evaluation records: {len(eval_times):,}")
    duration_seconds = (int(eval_times[-1]) - int(eval_times[0])) / 1_000_000.0
    print(f"Common evaluation duration: {duration_seconds / 60.0:.2f} minutes")

    # --------------------------------------------------------
    # Interpolate all trajectories to common timestamps
    # --------------------------------------------------------
    print("\nSynchronizing trajectories...")
    # EKF estimates
    ekf_x = interpolate_column(
        ekf_df["utime"],
        ekf_df["ekf_x"],
        eval_times
    )
    ekf_y = interpolate_column(
        ekf_df["utime"],
        ekf_df["ekf_y"],
        eval_times
    )
    ekf_yaw = interpolate_angle(
        ekf_df["utime"],
        ekf_df["ekf_psi"],
        eval_times
    )

    # Raw wheel odometry baseline from the EKF output.
    odom_x = interpolate_column(
        ekf_df["utime"],
        ekf_df["odom_x"],
        eval_times
    )
    odom_y = interpolate_column(
        ekf_df["utime"],
        ekf_df["odom_y"],
        eval_times
    )
    odom_yaw = interpolate_angle(
        ekf_df["utime"],
        ekf_df["odom_psi"],
        eval_times
    )

    # ESKF estimates
    eskf_x = interpolate_column(
        eskf_df["utime"],
        eskf_df["eskf_x"],
        eval_times
    )
    eskf_y = interpolate_column(
        eskf_df["utime"],
        eskf_df["eskf_y"],
        eval_times
    )
    eskf_yaw = interpolate_angle(
        eskf_df["utime"],
        eskf_df["eskf_psi"],
        eval_times
    )

    # Ground truth
    gt_x = interpolate_column(
        gt_df["utime"],
        gt_df["gt_x"],
        eval_times
    )
    gt_y = interpolate_column(
        gt_df["utime"],
        gt_df["gt_y"],
        eval_times
    )
    gt_yaw = interpolate_angle(
        gt_df["utime"],
        gt_df["gt_yaw"],
        eval_times
    )

    print("Aligning trajectories using initial poses...")
    odom_x_aligned, odom_y_aligned, odom_yaw_aligned = (
        align_to_ground_truth(
            odom_x,
            odom_y,
            odom_yaw,
            gt_x,
            gt_y,
            gt_yaw
        )
    )

    ekf_x_aligned, ekf_y_aligned, ekf_yaw_aligned = (
        align_to_ground_truth(
            ekf_x,
            ekf_y,
            ekf_yaw,
            gt_x,
            gt_y,
            gt_yaw
        )
    )

    eskf_x_aligned, eskf_y_aligned, eskf_yaw_aligned = (
        align_to_ground_truth(
            eskf_x,
            eskf_y,
            eskf_yaw,
            gt_x,
            gt_y,
            gt_yaw
        )
    )

    odom_ate = calculate_ate(odom_x_aligned, odom_y_aligned, gt_x, gt_y)
    ekf_ate = calculate_ate(ekf_x_aligned, ekf_y_aligned, gt_x, gt_y)
    eskf_ate = calculate_ate(eskf_x_aligned, eskf_y_aligned, gt_x, gt_y)

    odom_yaw_error = wrap_angle(odom_yaw_aligned - gt_yaw)
    ekf_yaw_error = wrap_angle(ekf_yaw_aligned - gt_yaw)
    eskf_yaw_error = wrap_angle(eskf_yaw_aligned - gt_yaw)
    time_s = relative_seconds(eval_times, int(eval_times[0]))

    print(f"Calculating RPE with {args.rpe_interval:g}-second intervals...")
    # Wheel odometry RPE
    rpe_time_s, odom_rpe, odom_rpe_yaw = calculate_rpe(
        time_s,
        odom_x,
        odom_y,
        odom_yaw,
        gt_x,
        gt_y,
        gt_yaw,
        args.rpe_interval,
    )

    # EKF RPE
    _, ekf_rpe, ekf_rpe_yaw = calculate_rpe(
        time_s,
        ekf_x,
        ekf_y,
        ekf_yaw,
        gt_x,
        gt_y,
        gt_yaw,
        args.rpe_interval,
    )

    # ESKF RPE
    _, eskf_rpe, eskf_rpe_yaw = calculate_rpe(
        time_s,
        eskf_x,
        eskf_y,
        eskf_yaw,
        gt_x,
        gt_y,
        gt_yaw,
        args.rpe_interval,
    )

    print("Calculating evaluation metrics...")
    metrics = []
    metrics.append(
        calculate_metrics("Wheel Odometry", odom_x_aligned, odom_y_aligned, odom_yaw_aligned, gt_x, gt_y,  gt_yaw, time_s, args.rpe_interval)
    )
    metrics.append(
        calculate_metrics("Conventional EKF", ekf_x_aligned, ekf_y_aligned, ekf_yaw_aligned, gt_x, gt_y,  gt_yaw, time_s, args.rpe_interval)
    )
    metrics.append(
        calculate_metrics("ESKF", eskf_x_aligned, eskf_y_aligned, eskf_yaw_aligned, gt_x, gt_y,  gt_yaw, time_s, args.rpe_interval)
    )
    metrics_df = pd.DataFrame(metrics)
    metrics_file = OUTPUT_DIR / "evaluation_metrics.csv"
    metrics_df.to_csv(metrics_file, index=False)

    # --------------------------------------------------------
    # Save aligned trajectories and error values
    # --------------------------------------------------------
    aligned_df = pd.DataFrame({
        "utime": eval_times,
        "time_s": time_s,

        "gt_x": gt_x,
        "gt_y": gt_y,
        "gt_yaw": gt_yaw,

        "odom_x_aligned": odom_x_aligned,
        "odom_y_aligned": odom_y_aligned,
        "odom_yaw_aligned": odom_yaw_aligned,
        "odom_position_error_m": odom_ate,
        "odom_yaw_error_deg": np.degrees(
            np.abs(odom_yaw_error)
        ),

        "ekf_x_aligned": ekf_x_aligned,
        "ekf_y_aligned": ekf_y_aligned,
        "ekf_yaw_aligned": ekf_yaw_aligned,
        "ekf_position_error_m": ekf_ate,
        "ekf_yaw_error_deg": np.degrees(
            np.abs(ekf_yaw_error)
        ),

        "eskf_x_aligned": eskf_x_aligned,
        "eskf_y_aligned": eskf_y_aligned,
        "eskf_yaw_aligned": eskf_yaw_aligned,
        "eskf_position_error_m": eskf_ate,
        "eskf_yaw_error_deg": np.degrees(
            np.abs(eskf_yaw_error)
        ),
    })

    aligned_file = OUTPUT_DIR / "aligned_trajectories.csv"
    aligned_df.to_csv(aligned_file, index=False)

    # Separate RPE data file.
    rpe_df = pd.DataFrame({
        "time_s": rpe_time_s,

        "odom_rpe_translation_m": odom_rpe,
        "odom_rpe_rotation_deg": odom_rpe_yaw,

        "ekf_rpe_translation_m": ekf_rpe,
        "ekf_rpe_rotation_deg": ekf_rpe_yaw,

        "eskf_rpe_translation_m": eskf_rpe,
        "eskf_rpe_rotation_deg": eskf_rpe_yaw,
    })

    rpe_file = OUTPUT_DIR / "rpe_results.csv"
    rpe_df.to_csv(rpe_file, index=False)

    print("Generating plots...")
    plot_data = aligned_df
    plot_trajectories(plot_data, OUTPUT_DIR)
    plot_position_error(plot_data, OUTPUT_DIR)
    plot_yaw_error(plot_data, OUTPUT_DIR)

    rpe_plot_data = {
        "rpe_time_s": rpe_time_s,

        "odom_rpe_m": odom_rpe,
        "ekf_rpe_m": ekf_rpe,
        "eskf_rpe_m": eskf_rpe,

        "odom_rpe_yaw_deg": odom_rpe_yaw,
        "ekf_rpe_yaw_deg": ekf_rpe_yaw,
        "eskf_rpe_yaw_deg": eskf_rpe_yaw,
    }
    plot_rpe(rpe_plot_data, OUTPUT_DIR, args.rpe_interval)

    print("\n" + "=" * 75)
    print("LOCALIZATION EVALUATION RESULTS")
    print("=" * 75)

    display_columns = [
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

    print(metrics_df[display_columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    print("\n" + "=" * 75)
    print("OUTPUT FILES")
    print("=" * 75)
    print(f"Metrics:             {metrics_file}")
    print(f"Aligned trajectories:{aligned_file}")
    print(f"RPE results:         {rpe_file}")

    print(f"Trajectory plot:    {OUTPUT_DIR / 'trajectory_comparison.png'}")
    print(f"Position error:     {OUTPUT_DIR / 'position_error.png'}")
    print(f"Yaw error:          {OUTPUT_DIR / 'yaw_error.png'}")
    print(f"RPE error:          {OUTPUT_DIR / 'rpe_error.png'}")
    print("\nEvaluation completed successfully.")

if __name__ == "__main__":
    main()
