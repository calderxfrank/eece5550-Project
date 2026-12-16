
"""
Northeastern University
EECE 5550 - Mobile Robotics

compare_results.py

Compare Conventional EKF and Error-State Kalman Filter (ESKF)
against NCLT ground truth.

Wheel odometry is intentionally excluded.

Evaluation:
    - Initial-pose-aligned trajectory comparison
    - Absolute Trajectory Error (ATE)
    - Final Position Error
    - Final Drift Rate
    - Yaw Error
    - Relative Pose Error (RPE)

Input files:
    ekf_results.csv
    eskf_results.csv
    nclt_dataset/ground_truth/groundtruth_2012-09-28.csv

Outputs:
    comparison_results/
        evaluation_metrics.csv
        aligned_trajectories.csv
        trajectory_comparison.png
        position_error.png
        yaw_error.png
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# CONFIGURATION
# =========================================================

EKF_FILE = Path("ekf_results.csv")
ESKF_FILE = Path("eskf_lidar_offline_results.csv")

GROUND_TRUTH_FILE = Path(
    "nclt_dataset/ground_truth/groundtruth_2012-09-28.csv"
)

OUTPUT_DIR = Path("level2_comparison_results")

RPE_INTERVAL_S = 1.0


# =========================================================
# COLUMN DETECTION
# =========================================================

TIME_NAMES = [
    "utime",
    "timestamp",
    "time",
    "time_s"
]

EKF_X_NAMES = [
    "ekf_x",
    "state_x",
    "x"
]

EKF_Y_NAMES = [
    "ekf_y",
    "state_y",
    "y"
]

EKF_YAW_NAMES = [
    "ekf_psi",
    "ekf_yaw",
    "state_yaw",
    "psi",
    "yaw",
    "heading"
]

ESKF_X_NAMES = [
    "eskf_x",
    "state_x",
    "x"
]

ESKF_Y_NAMES = [
    "eskf_y",
    "state_y",
    "y"
]

ESKF_YAW_NAMES = [
    "eskf_psi",
    "eskf_yaw",
    "state_yaw",
    "psi",
    "yaw",
    "heading"
]


def find_column(df, candidates, description):
    """Find a column using possible column names."""

    columns = {
        str(column).lower(): column
        for column in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in columns:
            return columns[candidate.lower()]

    raise ValueError(
        f"Could not find {description} column.\n"
        f"Available columns: {list(df.columns)}\n"
        f"Expected one of: {candidates}"
    )


# =========================================================
# TIMESTAMP CONVERSION
# =========================================================

def convert_timestamp_to_seconds(values):
    """
    Convert timestamps to seconds.

    NCLT timestamps are commonly expressed in microseconds.
    Nanosecond and microsecond timestamps are detected
    automatically.
    """

    values = np.asarray(values, dtype=float)

    median = np.nanmedian(np.abs(values))

    if median > 1e17:
        return values / 1e9

    if median > 1e12:
        return values / 1e6

    return values


# =========================================================
# LOAD TRAJECTORIES
# =========================================================

def load_trajectory(
    file_path,
    name,
    x_names,
    y_names,
    yaw_names
):
    """Load and standardize an EKF or ESKF result file."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    time_col = find_column(
        df, TIME_NAMES, "timestamp"
    )

    x_col = find_column(
        df, x_names, f"{name} x position"
    )

    y_col = find_column(
        df, y_names, f"{name} y position"
    )

    yaw_col = find_column(
        df, yaw_names, f"{name} yaw"
    )

    result = pd.DataFrame({
        "time": convert_timestamp_to_seconds(
            pd.to_numeric(df[time_col], errors="coerce")
        ),

        f"{name}_x": pd.to_numeric(
            df[x_col], errors="coerce"
        ),

        f"{name}_y": pd.to_numeric(
            df[y_col], errors="coerce"
        ),

        f"{name}_yaw": pd.to_numeric(
            df[yaw_col], errors="coerce"
        )
    })

    result = result.replace(
        [np.inf, -np.inf], np.nan
    )

    result = result.dropna()

    result = result.sort_values("time")

    result = result.drop_duplicates(
        subset="time",
        keep="last"
    )

    result = result.reset_index(drop=True)

    if len(result) < 2:
        raise ValueError(
            f"Not enough valid samples in {file_path}"
        )

    print(
        f"Loaded {name.upper()}: "
        f"{len(result):,} samples"
    )

    return result



def load_ground_truth(file_path):
    """Load and standardize NCLT ground truth."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Ground-truth file not found: {file_path}"
        )

    # NCLT ground-truth CSV has no header row.
    df = pd.read_csv(
        file_path,
        header=None
    )

    if df.shape[1] < 7:
        raise ValueError(
            f"Expected at least 7 ground-truth columns, "
            f"but found {df.shape[1]}."
        )

    # NCLT ground-truth column order:
    # timestamp, x, y, z, roll, pitch, yaw
    result = pd.DataFrame({
        "time": convert_timestamp_to_seconds(
            pd.to_numeric(df.iloc[:, 0], errors="coerce")
        ),

        "gt_x": pd.to_numeric(
            df.iloc[:, 1], errors="coerce"
        ),

        "gt_y": pd.to_numeric(
            df.iloc[:, 2], errors="coerce"
        ),

        "gt_yaw": pd.to_numeric(
            df.iloc[:, 6], errors="coerce"
        )
    })

    result = result.replace(
        [np.inf, -np.inf], np.nan
    )

    result = result.dropna()

    result = result.sort_values("time")

    result = result.drop_duplicates(
        subset="time",
        keep="last"
    )

    result = result.reset_index(drop=True)

    if len(result) < 2:
        raise ValueError(
            "Not enough valid ground-truth samples."
        )

    print(
        f"Loaded Ground Truth: "
        f"{len(result):,} samples"
    )

    return result


# =========================================================
# ANGLE UTILITIES
# =========================================================

def wrap_angle(angle):
    """Wrap angles to the range [-pi, pi]."""

    return (
        (angle + np.pi) % (2.0 * np.pi)
    ) - np.pi


def interpolate_angle(
    source_time,
    source_angle,
    target_time
):
    """
    Interpolate angles without discontinuities
    around -pi and +pi.
    """

    unwrapped = np.unwrap(source_angle)

    interpolated = np.interp(
        target_time,
        source_time,
        unwrapped
    )

    return wrap_angle(interpolated)


# =========================================================
# INITIAL-POSE ALIGNMENT
# =========================================================

def align_trajectory(
    x,
    y,
    yaw,
    gt_x0,
    gt_y0,
    gt_yaw0
):
    """
    Align an estimated trajectory to the initial
    ground-truth position and heading.

    Applies one rigid 2-D transformation.

    Does NOT perform full-trajectory optimization.
    Does NOT change the trajectory scale.
    """

    angle_offset = wrap_angle(
        gt_yaw0 - yaw[0]
    )

    cos_a = np.cos(angle_offset)
    sin_a = np.sin(angle_offset)

    # Rotate estimated positions.
    x_rotated = (
        cos_a * x - sin_a * y
    )

    y_rotated = (
        sin_a * x + cos_a * y
    )

    # Translate initial estimated position to GT position.
    aligned_x = (
        x_rotated +
        (gt_x0 - x_rotated[0])
    )

    aligned_y = (
        y_rotated +
        (gt_y0 - y_rotated[0])
    )

    # Align estimated heading.
    aligned_yaw = wrap_angle(
        yaw + angle_offset
    )

    return (
        aligned_x,
        aligned_y,
        aligned_yaw
    )


# =========================================================
# ATE AND YAW ERRORS
# =========================================================

def calculate_errors(
    est_x,
    est_y,
    est_yaw,
    gt_x,
    gt_y,
    gt_yaw
):
    """Calculate absolute position and yaw errors."""

    position_error = np.sqrt(
        (est_x - gt_x) ** 2 +
        (est_y - gt_y) ** 2
    )

    yaw_error = np.abs(
        wrap_angle(est_yaw - gt_yaw)
    )

    yaw_error_deg = np.degrees(
        yaw_error
    )

    return (
        position_error,
        yaw_error_deg
    )


# =========================================================
# RELATIVE POSE ERROR (RPE)
# =========================================================

def calculate_rpe(
    time_s,
    est_x,
    est_y,
    est_yaw,
    gt_x,
    gt_y,
    gt_yaw,
    interval_s=1.0
):
    """
    Calculate relative pose error using SE(2) relative motion.

    For each starting sample, find the first sample at least
    interval_s later.

    Translation RPE:
        Magnitude of the relative translation error (meters).

    Yaw RPE:
        Absolute relative rotation error (degrees).
    """

    time_s = np.asarray(time_s, dtype=float)

    # Find the endpoint corresponding to the requested interval.
    target_times = time_s + interval_s

    end_indices = np.searchsorted(
        time_s,
        target_times,
        side="left"
    )

    start_indices = np.arange(len(time_s))

    valid = end_indices < len(time_s)

    start_indices = start_indices[valid]
    end_indices = end_indices[valid]

    if len(start_indices) == 0:
        raise ValueError(
            "Not enough samples to calculate RPE "
            f"with interval {interval_s} seconds."
        )

    # Estimated relative translation in the starting body frame.
    dx_est = (
        est_x[end_indices] -
        est_x[start_indices]
    )

    dy_est = (
        est_y[end_indices] -
        est_y[start_indices]
    )

    cos_est = np.cos(est_yaw[start_indices])
    sin_est = np.sin(est_yaw[start_indices])

    dx_est_local = (
        cos_est * dx_est +
        sin_est * dy_est
    )

    dy_est_local = (
        -sin_est * dx_est +
        cos_est * dy_est
    )

    dyaw_est = wrap_angle(
        est_yaw[end_indices] -
        est_yaw[start_indices]
    )

    # Ground-truth relative translation in the starting body frame.
    dx_gt = (
        gt_x[end_indices] -
        gt_x[start_indices]
    )

    dy_gt = (
        gt_y[end_indices] -
        gt_y[start_indices]
    )

    cos_gt = np.cos(gt_yaw[start_indices])
    sin_gt = np.sin(gt_yaw[start_indices])

    dx_gt_local = (
        cos_gt * dx_gt +
        sin_gt * dy_gt
    )

    dy_gt_local = (
        -sin_gt * dx_gt +
        cos_gt * dy_gt
    )

    dyaw_gt = wrap_angle(
        gt_yaw[end_indices] -
        gt_yaw[start_indices]
    )

    # Relative translation error.
    dx_error = (
        dx_est_local - dx_gt_local
    )

    dy_error = (
        dy_est_local - dy_gt_local
    )

    translation_error = np.sqrt(
        dx_error**2 + dy_error**2
    )

    # Relative rotation error.
    yaw_error = np.abs(
        wrap_angle(dyaw_est - dyaw_gt)
    )

    yaw_error_deg = np.degrees(
        yaw_error
    )

    return (
        translation_error,
        yaw_error_deg
    )


# =========================================================
# EVALUATION METRICS
# =========================================================

def calculate_metrics(
    name,
    time_s,
    position_error,
    yaw_error_deg,
    est_x,
    est_y,
    est_yaw,
    gt_x,
    gt_y,
    gt_yaw
):
    """
    Calculate all requested evaluation metrics.

    ATE:
        Absolute position error over the trajectory.

    Final Drift Rate:
        Final position error / estimated distance traveled * 100.

    RPE:
        Relative motion error over a fixed 1-second interval.
    """

    # Relative Pose Error.
    rpe_translation, rpe_yaw = calculate_rpe(
        time_s,
        est_x,
        est_y,
        est_yaw,
        gt_x,
        gt_y,
        gt_yaw,
        interval_s=RPE_INTERVAL_S
    )

    # Estimated distance traveled.
    distance_traveled = np.sum(
        np.sqrt(
            np.diff(est_x) ** 2 +
            np.diff(est_y) ** 2
        )
    )

    # Final drift rate.
    if distance_traveled > 0:
        final_drift_rate = (
            position_error[-1] /
            distance_traveled
        ) * 100.0
    else:
        final_drift_rate = np.nan

    return {
        "Trajectory": name,

        "ATE RMSE (m)": np.sqrt(
            np.mean(position_error ** 2)
        ),

        "ATE MAE (m)": np.mean(
            position_error
        ),

        "Final Position Error (m)": (
            position_error[-1]
        ),

        "Final Drift Rate (%)": (
            final_drift_rate
        ),

        "Yaw RMSE (deg)": np.sqrt(
            np.mean(yaw_error_deg ** 2)
        ),

        "RPE Translation RMSE (m)": np.sqrt(
            np.mean(rpe_translation ** 2)
        ),

        "RPE Yaw RMSE (deg)": np.sqrt(
            np.mean(rpe_yaw ** 2)
        )
    }


# =========================================================
# PLOT 1: TRAJECTORY COMPARISON
# =========================================================

def plot_trajectory(data):
    """Plot ground truth, EKF, and ESKF trajectories."""

    plt.figure(figsize=(10, 8))

    plt.plot(
        data["gt_x"],
        data["gt_y"],
        label="Ground Truth",
        linewidth=2
    )

    plt.plot(
        data["ekf_x_aligned"],
        data["ekf_y_aligned"],
        label="Conventional EKF",
        alpha=0.85
    )

    plt.plot(
        data["eskf_x_aligned"],
        data["eskf_y_aligned"],
        label="ESKF",
        alpha=0.85
    )

    plt.xlabel("X Position (m)")
    plt.ylabel("Y Position (m)")

    plt.title(
        "EKF vs. ESKF vs. Ground Truth"
    )

    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    output_file = (
        OUTPUT_DIR / "trajectory_comparison.png"
    )

    plt.savefig(
        output_file,
        dpi=200
    )

    plt.close()

    print(f"Saved: {output_file}")


# =========================================================
# PLOT 2: POSITION ERROR
# =========================================================

def plot_position_error(data):
    """Plot absolute position error over time."""

    plt.figure(figsize=(12, 5))

    plt.plot(
        data["time_s"],
        data["ekf_position_error"],
        label="Conventional EKF"
    )

    plt.plot(
        data["time_s"],
        data["eskf_position_error"],
        label="ESKF"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Position Error (m)")

    plt.title(
        "Position Error: EKF vs. ESKF"
    )

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    output_file = (
        OUTPUT_DIR / "position_error.png"
    )

    plt.savefig(
        output_file,
        dpi=200
    )

    plt.close()

    print(f"Saved: {output_file}")


# =========================================================
# PLOT 3: YAW ERROR
# =========================================================

def plot_yaw_error(data):
    """Plot absolute yaw error over time."""

    plt.figure(figsize=(12, 5))

    plt.plot(
        data["time_s"],
        data["ekf_yaw_error"],
        label="Conventional EKF"
    )

    plt.plot(
        data["time_s"],
        data["eskf_yaw_error"],
        label="ESKF"
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Absolute Yaw Error (degrees)")

    plt.title(
        "Yaw Error: EKF vs. ESKF"
    )

    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    output_file = (
        OUTPUT_DIR / "yaw_error.png"
    )

    plt.savefig(
        output_file,
        dpi=200
    )

    plt.close()

    print(f"Saved: {output_file}")


# =========================================================
# MAIN
# =========================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("EKF vs. ESKF Evaluation")
    print("=" * 60)

    # -----------------------------------------------------
    # Load data
    # -----------------------------------------------------

    print("\nLoading trajectories...")

    ekf = load_trajectory(
        EKF_FILE,
        "ekf",
        EKF_X_NAMES,
        EKF_Y_NAMES,
        EKF_YAW_NAMES
    )

    eskf = load_trajectory(
        ESKF_FILE,
        "eskf",
        ESKF_X_NAMES,
        ESKF_Y_NAMES,
        ESKF_YAW_NAMES
    )

    gt = load_ground_truth(
        GROUND_TRUTH_FILE
    )

    # -----------------------------------------------------
    # Find common timestamp range
    # -----------------------------------------------------

    start_time = max(
        ekf["time"].min(),
        eskf["time"].min(),
        gt["time"].min()
    )

    end_time = min(
        ekf["time"].max(),
        eskf["time"].max(),
        gt["time"].max()
    )

    if end_time <= start_time:
        raise ValueError(
            "The three datasets do not have a valid "
            "overlapping timestamp range. Check timestamp units "
            "and time references."
        )

    # Use EKF timestamps as the common evaluation grid.
    common = ekf[
        (ekf["time"] >= start_time) &
        (ekf["time"] <= end_time)
    ].copy()

    if len(common) < 2:
        raise ValueError(
            "Not enough common EKF timestamps for evaluation."
        )

    time = common["time"].to_numpy()

    elapsed_time = time - time[0]

    print(
        f"\nCommon evaluation samples: {len(time):,}"
    )

    print(
        f"Evaluation duration: "
        f"{elapsed_time[-1]:.2f} seconds"
    )

    # -----------------------------------------------------
    # Interpolate ESKF and ground truth
    # onto the EKF timestamps
    # -----------------------------------------------------

    def interpolate_trajectory(df, prefix):

        source_time = df["time"].to_numpy()

        x = np.interp(
            time,
            source_time,
            df[f"{prefix}_x"].to_numpy()
        )

        y = np.interp(
            time,
            source_time,
            df[f"{prefix}_y"].to_numpy()
        )

        yaw = interpolate_angle(
            source_time,
            df[f"{prefix}_yaw"].to_numpy(),
            time
        )

        return x, y, yaw

    # EKF is already on the evaluation timestamp grid.
    ekf_x = common["ekf_x"].to_numpy()
    ekf_y = common["ekf_y"].to_numpy()
    ekf_yaw = common["ekf_yaw"].to_numpy()

    # Interpolate ESKF.
    eskf_x, eskf_y, eskf_yaw = (
        interpolate_trajectory(
            eskf,
            "eskf"
        )
    )

    # Interpolate ground truth.
    gt_x, gt_y, gt_yaw = (
        interpolate_trajectory(
            gt,
            "gt"
        )
    )

    # -----------------------------------------------------
    # Initial-pose alignment
    # -----------------------------------------------------

    print("\nAligning trajectories to initial ground-truth pose...")

    ekf_x_aligned, ekf_y_aligned, ekf_yaw_aligned = (
        align_trajectory(
            ekf_x,
            ekf_y,
            ekf_yaw,
            gt_x[0],
            gt_y[0],
            gt_yaw[0]
        )
    )

    eskf_x_aligned, eskf_y_aligned, eskf_yaw_aligned = (
        align_trajectory(
            eskf_x,
            eskf_y,
            eskf_yaw,
            gt_x[0],
            gt_y[0],
            gt_yaw[0]
        )
    )

    # -----------------------------------------------------
    # Calculate position and yaw errors
    # -----------------------------------------------------

    print("\nCalculating position and yaw errors...")

    ekf_position_error, ekf_yaw_error = calculate_errors(
        ekf_x_aligned,
        ekf_y_aligned,
        ekf_yaw_aligned,
        gt_x,
        gt_y,
        gt_yaw
    )

    eskf_position_error, eskf_yaw_error = calculate_errors(
        eskf_x_aligned,
        eskf_y_aligned,
        eskf_yaw_aligned,
        gt_x,
        gt_y,
        gt_yaw
    )

    # -----------------------------------------------------
    # Save aligned trajectories
    # -----------------------------------------------------

    print("\nSaving aligned trajectories...")

    aligned = pd.DataFrame({

        "time_s": elapsed_time,

        "gt_x": gt_x,
        "gt_y": gt_y,
        "gt_yaw": gt_yaw,

        "ekf_x_aligned": ekf_x_aligned,
        "ekf_y_aligned": ekf_y_aligned,
        "ekf_yaw_aligned": ekf_yaw_aligned,

        "eskf_x_aligned": eskf_x_aligned,
        "eskf_y_aligned": eskf_y_aligned,
        "eskf_yaw_aligned": eskf_yaw_aligned,

        "ekf_position_error": ekf_position_error,
        "eskf_position_error": eskf_position_error,

        "ekf_yaw_error": ekf_yaw_error,
        "eskf_yaw_error": eskf_yaw_error
    })

    aligned.to_csv(
        OUTPUT_DIR / "aligned_trajectories.csv",
        index=False
    )

    # -----------------------------------------------------
    # Calculate evaluation metrics
    # -----------------------------------------------------

    print("\nCalculating evaluation metrics...")

    ekf_metrics = calculate_metrics(
        "Conventional EKF",
        elapsed_time,
        ekf_position_error,
        ekf_yaw_error,
        ekf_x_aligned,
        ekf_y_aligned,
        ekf_yaw_aligned,
        gt_x,
        gt_y,
        gt_yaw
    )

    eskf_metrics = calculate_metrics(
        "ESKF",
        elapsed_time,
        eskf_position_error,
        eskf_yaw_error,
        eskf_x_aligned,
        eskf_y_aligned,
        eskf_yaw_aligned,
        gt_x,
        gt_y,
        gt_yaw
    )

    metrics = pd.DataFrame([
        ekf_metrics,
        eskf_metrics
    ])

    metrics.to_csv(
        OUTPUT_DIR / "evaluation_metrics.csv",
        index=False
    )

    # -----------------------------------------------------
    # Generate plots
    # -----------------------------------------------------

    print("\nGenerating plots...")

    plot_trajectory(aligned)

    plot_position_error(aligned)

    plot_yaw_error(aligned)

    # -----------------------------------------------------
    # Display results
    # -----------------------------------------------------

    print("\n" + "=" * 75)
    print("EVALUATION RESULTS")
    print("=" * 75)

    print(
        metrics.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\n" + "=" * 75)
    print("ANALYSIS COMPLETE")
    print("=" * 75)

    print(
        "\nOutput directory:",
        OUTPUT_DIR.resolve()
    )


if __name__ == "__main__":
    main()
