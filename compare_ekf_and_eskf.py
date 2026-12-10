
"""
Northeastern University
EECE 5550 - Mobile Robotics

slide3.py

Slide 3: Overall Localization Comparison

Compare:
    1. NCLT Ground Truth
    2. Wheel Odometry
    3. Odometry + IMU Euler Yaw
    4. Conventional EKF

Input files:
    ekf_results.csv
    nclt_dataset/ground_truth/groundtruth_2012-09-28.csv
    nclt_dataset/sensor_data/2012-09-28/ms25_euler.csv

The EKF result file is also used to obtain the wheel-odometry
trajectory (odom_x, odom_y, odom_psi).

Outputs:
    slide3_results/
        evaluation_metrics.csv
        aligned_trajectories.csv
        trajectory_comparison.png
        position_error.png

Important:
    The IMU Euler Yaw baseline uses wheel-odometry distance
    increments and IMU yaw to estimate its 2D trajectory.

    It is NOT standalone IMU position integration.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

EKF_FILE = Path("ekf_results.csv")

GROUND_TRUTH_FILE = Path(
    "nclt_dataset/ground_truth/groundtruth_2012-09-28.csv"
)

IMU_FILE = Path(
    "nclt_dataset/sensor_data/2012-09-28/ms25_euler.csv"
)

OUTPUT_DIR = Path("slide3_results")

# Maximum number of points displayed in trajectory plots.
# Metrics are still calculated using the full evaluation data.
MAX_PLOT_POINTS = 12000

# Ground truth CSV column indices.
# NCLT ground truth has no header.
GT_TIME_COL = 0
GT_X_COL = 1
GT_Y_COL = 2
GT_YAW_COL = 6


# ============================================================
# GENERAL UTILITIES
# ============================================================

def check_file(path):
    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {path.resolve()}"
        )


def wrap_angle(angle):
    """Wrap angles to [-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def convert_timestamp_to_seconds(values):
    """
    Convert timestamps to seconds.

    NCLT timestamps are normally in microseconds.
    This also supports millisecond and second timestamps.
    """
    values = pd.to_numeric(values, errors="coerce").astype(float)

    median_value = np.nanmedian(np.abs(values))

    if median_value > 1e14:
        return values / 1e6

    if median_value > 1e11:
        return values / 1e3

    return values


def clean_dataframe(df, required_columns):
    """Remove invalid rows and sort by timestamp."""

    df = df.replace([np.inf, -np.inf], np.nan)

    df = df.dropna(subset=required_columns)

    df = df.sort_values("time")

    df = df.drop_duplicates(
        subset="time",
        keep="last"
    )

    return df.reset_index(drop=True)


def find_column(df, candidates):
    """Find a column using possible column names."""

    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise ValueError(
        f"Could not find any of these columns: {candidates}\n"
        f"Available columns: {list(df.columns)}"
    )


# ============================================================
# LOAD EKF RESULTS AND WHEEL ODOMETRY
# ============================================================

def load_ekf_and_odometry(file_path):

    check_file(file_path)

    df = pd.read_csv(file_path)

    time_col = find_column(
        df,
        ["utime", "timestamp", "time", "time_s"]
    )

    odom_x_col = find_column(
        df,
        ["odom_x"]
    )

    odom_y_col = find_column(
        df,
        ["odom_y"]
    )

    odom_yaw_col = find_column(
        df,
        ["odom_psi", "odom_yaw"]
    )

    ekf_x_col = find_column(
        df,
        ["ekf_x"]
    )

    ekf_y_col = find_column(
        df,
        ["ekf_y"]
    )

    ekf_yaw_col = find_column(
        df,
        ["ekf_psi", "ekf_yaw"]
    )

    result = pd.DataFrame({
        "time": convert_timestamp_to_seconds(df[time_col]),

        "odom_x": pd.to_numeric(
            df[odom_x_col], errors="coerce"
        ),

        "odom_y": pd.to_numeric(
            df[odom_y_col], errors="coerce"
        ),

        "odom_yaw": pd.to_numeric(
            df[odom_yaw_col], errors="coerce"
        ),

        "ekf_x": pd.to_numeric(
            df[ekf_x_col], errors="coerce"
        ),

        "ekf_y": pd.to_numeric(
            df[ekf_y_col], errors="coerce"
        ),

        "ekf_yaw": pd.to_numeric(
            df[ekf_yaw_col], errors="coerce"
        )
    })

    result = clean_dataframe(
        result,
        [
            "time",
            "odom_x",
            "odom_y",
            "odom_yaw",
            "ekf_x",
            "ekf_y",
            "ekf_yaw"
        ]
    )

    if len(result) < 2:
        raise ValueError("Not enough valid EKF/odometry samples.")

    print(
        f"Loaded EKF and Odometry: {len(result):,} samples"
    )

    return result


# ============================================================
# LOAD GROUND TRUTH
# ============================================================

def load_ground_truth(file_path):

    check_file(file_path)

    # NCLT ground truth does not contain a header row.
    df = pd.read_csv(file_path, header=None)

    if df.shape[1] < 7:
        raise ValueError(
            "Ground-truth CSV must contain at least 7 columns."
        )

    result = pd.DataFrame({
        "time": convert_timestamp_to_seconds(
            df.iloc[:, GT_TIME_COL]
        ),

        "gt_x": pd.to_numeric(
            df.iloc[:, GT_X_COL], errors="coerce"
        ),

        "gt_y": pd.to_numeric(
            df.iloc[:, GT_Y_COL], errors="coerce"
        ),

        "gt_yaw": pd.to_numeric(
            df.iloc[:, GT_YAW_COL], errors="coerce"
        )
    })

    result = clean_dataframe(
        result,
        ["time", "gt_x", "gt_y", "gt_yaw"]
    )

    if len(result) < 2:
        raise ValueError("Not enough valid ground-truth samples.")

    print(
        f"Loaded Ground Truth: {len(result):,} samples"
    )

    return result


# ============================================================
# LOAD IMU EULER ANGLES
# ============================================================

def load_imu_euler(file_path):

    check_file(file_path)

    # Read without assuming whether the file has a header.
    raw = pd.read_csv(file_path, header=None)

    first_row = raw.iloc[0]

    first_row_is_header = any(
        pd.isna(pd.to_numeric(value, errors="coerce"))
        for value in first_row
    )

    if first_row_is_header:

        raw.columns = [
            str(value).strip().lower()
            for value in first_row
        ]

        raw = raw.iloc[1:].reset_index(drop=True)

        time_col = find_column(
            raw,
            ["utime", "timestamp", "time", "time_s"]
        )

        yaw_col = find_column(
            raw,
            ["yaw", "euler_yaw", "heading", "psi"]
        )

        time_values = raw[time_col]
        yaw_values = raw[yaw_col]

    else:
        # Assumed headerless NCLT Euler format:
        # timestamp, roll, pitch, yaw
        if raw.shape[1] < 4:
            raise ValueError(
                "Headerless IMU Euler CSV must have at least "
                "4 columns: timestamp, roll, pitch, yaw."
            )

        time_values = raw.iloc[:, 0]
        yaw_values = raw.iloc[:, 3]

    result = pd.DataFrame({
        "time": convert_timestamp_to_seconds(time_values),

        "imu_yaw": pd.to_numeric(
            yaw_values,
            errors="coerce"
        )
    })

    result = clean_dataframe(
        result,
        ["time", "imu_yaw"]
    )

    if len(result) < 2:
        raise ValueError("Not enough valid IMU Euler samples.")

    # Convert degrees to radians if the data appears to be degrees.
    yaw_max = np.nanmax(np.abs(result["imu_yaw"]))

    if yaw_max > (2.0 * np.pi + 0.1):
        if yaw_max <= 360.0:
            result["imu_yaw"] = np.deg2rad(
                result["imu_yaw"]
            )
        else:
            raise ValueError(
                "IMU yaw values do not look like radians or degrees. "
                "Check the IMU CSV format."
            )

    # Unwrap yaw to avoid discontinuities at +/- pi.
    result["imu_yaw"] = np.unwrap(
        result["imu_yaw"].to_numpy()
    )

    print(
        f"Loaded IMU Euler: {len(result):,} samples"
    )

    return result


# ============================================================
# INTERPOLATION
# ============================================================

def interpolate_to_time(source, target_time, column):

    return np.interp(
        target_time,
        source["time"].to_numpy(),
        source[column].to_numpy()
    )


def interpolate_yaw(source, target_time, column):

    yaw = np.unwrap(
        source[column].to_numpy()
    )

    return np.interp(
        target_time,
        source["time"].to_numpy(),
        yaw
    )


# ============================================================
# INITIAL-POSE ALIGNMENT
# ============================================================

def align_trajectory(x, y, yaw, gt_x, gt_y, gt_yaw):
    """
    Align an estimated trajectory to the initial ground-truth pose.

    This applies:
        1. Initial heading rotation.
        2. Initial position translation.

    It does NOT optimize the full trajectory.
    """

    rotation_angle = gt_yaw[0] - yaw[0]

    cos_angle = np.cos(rotation_angle)
    sin_angle = np.sin(rotation_angle)

    x0 = x[0]
    y0 = y[0]

    dx = x - x0
    dy = y - y0

    aligned_x = (
        cos_angle * dx - sin_angle * dy + gt_x[0]
    )

    aligned_y = (
        sin_angle * dx + cos_angle * dy + gt_y[0]
    )

    aligned_yaw = wrap_angle(
        yaw + rotation_angle
    )

    return aligned_x, aligned_y, aligned_yaw


# ============================================================
# CREATE ODOMETRY + IMU YAW TRAJECTORY
# ============================================================

def create_imu_yaw_trajectory(
    time,
    odom_x,
    odom_y,
    odom_yaw,
    imu_yaw
):
    """
    Construct a 2D trajectory using:

        - Wheel odometry displacement magnitude
        - IMU Euler yaw for movement direction

    The signed odometry displacement is projected along the
    midpoint odometry heading, then integrated along IMU yaw.

    This creates an odometry + IMU heading baseline.
    """

    n = len(time)

    imu_x = np.zeros(n)
    imu_y = np.zeros(n)

    if n < 2:
        return imu_x, imu_y

    dx = np.diff(odom_x)
    dy = np.diff(odom_y)

    odom_yaw_mid = (
        odom_yaw[:-1] + odom_yaw[1:]
    ) / 2.0

    # Signed forward displacement from odometry.
    distance_increment = (
        dx * np.cos(odom_yaw_mid)
        + dy * np.sin(odom_yaw_mid)
    )

    imu_yaw_mid = (
        imu_yaw[:-1] + imu_yaw[1:]
    ) / 2.0

    imu_x[1:] = np.cumsum(
        distance_increment * np.cos(imu_yaw_mid)
    )

    imu_y[1:] = np.cumsum(
        distance_increment * np.sin(imu_yaw_mid)
    )

    return imu_x, imu_y


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    name,
    x,
    y,
    yaw,
    gt_x,
    gt_y,
    gt_yaw
):

    position_error = np.sqrt(
        (x - gt_x) ** 2
        + (y - gt_y) ** 2
    )

    yaw_error = wrap_angle(
        yaw - gt_yaw
    )

    ate_rmse = np.sqrt(
        np.mean(position_error ** 2)
    )

    ate_mae = np.mean(position_error)

    final_position_error = position_error[-1]

    estimated_distance = np.sum(
        np.sqrt(
            np.diff(x) ** 2
            + np.diff(y) ** 2
        )
    )

    if estimated_distance > 0:
        drift_rate = (
            final_position_error / estimated_distance
        ) * 100.0
    else:
        drift_rate = np.nan

    yaw_rmse_deg = np.rad2deg(
        np.sqrt(np.mean(yaw_error ** 2))
    )

    return {
        "Trajectory": name,
        "ATE RMSE (m)": ate_rmse,
        "ATE MAE (m)": ate_mae,
        "Final Position Error (m)": final_position_error,
        "Final Drift Rate (%)": drift_rate,
        "Yaw RMSE (deg)": yaw_rmse_deg
    }, position_error, yaw_error


# ============================================================
# PLOTTING
# ============================================================

def get_plot_indices(length):

    if length <= MAX_PLOT_POINTS:
        return np.arange(length)

    return np.linspace(
        0,
        length - 1,
        MAX_PLOT_POINTS,
        dtype=int
    )


def plot_trajectories(df, output_file):

    indices = get_plot_indices(len(df))

    plt.figure(figsize=(11, 8))

    plt.plot(
        df["gt_x"].iloc[indices],
        df["gt_y"].iloc[indices],
        label="Ground Truth",
        linewidth=2.5
    )

    plt.plot(
        df["odom_x_aligned"].iloc[indices],
        df["odom_y_aligned"].iloc[indices],
        label="Wheel Odometry",
        linewidth=1.2,
        alpha=0.85
    )

    plt.plot(
        df["imu_x_aligned"].iloc[indices],
        df["imu_y_aligned"].iloc[indices],
        label="Odometry + IMU Yaw",
        linewidth=1.2,
        alpha=0.85
    )

    plt.plot(
        df["ekf_x_aligned"].iloc[indices],
        df["ekf_y_aligned"].iloc[indices],
        label="Conventional EKF",
        linewidth=1.4
    )

    plt.xlabel("X Position (m)")
    plt.ylabel("Y Position (m)")

    plt.title(
        "Overall Localization Trajectory Comparison"
    )

    plt.axis("equal")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {output_file}")


def plot_position_errors(df, output_file):

    plt.figure(figsize=(12, 6))

    plt.plot(
        df["time"],
        df["odom_position_error"],
        label="Wheel Odometry",
        linewidth=1.0
    )

    plt.plot(
        df["time"],
        df["imu_position_error"],
        label="Odometry + IMU Yaw",
        linewidth=1.0
    )

    plt.plot(
        df["time"],
        df["ekf_position_error"],
        label="Conventional EKF",
        linewidth=1.0
    )

    plt.xlabel("Time (s)")
    plt.ylabel("Position Error (m)")

    plt.title("Position Error Compared with Ground Truth")

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Saved: {output_file}")


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nLoading input data...\n")

    filter_data = load_ekf_and_odometry(EKF_FILE)

    ground_truth = load_ground_truth(
        GROUND_TRUTH_FILE
    )

    imu_data = load_imu_euler(
        IMU_FILE
    )

    # --------------------------------------------------------
    # Determine common evaluation time range.
    # --------------------------------------------------------

    start_time = max(
        filter_data["time"].min(),
        ground_truth["time"].min(),
        imu_data["time"].min()
    )

    end_time = min(
        filter_data["time"].max(),
        ground_truth["time"].max(),
        imu_data["time"].max()
    )

    if end_time <= start_time:
        raise ValueError(
            "The EKF, odometry, IMU, and ground-truth "
            "datasets do not have an overlapping time range."
        )

    # Use EKF timestamps as the common evaluation grid.
    common_time = filter_data.loc[
        (filter_data["time"] >= start_time)
        & (filter_data["time"] <= end_time),
        "time"
    ].to_numpy()

    if len(common_time) < 2:
        raise ValueError(
            "Not enough common timestamps for comparison."
        )

    print(
        f"\nCommon evaluation samples: {len(common_time):,}"
    )

    print(
        f"Evaluation time range: "
        f"{common_time[0]:.3f} to {common_time[-1]:.3f} seconds"
    )

    # --------------------------------------------------------
    # Interpolate all trajectories onto the same timestamps.
    # --------------------------------------------------------

    odom_x = interpolate_to_time(
        filter_data, common_time, "odom_x"
    )

    odom_y = interpolate_to_time(
        filter_data, common_time, "odom_y"
    )

    odom_yaw = interpolate_yaw(
        filter_data, common_time, "odom_yaw"
    )

    ekf_x = interpolate_to_time(
        filter_data, common_time, "ekf_x"
    )

    ekf_y = interpolate_to_time(
        filter_data, common_time, "ekf_y"
    )

    ekf_yaw = interpolate_yaw(
        filter_data, common_time, "ekf_yaw"
    )

    imu_yaw = interpolate_yaw(
        imu_data, common_time, "imu_yaw"
    )

    gt_x = interpolate_to_time(
        ground_truth, common_time, "gt_x"
    )

    gt_y = interpolate_to_time(
        ground_truth, common_time, "gt_y"
    )

    gt_yaw = interpolate_yaw(
        ground_truth, common_time, "gt_yaw"
    )

    # --------------------------------------------------------
    # Create the IMU yaw trajectory using odometry distance.
    # --------------------------------------------------------

    imu_x, imu_y = create_imu_yaw_trajectory(
        common_time,
        odom_x,
        odom_y,
        odom_yaw,
        imu_yaw
    )

    # --------------------------------------------------------
    # Align all estimates to the initial ground-truth pose.
    # --------------------------------------------------------

    (
        odom_x_aligned,
        odom_y_aligned,
        odom_yaw_aligned
    ) = align_trajectory(
        odom_x,
        odom_y,
        odom_yaw,
        gt_x,
        gt_y,
        gt_yaw
    )

    (
        imu_x_aligned,
        imu_y_aligned,
        imu_yaw_aligned
    ) = align_trajectory(
        imu_x,
        imu_y,
        imu_yaw,
        gt_x,
        gt_y,
        gt_yaw
    )

    (
        ekf_x_aligned,
        ekf_y_aligned,
        ekf_yaw_aligned
    ) = align_trajectory(
        ekf_x,
        ekf_y,
        ekf_yaw,
        gt_x,
        gt_y,
        gt_yaw
    )

    # --------------------------------------------------------
    # Calculate evaluation metrics.
    # --------------------------------------------------------

    odom_metrics, odom_error, odom_yaw_error = (
        calculate_metrics(
            "Wheel Odometry",
            odom_x_aligned,
            odom_y_aligned,
            odom_yaw_aligned,
            gt_x,
            gt_y,
            gt_yaw
        )
    )

    imu_metrics, imu_error, imu_yaw_error = (
        calculate_metrics(
            "Odometry + IMU Yaw",
            imu_x_aligned,
            imu_y_aligned,
            imu_yaw_aligned,
            gt_x,
            gt_y,
            gt_yaw
        )
    )

    ekf_metrics, ekf_error, ekf_yaw_error = (
        calculate_metrics(
            "Conventional EKF",
            ekf_x_aligned,
            ekf_y_aligned,
            ekf_yaw_aligned,
            gt_x,
            gt_y,
            gt_yaw
        )
    )

    metrics = pd.DataFrame([
        odom_metrics,
        imu_metrics,
        ekf_metrics
    ])

    # --------------------------------------------------------
    # Save aligned trajectories and errors.
    # --------------------------------------------------------

    aligned = pd.DataFrame({
        "time": common_time,

        "gt_x": gt_x,
        "gt_y": gt_y,
        "gt_yaw": gt_yaw,

        "odom_x_aligned": odom_x_aligned,
        "odom_y_aligned": odom_y_aligned,
        "odom_yaw_aligned": odom_yaw_aligned,

        "imu_x_aligned": imu_x_aligned,
        "imu_y_aligned": imu_y_aligned,
        "imu_yaw_aligned": imu_yaw_aligned,

        "ekf_x_aligned": ekf_x_aligned,
        "ekf_y_aligned": ekf_y_aligned,
        "ekf_yaw_aligned": ekf_yaw_aligned,

        "odom_position_error": odom_error,
        "imu_position_error": imu_error,
        "ekf_position_error": ekf_error,

        "odom_yaw_error_deg": np.rad2deg(
            odom_yaw_error
        ),

        "imu_yaw_error_deg": np.rad2deg(
            imu_yaw_error
        ),

        "ekf_yaw_error_deg": np.rad2deg(
            ekf_yaw_error
        )
    })

    metrics_file = OUTPUT_DIR / "evaluation_metrics.csv"

    aligned_file = OUTPUT_DIR / "aligned_trajectories.csv"

    metrics.to_csv(
        metrics_file,
        index=False
    )

    aligned.to_csv(
        aligned_file,
        index=False
    )

    print(f"\nSaved: {metrics_file}")
    print(f"Saved: {aligned_file}")

    # --------------------------------------------------------
    # Generate plots.
    # --------------------------------------------------------

    plot_trajectories(
        aligned,
        OUTPUT_DIR / "trajectory_comparison.png"
    )

    plot_position_errors(
        aligned,
        OUTPUT_DIR / "position_error.png"
    )

    # --------------------------------------------------------
    # Print presentation summary.
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("SLIDE 3: OVERALL LOCALIZATION COMPARISON")
    print("=" * 75)

    print(
        metrics.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\n" + "=" * 75)
    print("OUTPUT FILES")
    print("=" * 75)

    print(f"1. {metrics_file}")
    print(f"2. {aligned_file}")
    print(f"3. {OUTPUT_DIR / 'trajectory_comparison.png'}")
    print(f"4. {OUTPUT_DIR / 'position_error.png'}")

    print("\nComparison completed successfully.")


if __name__ == "__main__":
    main()
