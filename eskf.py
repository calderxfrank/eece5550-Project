"""
Northeastern University
EECE 5550 - Mobile Robotics

eskf.py

Error-State Kalman Filter for mobile robot state estimation.

Uses:
    - Odometry for planar position and heading propagation
    - IMU Euler angles for attitude measurements
    - IMU angular rates for angular-rate measurements
    - Quaternion nominal attitude
    - 8-dimensional error state

Error-state ordering:
    [dx, dy, dtheta_x, dtheta_y, dtheta_z, dp, dq, dr]

Quaternion convention:
    [w, x, y, z]

Attitude error convention:
    q_true = q_nominal * delta_q

Usage:
    python eskf.py
    python eskf.py --print odometry

Output:
    eskf_results.csv
    eskf_trajectory.png
"""
import argparse
import csv
import math
import time
import threading

import numpy as np
import matplotlib.pyplot as plt

from ekf import (
    STREAM_PORTS,
    OdometryRecord,
    ImuRecord,
    ImuEulerRecord,
    _build_readers,
    _wrap_angle,
)

# ============================================================
# Quaternion utilities
# ============================================================

def quat_normalize(q):
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)

    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])

    return q / norm

def quat_conjugate(q):
    w, x, y, z = q
    return np.array([w, -x, -y, -z])

def quat_multiply(q1, q2):
    """Hamilton quaternion multiplication."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2

    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])

def quat_from_euler(roll, pitch, yaw):
    """Convert roll, pitch, yaw to quaternion."""
    cr = math.cos(roll / 2.0)
    sr = math.sin(roll / 2.0)
    cp = math.cos(pitch / 2.0)
    sp = math.sin(pitch / 2.0)
    cy = math.cos(yaw / 2.0)
    sy = math.sin(yaw / 2.0)

    q = np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])

    return quat_normalize(q)

def quat_to_euler(q):
    """Convert quaternion to roll, pitch, yaw."""
    w, x, y, z = quat_normalize(q)

    sin_roll = 2.0 * (w*x + y*z)
    cos_roll = 1.0 - 2.0 * (x*x + y*y)
    roll = math.atan2(sin_roll, cos_roll)

    sin_pitch = 2.0 * (w*y - z*x)
    sin_pitch = max(-1.0, min(1.0, sin_pitch))
    pitch = math.asin(sin_pitch)

    sin_yaw = 2.0 * (w*z + x*y)
    cos_yaw = 1.0 - 2.0 * (y*y + z*z)
    yaw = math.atan2(sin_yaw, cos_yaw)

    return roll, pitch, yaw

def quat_from_rotvec(rotvec):
    """
    Convert a rotation vector into a quaternion.

    The rotation vector represents a small 3D attitude error.
    """
    rotvec = np.asarray(rotvec, dtype=float)
    angle = np.linalg.norm(rotvec)

    if angle < 1e-12:
        return quat_normalize(np.array([
            1.0,
            0.5 * rotvec[0],
            0.5 * rotvec[1],
            0.5 * rotvec[2],
        ]))

    axis = rotvec / angle
    half_angle = angle / 2.0

    return np.array([
        math.cos(half_angle),
        axis[0] * math.sin(half_angle),
        axis[1] * math.sin(half_angle),
        axis[2] * math.sin(half_angle),
    ])

def quat_to_rotvec(q):
    """Convert a unit quaternion into its rotation vector."""
    q = quat_normalize(q)

    if q[0] < 0.0:
        q = -q

    w = np.clip(q[0], -1.0, 1.0)
    vector = q[1:]
    vector_norm = np.linalg.norm(vector)

    if vector_norm < 1e-12:
        return 2.0 * vector

    angle = 2.0 * math.atan2(vector_norm, w)

    return angle * vector / vector_norm

def skew(v):
    """Skew-symmetric matrix."""
    x, y, z = v

    return np.array([
        [0.0, -z, y],
        [z, 0.0, -x],
        [-y, x, 0.0],
    ])

class ErrorStateKalmanFilter:
    # Error-state indices: [dx, dy, dtheta_x, dtheta_y, dtheta_z, dp, dq, dr]
    _IX = 0
    _IY = 1
    _ITHETA_X = 2
    _ITHETA_Y = 3
    _ITHETA_Z = 4
    _IP = 5
    _IQ = 6
    _IR = 7

    # --------------------------------------------------------
    # Process noise
    # --------------------------------------------------------

    # Odometry forward velocity uncertainty (m/s)
    _SIGMA_V = 0.05

    # Odometry heading increment uncertainty (rad)
    _SIGMA_DPSI = 0.005

    # Attitude process noise
    _SIGMA_THETA_X = 1e-4
    _SIGMA_THETA_Y = 1e-4

    # Angular-rate random-walk noise
    _SIGMA_P = 1e-3
    _SIGMA_Q = 1e-3
    _SIGMA_R = 1e-3

    # --------------------------------------------------------
    # Measurement noise
    # --------------------------------------------------------
    _SIGMA_MEAS_PHI = 0.01
    _SIGMA_MEAS_THETA = 0.01
    _SIGMA_MEAS_PSI = 0.05

    _SIGMA_MEAS_P = 0.05
    _SIGMA_MEAS_Q = 0.05
    _SIGMA_MEAS_R = 0.05

    _JACOBIAN_EPS = 1e-6

    def __init__(self, output_csv="eskf_results.csv"):
        self._lock = threading.Lock()

        # Nominal state
        self._position = None
        self._quaternion = None
        self._rates = None

        # Error-state covariance
        self._P = None

        # Previous odometry record
        self._prev_odom = None

        # Latest IMU records
        self._last_imu = None
        self._last_imu_euler = None

        self._closed = False
        self._csv_file = open(output_csv, "w", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow([
            "utime",
            "odom_x", "odom_y", "odom_z",
            "odom_phi", "odom_theta", "odom_psi",
            "corr_x", "corr_y",
            "corr_phi", "corr_theta", "corr_psi",
            "eskf_x", "eskf_y",
            "eskf_phi", "eskf_theta", "eskf_psi",
            "pos_error_m",
        ])

        self._odom_traj = []
        self._eskf_traj = []

        print("ESKF initialized.")

    # ========================================================
    # Nominal state utilities
    # ========================================================
    def _get_euler(self):
        return quat_to_euler(self._quaternion)

    def _initialize(self, record: OdometryRecord):
        self._position = np.array([
            record.x,
            record.y,
        ], dtype=float)
        self._quaternion = quat_from_euler(
            record.roll,
            record.pitch,
            record.heading,
        )
        self._rates = np.zeros(3, dtype=float)
        self._P = np.diag([
            1e-4,  # dx
            1e-4,  # dy
            1e-4,  # dtheta_x
            1e-4,  # dtheta_y
            1e-4,  # dtheta_z
            1.0,   # dp
            1.0,   # dq
            1.0,   # dr
        ])

        self._prev_odom = record
        print("ESKF initialized at x=%.3f y=%.3f psi=%.3f" % (record.x, record.y, record.heading))

    @staticmethod
    def _propagate_nominal(position, quaternion, rates, vc, delta_psi, dt):
        """
        Propagate the nominal state.

        This retains the same basic motion model as the existing
        EKF implementation:

            x_dot = v cos(yaw)
            y_dot = v sin(yaw)

        Roll and pitch use the body angular-rate equations.
        Yaw is incremented using the odometry heading change.
        """
        position = np.asarray(position, dtype=float)
        quaternion = quat_normalize(quaternion)
        rates = np.asarray(rates, dtype=float)

        roll, pitch, yaw = quat_to_euler(quaternion)
        p, q, r = rates

        max_pitch = math.pi / 2.0 - 1e-4
        pitch = max(-max_pitch, min(max_pitch, pitch))

        cos_roll = math.cos(roll)
        sin_roll = math.sin(roll)
        tan_pitch = math.tan(pitch)

        phi_dot = (p + q * sin_roll * tan_pitch + r * cos_roll * tan_pitch)
        theta_dot = (q * cos_roll - r * sin_roll)

        x_new = position[0] + vc * math.cos(yaw) * dt
        y_new = position[1] + vc * math.sin(yaw) * dt

        roll_new = roll + phi_dot * dt
        pitch_new = pitch + theta_dot * dt
        yaw_new = yaw + delta_psi
        quaternion_new = quat_from_euler(roll_new, pitch_new, yaw_new)

        return (
            np.array([x_new, y_new], dtype=float),
            quaternion_new,
            rates.copy(),
        )

    @staticmethod
    def _apply_error(position, quaternion, rates, error):
        """
        Inject a hypothetical error into a nominal state.

        Right-multiplicative attitude error:

            q_perturbed = q_nominal * Exp(dtheta)
        """
        position_perturbed = (np.asarray(position, dtype=float) + error[0:2])
        delta_q = quat_from_rotvec(error[2:5])
        quaternion_perturbed = quat_normalize(quat_multiply(quaternion, delta_q))
        rates_perturbed = (np.asarray(rates, dtype=float) + error[5:8])

        return position_perturbed, quaternion_perturbed, rates_perturbed

    @staticmethod
    def _state_difference(position_reference, quaternion_reference, rates_reference, position_other, quaternion_other, rates_other):
        """
        Express the difference between two states in the
        right-multiplicative error-state convention.
        """
        delta_position = np.asarray(position_other) - np.asarray(position_reference)
        relative_quaternion = quat_multiply(quat_conjugate(quaternion_reference), quaternion_other,)
        delta_attitude = quat_to_rotvec(relative_quaternion)
        delta_rates = np.asarray(rates_other) - np.asarray(rates_reference)

        return np.concatenate([delta_position, delta_attitude, delta_rates])

    # ========================================================
    # Numerical Jacobians
    # ========================================================

    def _calculate_transition_jacobian(self, position, quaternion, rates, vc, delta_psi, dt):
        """
        Numerically calculate the error-state transition Jacobian.

        This avoids mixing an Euler-angle Jacobian with a
        quaternion multiplicative error representation.
        """
        eps = self._JACOBIAN_EPS

        position_nom, quaternion_nom, rates_nom = (
            self._propagate_nominal(
                position,
                quaternion,
                rates,
                vc,
                delta_psi,
                dt,
            )
        )
        F = np.zeros((8, 8))

        for i in range(8):
            error_plus = np.zeros(8)
            error_minus = np.zeros(8)
            error_plus[i] = eps
            error_minus[i] = -eps

            state_plus = self._apply_error(position, quaternion, rates, error_plus)
            state_minus = self._apply_error(position, quaternion, rates, error_minus)
            propagated_plus = self._propagate_nominal(*state_plus, vc, delta_psi, dt)
            propagated_minus = self._propagate_nominal(*state_minus, vc, delta_psi, dt)
            difference_plus = self._state_difference(position_nom, quaternion_nom, rates_nom, *propagated_plus)
            difference_minus = self._state_difference(position_nom, quaternion_nom, rates_nom, *propagated_minus)

            F[:, i] = (difference_plus - difference_minus) / (2.0 * eps)

        return F, position_nom, quaternion_nom, rates_nom

    def _calculate_control_jacobian(self, position, quaternion, rates, vc, delta_psi, dt):
        """
        Numerical Jacobian with respect to:

            control[0] = forward velocity
            control[1] = odometry heading increment
        """
        eps = self._JACOBIAN_EPS
        position_nom, quaternion_nom, rates_nom = self._propagate_nominal(position, quaternion, rates, vc, delta_psi, dt)
        G = np.zeros((8, 2))

        for i in range(2):
            if i == 0:
                plus = self._propagate_nominal(position, quaternion, rates, vc + eps, delta_psi, dt)
                minus = self._propagate_nominal(position, quaternion, rates, vc - eps, delta_psi, dt)

            else:
                plus = self._propagate_nominal(position, quaternion, rates, vc, delta_psi + eps, dt)
                minus = self._propagate_nominal(position, quaternion, rates, vc, delta_psi - eps, dt)

            difference_plus = self._state_difference(position_nom, quaternion_nom, rates_nom, *plus)
            difference_minus = self._state_difference(position_nom, quaternion_nom, rates_nom, *minus)
            G[:, i] = (difference_plus - difference_minus) / (2.0 * eps)

        return G

    def _predict(self, vc, delta_psi, dt):
        position = self._position
        quaternion = self._quaternion
        rates = self._rates

        F, position_new, quaternion_new, rates_new = self._calculate_transition_jacobian(position, quaternion, rates, vc, delta_psi, dt)
        G = self._calculate_control_jacobian(position, quaternion, rates, vc, delta_psi, dt)

        # Control noise: forward velocity and heading increment.
        Q_control = np.diag([self._SIGMA_V**2, self._SIGMA_DPSI**2])

        # Additional continuous-time process noise. discretized approximately by multiplying by dt.
        Q_extra = np.diag([
            0.0,
            0.0,
            self._SIGMA_THETA_X**2 * dt,
            self._SIGMA_THETA_Y**2 * dt,
            0.0,
            self._SIGMA_P**2 * dt,
            self._SIGMA_Q**2 * dt,
            self._SIGMA_R**2 * dt,
        ])

        Q = G @ Q_control @ G.T + Q_extra
        self._P = F @ self._P @ F.T + Q
        self._P = 0.5 * (self._P + self._P.T)
        self._position = position_new
        self._quaternion = quaternion_new
        self._rates = rates_new

    def _calculate_euler_measurement_jacobian(self):
        """
        Numerically calculate the Euler-angle measurement
        Jacobian with respect to the right-multiplicative
        quaternion error.
        """
        eps = self._JACOBIAN_EPS
        H = np.zeros((3, 8))

        for i in range(3):
            error_plus = np.zeros(8)
            error_minus = np.zeros(8)
            error_plus[2 + i] = eps
            error_minus[2 + i] = -eps
            state_plus = self._apply_error(self._position, self._quaternion, self._rates, error_plus)
            state_minus = self._apply_error(self._position, self._quaternion, self._rates, error_minus)
            euler_plus = quat_to_euler(state_plus[1])
            euler_minus = quat_to_euler(state_minus[1])

            for j in range(3):
                difference = _wrap_angle(euler_plus[j] - euler_minus[j])
                H[j, 2 + i] = difference / (2.0 * eps)

        return H

    # ========================================================
    # Measurement updates
    # ========================================================
    def _update_euler(self, rec: ImuEulerRecord):
        predicted_euler = self._get_euler()
        measured_euler = np.array([rec.roll, rec.pitch, rec.heading])
        innovation = np.array([
            _wrap_angle(measured_euler[i] - predicted_euler[i])
            for i in range(3)
        ])

        H = self._calculate_euler_measurement_jacobian()
        R = np.diag([
            self._SIGMA_MEAS_PHI**2,
            self._SIGMA_MEAS_THETA**2,
            self._SIGMA_MEAS_PSI**2,
        ])
        self._measurement_update(H, R, innovation)

    def _update_rates(self, rec: ImuRecord):
        H = np.zeros((3, 8))
        H[0, self._IP] = 1.0
        H[1, self._IQ] = 1.0
        H[2, self._IR] = 1.0
        R = np.diag([
            self._SIGMA_MEAS_P**2,
            self._SIGMA_MEAS_Q**2,
            self._SIGMA_MEAS_R**2,
        ])

        innovation = np.array([
            rec.p - self._rates[0],
            rec.q - self._rates[1],
            rec.r - self._rates[2],
        ])

        self._measurement_update(H, R, innovation)

    # ========================================================
    # Error-state measurement update
    # ========================================================
    def _measurement_update(self, H, R, innovation):
        P = self._P
        S = H @ P @ H.T + R
        K = np.linalg.solve(S, H @ P).T
        delta_x = K @ innovation

        I = np.eye(8)
        IKH = I - K @ H
        P_updated = (IKH @ P @ IKH.T + K @ R @ K.T)

        # Inject the estimated error into the nominal state.
        self._position += delta_x[0:2]
        delta_theta = delta_x[2:5]
        delta_q = quat_from_rotvec(delta_theta)

        # Right-multiplicative error injection.
        self._quaternion = quat_normalize(quat_multiply(self._quaternion, delta_q))
        self._rates += delta_x[5:8]

        G_reset = np.eye(8)
        G_reset[2:5, 2:5] = (np.eye(3) - 0.5 * skew(delta_theta))

        self._P = (G_reset @ P_updated @ G_reset.T)
        self._P = 0.5 * (self._P + self._P.T)

    # ========================================================
    # Incoming sensor data
    # ========================================================
    def update_odometry(self, record: OdometryRecord):
        with self._lock:
            if self._closed:
                return

            if self._position is None:
                self._initialize(record)
                return

            dt = (record.utime - self._prev_odom.utime) / 1e6

            if dt <= 0:
                return

            dx = record.x - self._prev_odom.x
            dy = record.y - self._prev_odom.y
            distance = math.sqrt(dx**2 + dy**2)
            vc = distance / dt
            delta_psi = _wrap_angle(record.heading - self._prev_odom.heading)
            self._predict(vc, delta_psi, dt)

            if self._last_imu_euler is not None:
                self._update_euler(self._last_imu_euler)
                self._last_imu_euler = None

            if self._last_imu is not None:
                self._update_rates(self._last_imu)
                self._last_imu = None

            roll, pitch, yaw = self._get_euler()

            # Differences relative to raw odometry. These are NOT ground-truth errors.
            corr_x = self._position[0] - record.x
            corr_y = self._position[1] - record.y

            corr_phi = _wrap_angle(roll - record.roll)
            corr_theta = _wrap_angle(pitch - record.pitch)
            corr_psi = _wrap_angle(yaw - record.heading)

            pos_error = math.sqrt(corr_x**2 + corr_y**2)
            self._csv_writer.writerow([
                record.utime,
                f"{record.x:.6f}",
                f"{record.y:.6f}",
                f"{record.z:.6f}",
                f"{record.roll:.6f}",
                f"{record.pitch:.6f}",
                f"{record.heading:.6f}",
                f"{corr_x:.6f}",
                f"{corr_y:.6f}",
                f"{corr_phi:.6f}",
                f"{corr_theta:.6f}",
                f"{corr_psi:.6f}",
                f"{self._position[0]:.6f}",
                f"{self._position[1]:.6f}",
                f"{roll:.6f}",
                f"{pitch:.6f}",
                f"{yaw:.6f}",
                f"{pos_error:.6f}",
            ])

            self._csv_file.flush()
            self._odom_traj.append((record.x, record.y,))
            self._eskf_traj.append((self._position[0], self._position[1]))
            self._prev_odom = record

    def update_imu(self, record: ImuRecord):
        with self._lock:
            if not self._closed:
                self._last_imu = record

    def update_imu_euler(self, record: ImuEulerRecord):
        with self._lock:
            if not self._closed:
                self._last_imu_euler = record

    def update_velodyne_hits(self, packet):
        pass

    def update_velodyne_sync(self, scan):
        pass

    def finish(self, plot_path="eskf_trajectory.png"):
        with self._lock:
            if self._closed:
                return

            self._closed = True
            self._csv_file.flush()
            self._csv_file.close()

        print("ESKF CSV saved.")

        if len(self._odom_traj) < 2:
            print("Not enough data to plot.")
            return

        odom_x = [p[0] for p in self._odom_traj]
        odom_y = [p[1] for p in self._odom_traj]
        eskf_x = [p[0] for p in self._eskf_traj]
        eskf_y = [p[1] for p in self._eskf_traj]

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        ax = axes[0]
        ax.plot(odom_y, odom_x, linewidth=0.6, color="steelblue", label="Raw odometry")
        ax.plot(eskf_y, eskf_x, linewidth=0.6, color="darkorange", label="ESKF estimate",)
        ax.set_xlabel("East y (m)")
        ax.set_ylabel("North x (m)")
        ax.set_title("2-D ESKF Trajectory")
        ax.legend(fontsize=8)
        ax.set_aspect("equal")
        ax.grid(True, linewidth=0.3)

        correction = [
            math.sqrt(
                (eskf_x[i] - odom_x[i])**2
                + (eskf_y[i] - odom_y[i])**2
            )
            for i in range(len(odom_x))
        ]

        ax2 = axes[1]
        ax2.plot(correction, linewidth=0.6, color="seagreen")
        ax2.set_xlabel("Odometry step")
        ax2.set_ylabel("Position correction magnitude (m)")
        ax2.set_title("ESKF Correction vs. Raw Odometry")
        ax2.grid(True, linewidth=0.3)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"Trajectory plot saved to {plot_path}")

def main():
    parser = argparse.ArgumentParser(description="ESKF state estimator using NCLT data streams.")
    parser.add_argument(
        "--print",
        dest="print_stream",
        metavar="STREAM",
        choices=list(STREAM_PORTS.keys()),
        default=None,
        help="Print decoded records from a selected stream.",
    )

    parser.add_argument(
        "--output-csv",
        default="eskf_results.csv",
        help="Output CSV path.",
    )

    parser.add_argument(
        "--output-plot",
        default="eskf_trajectory.png",
        help="Output trajectory plot path.",
    )

    args = parser.parse_args()
    eskf = ErrorStateKalmanFilter(output_csv=args.output_csv)
    readers = _build_readers(args.print_stream, eskf)

    for reader in readers:
        reader.start()

    try:
        while True:
            time.sleep(1)

    except KeyboardInterrupt:
        print("Shutting down ESKF...")

        for reader in readers:
            reader.stop()

        eskf.finish(plot_path=args.output_plot)

if __name__ == "__main__":
    main()
