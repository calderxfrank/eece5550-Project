"""
Northeastern University
EECE 5550 - Mobile Robotics

Improved Error-State Kalman Filter (ESKF) for NCLT data streams.

Nominal state:
    position = [x, y] in the odometry/world plane
    quaternion = [w, x, y, z]
    gyro_bias = [bgx, bgy, bgz] in rad/s
    accel_bias = [bax, bay, baz] in m/s^2

11-dimensional error state:
    [dx, dy, dtheta_x, dtheta_y, dtheta_z,
     dbg_x, dbg_y, dbg_z, dba_x, dba_y, dba_z]

Fusion:
    * Odometry: planar position propagation and yaw reference.
    * Gyroscope: quaternion attitude propagation after bias correction.
    * Accelerometer: gravity-direction update when acceleration magnitude
      is close to 9.81 m/s^2 (stationary/low-dynamic gating).
    * IMU Euler: yaw measurement update only. Roll/pitch are intentionally
      not also fused from Euler because that would double-count the
      accelerometer-derived tilt information.

Usage:
    python eskf.py
    python eskf.py --print imu
    python eskf.py --output-csv eskf_results.csv
"""
import argparse
import csv
import math
import threading
import time
import matplotlib.pyplot as plt
import numpy as np
from ekf import (
    STREAM_PORTS,
    OdometryRecord,
    ImuRecord,
    ImuEulerRecord,
    _build_readers,
    _wrap_angle,
)

GRAVITY = 9.80665

# Quaternion utilities. Quaternion convention: [w, x, y, z].
def quat_normalize(q):
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / n

def quat_multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
    ])

def quat_conjugate(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])

def quat_from_euler(roll, pitch, yaw):
    cr, sr = math.cos(roll/2), math.sin(roll/2)
    cp, sp = math.cos(pitch/2), math.sin(pitch/2)
    cy, sy = math.cos(yaw/2), math.sin(yaw/2)
    return quat_normalize(np.array([
        cr*cp*cy + sr*sp*sy,
        sr*cp*cy - cr*sp*sy,
        cr*sp*cy + sr*cp*sy,
        cr*cp*sy - sr*sp*cy,
    ]))

def quat_to_euler(q):
    w, x, y, z = quat_normalize(q)
    roll = math.atan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    s = np.clip(2*(w*y - z*x), -1.0, 1.0)
    pitch = math.asin(s)
    yaw = math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return roll, pitch, yaw

def quat_from_rotvec(v):
    v = np.asarray(v, dtype=float)
    angle = np.linalg.norm(v)
    if angle < 1e-10:
        return quat_normalize(np.r_[1.0, 0.5*v])
    axis = v / angle
    return np.r_[math.cos(angle/2), axis*math.sin(angle/2)]

def quat_from_gyro(omega, dt):
    """Quaternion increment for body angular velocity in rad/s."""
    return quat_from_rotvec(np.asarray(omega, dtype=float) * dt)

def quat_to_rotmat(q):
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])

def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)

class ErrorStateKalmanFilter:
    # Error-state indices.
    IX, IY = 0, 1
    ITHETA = slice(2, 5)
    IBG = slice(5, 8)
    IBA = slice(8, 11)
    STATE_SIZE = 11

    SIGMA_ODOM_V = 0.08 
    SIGMA_ODOM_YAW = 0.03 
    SIGMA_GYRO = 0.015  
    SIGMA_ACCEL = 0.15 
    SIGMA_GYRO_BIAS_RW = 0.0005 
    SIGMA_ACCEL_BIAS_RW = 0.01

    SIGMA_YAW_MEAS = 0.08   
    SIGMA_ACCEL_MEAS = 0.20 

    ACCEL_NORM_GATE = 1.5
    MIN_DT = 1e-4
    MAX_DT = 0.5

    def __init__(self, output_csv="eskf_results.csv"):
        self._lock = threading.Lock()
        self._position = None
        self._quaternion = None
        self._gyro_bias = np.zeros(3)
        self._accel_bias = np.zeros(3)
        self._P = None
        self._prev_odom = None
        self._last_imu = None
        self._last_imu_euler = None
        self._last_imu_utime = None
        self._closed = False

        self._csv_file = open(output_csv, "w", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow([
            "utime", "odom_x", "odom_y", "eskf_x", "eskf_y",
            "roll", "pitch", "yaw",
            "gyro_bias_x", "gyro_bias_y", "gyro_bias_z",
            "accel_bias_x", "accel_bias_y", "accel_bias_z",
            "accel_norm", "accel_update_used",
        ])
        self._odom_traj = []
        self._eskf_traj = []
        print("Improved 11-state ESKF initialized.")

    def _get_euler(self):
        return quat_to_euler(self._quaternion)

    def _initialize(self, rec):
        self._position = np.array([rec.x, rec.y], dtype=float)
        self._quaternion = quat_from_euler(rec.roll, rec.pitch, rec.heading)
        self._gyro_bias[:] = 0.0
        self._accel_bias[:] = 0.0
        self._P = np.diag([
            0.25, 0.25,                 # planar position uncertainty
            0.10, 0.10, 0.20,           # attitude uncertainty
            0.02, 0.02, 0.04,           # gyro bias uncertainty
            0.25, 0.25, 0.25,           # accelerometer bias uncertainty
        ])
        self._prev_odom = rec
        print("ESKF initialized at x=%.3f y=%.3f yaw=%.3f" %
              (rec.x, rec.y, rec.heading))

    def _inject_error(self, dx):
        self._position += dx[0:2]
        dq = quat_from_rotvec(dx[2:5])
        # Right-multiplicative attitude error: q_true = q_nominal * dq.
        self._quaternion = quat_normalize(quat_multiply(self._quaternion, dq))
        self._gyro_bias += dx[5:8]
        self._accel_bias += dx[8:11]

    def _measurement_update(self, H, R, innovation):
        P = self._P
        S = H @ P @ H.T + R
        try:
            K = np.linalg.solve(S, H @ P).T
        except np.linalg.LinAlgError:
            K = P @ H.T @ np.linalg.pinv(S)

        dx = K @ innovation
        I = np.eye(self.STATE_SIZE)
        IKH = I - K @ H
        P_updated = IKH @ P @ IKH.T + K @ R @ K.T

        self._inject_error(dx)

        # First-order reset Jacobian for right-multiplicative attitude error.
        G_reset = np.eye(self.STATE_SIZE)
        G_reset[2:5, 2:5] = np.eye(3) - 0.5 * skew(dx[2:5])
        self._P = G_reset @ P_updated @ G_reset.T
        self._P = 0.5 * (self._P + self._P.T)

    def _propagate(self, odom, dt):
        # Odometry provides planar translation.
        dx = odom.x - self._prev_odom.x
        dy = odom.y - self._prev_odom.y
        distance = math.hypot(dx, dy)
        speed = distance / dt

        # Use signed forward speed based on the previous heading.
        prev_yaw = self._prev_odom.heading
        signed_speed = speed
        if dx*math.cos(prev_yaw) + dy*math.sin(prev_yaw) < 0:
            signed_speed = -speed

        roll, pitch, yaw = self._get_euler()

        if self._last_imu is not None:
            omega = np.array([
                self._last_imu.p, self._last_imu.q, self._last_imu.r
            ], dtype=float) - self._gyro_bias
            dq = quat_from_gyro(omega, dt)
            self._quaternion = quat_normalize(
                quat_multiply(self._quaternion, dq)
            )

        # Keep x/y position tied to odometry, but propagate using midpoint yaw.
        _, _, yaw_mid = self._get_euler()
        self._position += np.array([
            signed_speed * math.cos(yaw_mid) * dt,
            signed_speed * math.sin(yaw_mid) * dt,
        ])

        # Error covariance propagation. Approximate continuous-time model:
        # attitude error is driven by gyro noise; biases follow random walks.
        F = np.eye(self.STATE_SIZE)
        F[2:5, 5:8] = -np.eye(3) * dt
        Q = np.zeros((self.STATE_SIZE, self.STATE_SIZE))
        Q[0:2, 0:2] = np.eye(2) * (self.SIGMA_ODOM_V**2) * dt**2
        Q[2:5, 2:5] = np.eye(3) * (self.SIGMA_GYRO**2) * dt
        Q[5:8, 5:8] = np.eye(3) * (self.SIGMA_GYRO_BIAS_RW**2) * dt
        Q[8:11, 8:11] = np.eye(3) * (self.SIGMA_ACCEL_BIAS_RW**2) * dt
        self._P = F @ self._P @ F.T + Q
        self._P = 0.5 * (self._P + self._P.T)

        odom_yaw_change = _wrap_angle(odom.heading - self._prev_odom.heading)
        predicted_yaw = self._get_euler()[2]
        target_yaw = _wrap_angle(self._prev_odom.heading + odom_yaw_change)
        innovation = np.array([_wrap_angle(target_yaw - predicted_yaw)])
        H = np.zeros((1, self.STATE_SIZE))
        H[0, 4] = 1.0
        R = np.array([[self.SIGMA_ODOM_YAW**2]])
        self._measurement_update(H, R, innovation)

    def _update_accelerometer(self, rec):
        """Use measured specific force as a gravity-direction observation."""
        accel = np.array([rec.ax, rec.ay, rec.az], dtype=float)
        accel_norm = np.linalg.norm(accel)
        if not np.all(np.isfinite(accel)) or accel_norm < 1e-6:
            return False

        # Reject samples likely dominated by translational acceleration.
        if abs(accel_norm - GRAVITY) > self.ACCEL_NORM_GATE:
            return False

        # Predicted stationary accelerometer reading in body coordinates.
        # R maps body vectors to world; R.T * [0,0,g] is gravity in body.
        Rwb = quat_to_rotmat(self._quaternion)
        predicted = Rwb.T @ np.array([0.0, 0.0, GRAVITY])
        predicted += self._accel_bias

        innovation = accel - predicted

        H = np.zeros((3, self.STATE_SIZE))
        eps = 1e-6
        for j in range(3):
            d = np.zeros(self.STATE_SIZE)
            d[2+j] = eps
            q_plus = quat_normalize(quat_multiply(
                self._quaternion, quat_from_rotvec(d[2:5])))
            d[2+j] = -eps
            q_minus = quat_normalize(quat_multiply(
                self._quaternion, quat_from_rotvec(d[2:5])))
            pred_plus = quat_to_rotmat(q_plus).T @ np.array([0., 0., GRAVITY])
            pred_minus = quat_to_rotmat(q_minus).T @ np.array([0., 0., GRAVITY])
            H[:, 2+j] = (pred_plus - pred_minus) / (2*eps)

        # Accelerometer bias enters the measurement directly.
        H[:, 8:11] = np.eye(3)
        R = np.eye(3) * (self.SIGMA_ACCEL_MEAS**2)
        self._measurement_update(H, R, innovation)
        return True

    def _update_yaw_from_euler(self, rec):
        # accelerometer supplies low-dynamic tilt information and gyro propagates attitude.
        predicted_yaw = self._get_euler()[2]
        innovation = np.array([_wrap_angle(rec.heading - predicted_yaw)])
        H = np.zeros((1, self.STATE_SIZE))
        H[0, 4] = 1.0
        R = np.array([[self.SIGMA_YAW_MEAS**2]])
        self._measurement_update(H, R, innovation)

    def update_odometry(self, record: OdometryRecord):
        with self._lock:
            if self._closed:
                return
            if self._position is None:
                self._initialize(record)
                return

            dt = (record.utime - self._prev_odom.utime) / 1e6
            if dt <= 0 or dt > self.MAX_DT:
                self._prev_odom = record
                return
            if dt < self.MIN_DT:
                return

            self._propagate(record, dt)

            accel_used = False
            imu_sample = self._last_imu
            if imu_sample is not None:
                accel_used = self._update_accelerometer(imu_sample)

            if self._last_imu_euler is not None:
                self._update_yaw_from_euler(self._last_imu_euler)
                self._last_imu_euler = None

            roll, pitch, yaw = self._get_euler()
            accel_norm = float("nan")
            if imu_sample is not None:
                accel_norm = float(np.linalg.norm([
                    imu_sample.ax, imu_sample.ay, imu_sample.az
                ]))

            self._last_imu = None

            self._csv_writer.writerow([
                record.utime, f"{record.x:.6f}", f"{record.y:.6f}",
                f"{self._position[0]:.6f}", f"{self._position[1]:.6f}",
                f"{roll:.6f}", f"{pitch:.6f}", f"{yaw:.6f}",
                *[f"{v:.8f}" for v in self._gyro_bias],
                *[f"{v:.8f}" for v in self._accel_bias],
                f"{accel_norm:.6f}", int(accel_used),
            ])
            self._csv_file.flush()
            self._odom_traj.append((record.x, record.y))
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

        odom = np.asarray(self._odom_traj)
        estimate = np.asarray(self._eskf_traj)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        axes[0].plot(odom[:, 1], odom[:, 0], linewidth=0.6, label="Raw odometry")
        axes[0].plot(estimate[:, 1], estimate[:, 0], linewidth=0.6, label="Improved ESKF")
        axes[0].set_xlabel("East y (m)")
        axes[0].set_ylabel("North x (m)")
        axes[0].set_title("2-D ESKF Trajectory")
        axes[0].legend()
        axes[0].set_aspect("equal")
        axes[0].grid(True, linewidth=0.3)

        correction = np.linalg.norm(estimate - odom, axis=1)
        axes[1].plot(correction, linewidth=0.6)
        axes[1].set_xlabel("Odometry step")
        axes[1].set_ylabel("Position difference (m)")
        axes[1].set_title("ESKF vs. Raw Odometry")
        axes[1].grid(True, linewidth=0.3)

        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"Trajectory plot saved to {plot_path}")

def main():
    parser = argparse.ArgumentParser(
        description="Bias-aware ESKF using NCLT data streams.")
    parser.add_argument(
        "--print", dest="print_stream", metavar="STREAM",
        choices=list(STREAM_PORTS.keys()), default=None,
        help="Print decoded records from a selected stream.")
    parser.add_argument("--output-csv", default="eskf_results.csv")
    parser.add_argument("--output-plot", default="eskf_trajectory.png")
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
