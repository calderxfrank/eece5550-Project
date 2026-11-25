"""
Northeastern University
EECE 5550 - Mobile Robotics

ekf.py

Extended Kalman Filter for mobile robot state estimation.
Connects to all data streams broadcast by data_stream.py and
processes each in a dedicated thread.

Usage
-----
    python ekf.py [--print STREAM]

    --print STREAM   Print decoded records from the named stream to stdout.
                     Valid names: odometry, imu, imu_euler,
                                  velodyne_hits, velodyne_sync

Stream ports (must match data_stream.py port assignment order)
--------------------------------------------------------------
    odometry       50000
    imu            50001
    imu_euler      50002
    velodyne_hits  50003
    velodyne_sync  50004

EKF state vector (following NCLT paper Section 4)
--------------------------------------------------
    x = [x, y, phi, theta, psi, p, q, r]^T

    x, y        : 2D position in local frame (metres)
    phi         : roll  (rad)
    theta       : pitch (rad)
    psi         : heading / yaw (rad)
    p, q, r     : body-frame angular rates (rad/s)

Process model  — odometry stream (Section 4, Eq. 8)
    New odometry poses drive the state forward via the differential-drive
    / constant-velocity model.  Because we receive pre-integrated odometry
    (not raw wheel speeds), we back out vc and delta_psi from consecutive
    odometry poses and use them as the control input.

Measurement updates
    IMU euler  (ms25_euler.csv) — observes [phi, theta, psi] (Eq. 10)
    IMU rates  (ms25.csv)       — observes [p, q, r]          (Eq. 10)

Output
------
    ekf_results.csv   — one row per odometry step
    ekf_trajectory.png — comparison plot of raw vs EKF-corrected trajectory
"""

import argparse
import csv
import logging
import math
import os
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import matplotlib.pyplot as plt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

HOST = "127.0.0.1"

# Maps stream name → TCP port.  Must match the order StreamConfig objects are
# created in data_stream.py (ports are auto-assigned starting at 50000).
STREAM_PORTS: dict[str, int] = {
    "odometry":      50000,
    "imu":           50001,
    "imu_euler":     50002,
    "velodyne_hits": 50003,
    "velodyne_sync": 50004,
}

@dataclass
class OdometryRecord:
    """odometry_mu_100hz.csv — columns: utime, x, y, z, r, p, h"""
    utime: int       # µs
    x: float         # m
    y: float         # m
    z: float         # m
    roll: float      # rad
    pitch: float     # rad
    heading: float   # rad


@dataclass
class ImuRecord:
    """ms25.csv — columns: utime, mx, my, mz, ax, ay, az, p, q, r
    (Table 8 in the NCLT paper)
      fields 2-4  : 3-DOF magnetic field strength (Gauss)
      fields 5-7  : 3-DOF acceleration vector     (m/s²)
      fields 8-10 : 3-DOF angular rotation rates
                    for roll, pitch, and heading   (rad/s)
    """
    utime: int
    mx: float    # magnetic field x (Gauss)
    my: float
    mz: float
    ax: float    # acceleration x (m/s²)
    ay: float
    az: float
    p: float     # angular rate roll  (rad/s)
    q: float     # angular rate pitch (rad/s)
    r: float     # angular rate yaw   (rad/s)


@dataclass
class ImuEulerRecord:
    """ms25_euler.csv — columns: utime, r, p, h"""
    utime: int
    roll: float
    pitch: float
    heading: float


@dataclass
class VelodyneHitsPacket:
    """One packet from velodyne_hits.bin."""
    utime: int        # µs
    num_hits: int
    # Each point: (x_m, y_m, z_m, intensity, laser_id)
    points: list[tuple[float, float, float, int, int]]


@dataclass
class VelodyneSyncScan:
    """One scan from velodyne_sync/."""
    utime: int        # µs
    num_pts: int
    # Each point: (x_m, y_m, z_m, intensity, laser_id)
    points: list[tuple[float, float, float, int, int]]


def _recv_exactly(sock: socket.socket, n: int) -> Optional[bytes]:
    """Read exactly n bytes from sock; return None on EOF or error."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _connect_with_retry(
    name: str,
    host: str,
    port: int,
    stop_event: threading.Event,
    retry_interval: float = 2.0,
) -> Optional[socket.socket]:
    """Keep trying to connect until successful or stop_event is set."""
    log = logging.getLogger(f"ekf.{name}")
    while not stop_event.is_set():
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.connect((host, port))
            log.info("Connected to %s:%d", host, port)
            return sock
        except ConnectionRefusedError:
            log.info("Port %d not ready, retrying in %.1fs…", port, retry_interval)
            sock.close()
            time.sleep(retry_interval)
    return None

class _BaseReader:
    """Common lifecycle for a stream reader thread."""

    def __init__(self, name: str, port: int, print_stream: bool):
        self.name = name
        self.port = port
        self.print_stream = print_stream
        self.log = logging.getLogger(f"ekf.{name}")
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self):
        self._thread = threading.Thread(
            target=self._run,
            name=f"reader-{self.name}",
            daemon=True,
        )
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def _run(self):
        sock = _connect_with_retry(self.name, HOST, self.port, self._stop)
        if sock is None:
            return
        try:
            self._read_loop(sock)
        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
            self.log.warning("Connection lost: %s", exc)
        finally:
            sock.close()
            self.log.info("Reader stopped")

    def _read_loop(self, sock: socket.socket):
        raise NotImplementedError


class CsvReader(_BaseReader):
    """Reads a CSV stream (odometry, imu, imu_euler)."""

    def __init__(
        self,
        name: str,
        port: int,
        print_stream: bool,
        decode_fn: Callable[[list[str]], object],
        ekf: "ExtendedKalmanFilter",
        delimiter: str = ",",
    ):
        super().__init__(name, port, print_stream)
        self._decode = decode_fn
        self._delimiter = delimiter
        self._buf = b""
        self._ekf = ekf

    def _read_loop(self, sock: socket.socket):
        while not self._stop.is_set():
            chunk = sock.recv(4096)
            if not chunk:
                self.log.info("Server closed connection")
                break
            self._buf += chunk

            # Lines are delimited by newline; process all complete lines.
            while b"\n" in self._buf:
                line_bytes, self._buf = self._buf.split(b"\n", 1)
                line = line_bytes.decode(errors="replace").strip()
                if not line:
                    continue

                fields = line.split(self._delimiter)
                try:
                    record = self._decode(fields)
                except (ValueError, IndexError) as exc:
                    self.log.warning("Decode error on '%s': %s", line, exc)
                    continue

                self._on_record(record)

    def _on_record(self, record: object):
        if self.print_stream:
            print(f"[{self.name}] {record}")
        # Route to the correct EKF update method based on stream name
        if self.name == "odometry":
            self._ekf.update_odometry(record)
        elif self.name == "imu":
            self._ekf.update_imu(record)
        elif self.name == "imu_euler":
            self._ekf.update_imu_euler(record)


class VelHitsReader(_BaseReader):
    """Reads the velodyne_hits binary stream."""

    _MAGIC       = b'\x9c\xad' * 4   # 8 bytes
    _MAGIC_SZ    = 8
    _HDR_FMT     = '<IQ4s'           # num_hits(u32), utime(u64), pad(4)
    _HDR_SZ      = struct.calcsize(_HDR_FMT)
    _POINT_SZ    = 8
    _POINT_SCALE = 0.005
    _POINT_BIAS  = -100.0

    def __init__(self, name: str, port: int, print_stream: bool, ekf: "ExtendedKalmanFilter"):
        super().__init__(name, port, print_stream)
        self._ekf = ekf

    def _read_loop(self, sock: socket.socket):
        while not self._stop.is_set():
            # --- Magic ---
            magic = _recv_exactly(sock, self._MAGIC_SZ)
            if magic is None:
                self.log.info("Server closed connection")
                break
            if magic != self._MAGIC:
                self.log.warning("Unexpected magic bytes; stream may be mis-framed")

            # --- Header ---
            hdr_raw = _recv_exactly(sock, self._HDR_SZ)
            if hdr_raw is None:
                break
            num_hits, utime, _pad = struct.unpack(self._HDR_FMT, hdr_raw)

            # --- Points ---
            points_raw = _recv_exactly(sock, num_hits * self._POINT_SZ)
            if points_raw is None:
                break

            points = self._decode_points(points_raw, num_hits)
            packet = VelodyneHitsPacket(utime=utime, num_hits=num_hits, points=points)
            self._on_packet(packet)

    def _decode_points(
        self, raw: bytes, num_hits: int
    ) -> list[tuple[float, float, float, int, int]]:
        pts = []
        for i in range(num_hits):
            off = i * self._POINT_SZ
            x_raw, y_raw, z_raw, intensity, laser_id = struct.unpack_from(
                '<HHHBb', raw, off  # 2+2+2+1+1
            )
            x = x_raw * self._POINT_SCALE + self._POINT_BIAS
            y = y_raw * self._POINT_SCALE + self._POINT_BIAS
            z = z_raw * self._POINT_SCALE + self._POINT_BIAS
            pts.append((x, y, z, intensity, laser_id))
        return pts

    def _on_packet(self, packet: VelodyneHitsPacket):
        if self.print_stream:
            print(
                f"[velodyne_hits] utime={packet.utime}  "
                f"num_hits={packet.num_hits}  "
                f"first_pt={packet.points[0] if packet.points else 'N/A'}"
            )
        self._ekf.update_velodyne_hits(packet)


class VelSyncReader(_BaseReader):
    """Reads the velodyne_sync binary stream."""

    _HDR_FMT  = '<QI'              # utime(u64), num_pts(u32) — 12 bytes
    _HDR_SZ   = struct.calcsize(_HDR_FMT)
    _POINT_SZ = 8
    _SCALE    = 0.005
    _BIAS     = -100.0

    def __init__(self, name: str, port: int, print_stream: bool, ekf: "ExtendedKalmanFilter"):
        super().__init__(name, port, print_stream)
        self._ekf = ekf

    def _read_loop(self, sock: socket.socket):
        while not self._stop.is_set():
            # --- Per-scan header ---
            hdr_raw = _recv_exactly(sock, self._HDR_SZ)
            if hdr_raw is None:
                self.log.info("Server closed connection")
                break
            utime, num_pts = struct.unpack(self._HDR_FMT, hdr_raw)

            # --- Points ---
            points_raw = _recv_exactly(sock, num_pts * self._POINT_SZ)
            if points_raw is None:
                break

            points = self._decode_points(points_raw, num_pts)
            scan = VelodyneSyncScan(utime=utime, num_pts=num_pts, points=points)
            self._on_scan(scan)

    def _decode_points(
        self, raw: bytes, num_pts: int
    ) -> list[tuple[float, float, float, int, int]]:
        pts = []
        for i in range(num_pts):
            off = i * self._POINT_SZ
            x_raw, y_raw, z_raw, intensity, laser_id = struct.unpack_from(
                '<HHHBb', raw, off
            )
            x = x_raw * self._SCALE + self._BIAS
            y = y_raw * self._SCALE + self._BIAS
            z = z_raw * self._SCALE + self._BIAS
            pts.append((x, y, z, intensity, laser_id))
        return pts

    def _on_scan(self, scan: VelodyneSyncScan):
        if self.print_stream:
            print(
                f"[velodyne_sync] utime={scan.utime}  "
                f"num_pts={scan.num_pts}  "
                f"first_pt={scan.points[0] if scan.points else 'N/A'}"
            )
        self._ekf.update_velodyne_sync(scan)


def _decode_odometry(fields: list[str]) -> OdometryRecord:
    return OdometryRecord(
        utime   = int(fields[0]),
        x       = float(fields[1]),
        y       = float(fields[2]),
        z       = float(fields[3]),
        roll    = float(fields[4]),
        pitch   = float(fields[5]),
        heading = float(fields[6]),
    )


def _decode_imu(fields: list[str]) -> ImuRecord:
    return ImuRecord(
        utime = int(fields[0]),
        mx    = float(fields[1]),
        my    = float(fields[2]),
        mz    = float(fields[3]),
        ax    = float(fields[4]),
        ay    = float(fields[5]),
        az    = float(fields[6]),
        p     = float(fields[7]),
        q     = float(fields[8]),
        r     = float(fields[9]),
    )


def _decode_imu_euler(fields: list[str]) -> ImuEulerRecord:
    return ImuEulerRecord(
        utime   = int(fields[0]),
        roll    = float(fields[1]),
        pitch   = float(fields[2]),
        heading = float(fields[3]),
    )


def _wrap_angle(a: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi


class ExtendedKalmanFilter:
    """
    EKF state estimator following the NCLT odometry model (Section 4).
    """

    # Process noise — control uncertainty (σ for each wheel speed, heading)
    _SIGMA_VR   = 0.05
    _SIGMA_VL   = 0.05
    _SIGMA_DPSI = 0.005

    # Process noise — constant-velocity model (rates drift slowly)
    _SIGMA_PHI   = 1e-4
    _SIGMA_THETA = 1e-4
    _SIGMA_P     = 1e-3
    _SIGMA_Q     = 1e-3
    _SIGMA_R     = 1e-3

    # Measurement noise — IMU euler angles
    _SIGMA_MEAS_PHI   = 0.01
    _SIGMA_MEAS_THETA = 0.01
    _SIGMA_MEAS_PSI   = 0.05

    # Measurement noise — IMU angular rates
    _SIGMA_MEAS_P = 0.05
    _SIGMA_MEAS_Q = 0.05
    _SIGMA_MEAS_R = 0.05

    _IX, _IY, _IPHI, _ITHETA, _IPSI, _IP, _IQ, _IR = range(8)

    def __init__(self, output_csv: str = "ekf_results.csv"):
        self._lock = threading.Lock()

        # State mean and covariance — initialized on first odometry message
        self._x: Optional[np.ndarray] = None
        self._P: Optional[np.ndarray] = None
        self._prev_odom: Optional[OdometryRecord] = None

        # Latest IMU buffers (most recent measurement, thread-safe via lock)
        self._last_imu:       Optional[ImuRecord]       = None
        self._last_imu_euler: Optional[ImuEulerRecord]  = None

        # CSV writer
        self._csv_path = output_csv
        self._csv_file = open(output_csv, "w", newline="")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow([
            "utime",
            "odom_x", "odom_y", "odom_z",
            "odom_phi", "odom_theta", "odom_psi",
            "corr_x", "corr_y", "corr_phi", "corr_theta", "corr_psi",
            "ekf_x", "ekf_y", "ekf_phi", "ekf_theta", "ekf_psi",
            "pos_error_m",
        ])

        # Trajectory history for final plot
        self._odom_traj:  list[tuple[float, float]] = []
        self._ekf_traj:   list[tuple[float, float]] = []

        self._log = logging.getLogger("ekf.EKF")

    def update_odometry(self, record: OdometryRecord) -> None:
        """Process model step + IMU measurement update triggered by odometry."""
        with self._lock:
            if self._x is None:
                self._initialize(record)
                return

            dt = (record.utime - self._prev_odom.utime) / 1e6   # µs → s
            if dt <= 0:
                return

            dx   = record.x   - self._prev_odom.x
            dy   = record.y   - self._prev_odom.y
            dist = math.sqrt(dx**2 + dy**2)
            vc   = dist / dt
            delta_psi = _wrap_angle(record.heading - self._prev_odom.heading)

            self._predict(vc, delta_psi, dt)

            if self._last_imu_euler is not None:
                self._update_euler(self._last_imu_euler)
                self._last_imu_euler = None   # consume; don't reuse on next step
            if self._last_imu is not None:
                self._update_rates(self._last_imu)
                self._last_imu = None         # consume; don't reuse on next step

            for idx in (self._IPHI, self._ITHETA, self._IPSI):
                self._x[idx] = _wrap_angle(self._x[idx])

            # --- compute corrections relative to raw odometry ---
            corr_x     = self._x[self._IX]     - record.x
            corr_y     = self._x[self._IY]     - record.y
            corr_phi   = _wrap_angle(self._x[self._IPHI]   - record.roll)
            corr_theta = _wrap_angle(self._x[self._ITHETA] - record.pitch)
            corr_psi   = _wrap_angle(self._x[self._IPSI]   - record.heading)

            pos_err = math.sqrt(corr_x**2 + corr_y**2)

            # --- write CSV row ---
            self._csv_writer.writerow([
                record.utime,
                f"{record.x:.6f}",   f"{record.y:.6f}",   f"{record.z:.6f}",
                f"{record.roll:.6f}", f"{record.pitch:.6f}", f"{record.heading:.6f}",
                f"{corr_x:.6f}",   f"{corr_y:.6f}",
                f"{corr_phi:.6f}", f"{corr_theta:.6f}", f"{corr_psi:.6f}",
                f"{self._x[self._IX]:.6f}",     f"{self._x[self._IY]:.6f}",
                f"{self._x[self._IPHI]:.6f}",   f"{self._x[self._ITHETA]:.6f}",
                f"{self._x[self._IPSI]:.6f}",
                f"{pos_err:.6f}",
            ])
            self._csv_file.flush()

            # --- trajectory history ---
            self._odom_traj.append((record.x, record.y))
            self._ekf_traj.append((self._x[self._IX], self._x[self._IY]))

            self._prev_odom = record

    def update_imu(self, record: ImuRecord) -> None:
        """Buffer the latest IMU rate measurement; applied on next odometry step."""
        with self._lock:
            self._last_imu = record

    def update_imu_euler(self, record: ImuEulerRecord) -> None:
        """Buffer the latest IMU euler measurement; applied on next odometry step."""
        with self._lock:
            self._last_imu_euler = record

    def update_velodyne_hits(self, packet: VelodyneHitsPacket) -> None:
        pass   # reserved for future lidar update

    def update_velodyne_sync(self, scan: VelodyneSyncScan) -> None:
        pass   # reserved for future lidar update


    def finish(self, plot_path: str = "ekf_trajectory.png") -> None:
        """Flush the CSV, close it, and save the trajectory comparison plot."""
        self._csv_file.flush()
        self._csv_file.close()
        self._log.info("Results written to %s", self._csv_path)

        if len(self._odom_traj) < 2:
            self._log.warning("Not enough data to plot")
            return

        odom_x = [p[0] for p in self._odom_traj]
        odom_y = [p[1] for p in self._odom_traj]
        ekf_x  = [p[0] for p in self._ekf_traj]
        ekf_y  = [p[1] for p in self._ekf_traj]

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # --- trajectory overlay ---
        ax = axes[0]
        ax.plot(odom_y, odom_x, linewidth=0.6, color="steelblue",  label="Raw odometry")
        ax.plot(ekf_y,  ekf_x,  linewidth=0.6, color="darkorange", label="EKF estimate")
        ax.set_xlabel("East  y (m)")
        ax.set_ylabel("North x (m)")
        ax.set_title("2-D Trajectory")
        ax.legend(fontsize=8)
        ax.set_aspect("equal")
        ax.grid(True, linewidth=0.3)

        # --- position correction magnitude over time ---
        ax2 = axes[1]
        n = len(odom_x)
        corr = [math.sqrt((ekf_x[i] - odom_x[i])**2 +
                          (ekf_y[i] - odom_y[i])**2)
                for i in range(n)]
        ax2.plot(corr, linewidth=0.6, color="seagreen")
        ax2.set_xlabel("Odometry step")
        ax2.set_ylabel("Position correction magnitude (m)")
        ax2.set_title("EKF correction vs. raw odometry")
        ax2.grid(True, linewidth=0.3)

        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        self._log.info("Trajectory plot saved to %s", plot_path)

    def _initialize(self, record: OdometryRecord) -> None:
        self._x = np.array([
            record.x,
            record.y,
            record.roll,
            record.pitch,
            record.heading,
            0.0, 0.0, 0.0,   # angular rates unknown at startup
        ], dtype=float)

        # Initial covariance — small for position/angles from first odometry,
        # larger for rates which are unobservable until IMU arrives.
        self._P = np.diag([
            1e-4,   # x
            1e-4,   # y
            1e-4,   # phi
            1e-4,   # theta
            1e-4,   # psi
            1.0,    # p
            1.0,    # q
            1.0,    # r
        ])
        self._prev_odom = record
        self._log.info(
            "EKF initialized at x=%.3f y=%.3f psi=%.3f",
            record.x, record.y, record.heading,
        )

    def _predict(self, vc: float, delta_psi: float, dt: float) -> None:
        x = self._x
        P = self._P

        phi   = x[self._IPHI]
        theta = x[self._ITHETA]
        psi   = x[self._IPSI]
        p, q, r = x[self._IP], x[self._IQ], x[self._IR]

        # Euler-rate equations  (Eq. 7)
        phi_dot   = p + q * math.sin(phi) * math.tan(theta) + r * math.cos(phi) * math.tan(theta)
        theta_dot = q * math.cos(phi) - r * math.sin(phi)

        # State prediction  (Eq. 8)
        # Position is integrated using the heading psi (yaw).
        x_pred = np.array([
            x[self._IX]     + vc * math.cos(psi) * dt,
            x[self._IY]     + vc * math.sin(psi) * dt,
            x[self._IPHI]   + phi_dot   * dt,
            x[self._ITHETA] + theta_dot * dt,
            x[self._IPSI]   + delta_psi,
            p, q, r,
        ])

        # --- Jacobian of f w.r.t. state  F = df/dx  (8×8) ---
        F = np.eye(8)
        # d(x_next)/d(psi)  — position depends on heading, not pitch
        F[self._IX, self._IPSI]       = -vc * math.sin(psi) * dt
        F[self._IY, self._IPSI]       =  vc * math.cos(psi) * dt
        # d(phi_next)/d(phi, theta, p, q, r)
        F[self._IPHI, self._IPHI]     = 1 + (q * math.cos(phi) - r * math.sin(phi)) * math.tan(theta) * dt
        F[self._IPHI, self._ITHETA]   = (q * math.sin(phi) + r * math.cos(phi)) / (math.cos(theta)**2 + 1e-12) * dt
        F[self._IPHI, self._IP]       = dt
        F[self._IPHI, self._IQ]       = math.sin(phi) * math.tan(theta) * dt
        F[self._IPHI, self._IR]       = math.cos(phi) * math.tan(theta) * dt
        # d(theta_next)/d(phi, q, r)
        F[self._ITHETA, self._IPHI]   = (-q * math.sin(phi) - r * math.cos(phi)) * dt
        F[self._ITHETA, self._IQ]     =  math.cos(phi) * dt
        F[self._ITHETA, self._IR]     = -math.sin(phi) * dt

        # --- Jacobian of f w.r.t. control  G = df/du  (8×3) ---
        # u = [vc, vc, delta_psi]  (vr ≈ vl ≈ vc here)
        G = np.zeros((8, 3))
        G[self._IX, 0]    = 0.5 * math.cos(psi) * dt   # d(x)/d(vr)
        G[self._IX, 1]    = 0.5 * math.cos(psi) * dt   # d(x)/d(vl)
        G[self._IY, 0]    = 0.5 * math.sin(psi) * dt
        G[self._IY, 1]    = 0.5 * math.sin(psi) * dt
        G[self._IPSI, 2]  = 1.0                           # d(psi)/d(delta_psi)

        # --- Process noise covariance  Q  (Eq. 9) ---
        Q_ctrl = np.diag([
            self._SIGMA_VR**2,
            self._SIGMA_VL**2,
            self._SIGMA_DPSI**2,
        ])
        Q_const = np.diag([
            0, 0,
            self._SIGMA_PHI**2,
            self._SIGMA_THETA**2,
            0,
            self._SIGMA_P**2,
            self._SIGMA_Q**2,
            self._SIGMA_R**2,
        ])
        Q = G @ Q_ctrl @ G.T + Q_const

        self._x = x_pred
        self._P = F @ P @ F.T + Q

    def _update_euler(self, rec: ImuEulerRecord) -> None:
        # Observation: z = [phi, theta, psi]
        # H selects rows 2, 3, 4 from the state
        H = np.zeros((3, 8))
        H[0, self._IPHI]   = 1.0
        H[1, self._ITHETA] = 1.0
        H[2, self._IPSI]   = 1.0

        R = np.diag([
            self._SIGMA_MEAS_PHI**2,
            self._SIGMA_MEAS_THETA**2,
            self._SIGMA_MEAS_PSI**2,
        ])

        z = np.array([rec.roll, rec.pitch, rec.heading])
        self._measurement_update(H, R, z, wrap_angles=True)


    def _update_rates(self, rec: ImuRecord) -> None:
        # Observation: z = [p, q, r]
        # H selects rows 5, 6, 7 from the state
        H = np.zeros((3, 8))
        H[0, self._IP] = 1.0
        H[1, self._IQ] = 1.0
        H[2, self._IR] = 1.0

        R = np.diag([
            self._SIGMA_MEAS_P**2,
            self._SIGMA_MEAS_Q**2,
            self._SIGMA_MEAS_R**2,
        ])

        z = np.array([rec.p, rec.q, rec.r])
        self._measurement_update(H, R, z, wrap_angles=False)

    def _measurement_update(
        self,
        H: np.ndarray,
        R: np.ndarray,
        z: np.ndarray,
        wrap_angles: bool = False,
    ) -> None:
        P = self._P
        S = H @ P @ H.T + R                        # innovation covariance
        K = P @ H.T @ np.linalg.inv(S)             # Kalman gain
        innov = z - H @ self._x
        # Wrap angle innovations element-wise when the measurement is angular.
        if wrap_angles:
            innov = np.array([_wrap_angle(v) for v in innov])
        self._x = self._x + K @ innov
        # Joseph form: numerically stable, keeps P symmetric and positive-definite.
        IKH = np.eye(8) - K @ H
        self._P = IKH @ P @ IKH.T + K @ R @ K.T


def _build_readers(
    print_stream: Optional[str],
    ekf: "ExtendedKalmanFilter",
) -> list[_BaseReader]:
    def should_print(name: str) -> bool:
        return print_stream is not None and print_stream == name

    return [
        CsvReader(
            name="odometry",
            port=STREAM_PORTS["odometry"],
            print_stream=should_print("odometry"),
            decode_fn=_decode_odometry,
            ekf=ekf,
        ),
        CsvReader(
            name="imu",
            port=STREAM_PORTS["imu"],
            print_stream=should_print("imu"),
            decode_fn=_decode_imu,
            ekf=ekf,
        ),
        CsvReader(
            name="imu_euler",
            port=STREAM_PORTS["imu_euler"],
            print_stream=should_print("imu_euler"),
            decode_fn=_decode_imu_euler,
            ekf=ekf,
        ),
        VelHitsReader(
            name="velodyne_hits",
            port=STREAM_PORTS["velodyne_hits"],
            print_stream=should_print("velodyne_hits"),
            ekf=ekf,
        ),
        VelSyncReader(
            name="velodyne_sync",
            port=STREAM_PORTS["velodyne_sync"],
            print_stream=should_print("velodyne_sync"),
            ekf=ekf,
        ),
    ]


def main():
    parser = argparse.ArgumentParser(
        description="EKF state estimator — connects to all data_stream.py sockets."
    )
    parser.add_argument(
        "--print",
        dest="print_stream",
        metavar="STREAM",
        choices=list(STREAM_PORTS.keys()),
        default=None,
        help=(
            "Print decoded records from this stream to stdout. "
            f"Choices: {', '.join(STREAM_PORTS.keys())}"
        ),
    )
    parser.add_argument(
        "--output-csv",
        dest="output_csv",
        default="ekf_results.csv",
        help="Path for the results CSV file (default: ekf_results.csv)",
    )
    parser.add_argument(
        "--output-plot",
        dest="output_plot",
        default="ekf_trajectory.png",
        help="Path for the trajectory plot (default: ekf_trajectory.png)",
    )
    args = parser.parse_args()

    ekf     = ExtendedKalmanFilter(output_csv=args.output_csv)
    readers = _build_readers(args.print_stream, ekf)

    log = logging.getLogger("ekf")
    log.info("Starting %d stream reader(s)…", len(readers))
    for r in readers:
        r.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        log.info("Shutting down…")
        for r in readers:
            r.stop()
        ekf.finish(plot_path=args.output_plot)


if __name__ == "__main__":
    main()
