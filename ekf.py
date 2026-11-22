"""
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
"""

import argparse
import logging
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# ---------------------------------------------------------------------------
# Stream registry
# ---------------------------------------------------------------------------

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

# ---------------------------------------------------------------------------
# Decoded record types
# ---------------------------------------------------------------------------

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
    """ms25.csv — columns: utime, ax, ay, az, wx, wy, wz, ..."""
    utime: int
    fields: list[float]   # all numeric fields after the timestamp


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


# ---------------------------------------------------------------------------
# Low-level socket helpers
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Per-stream reader threads
# ---------------------------------------------------------------------------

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
        delimiter: str = ",",
    ):
        super().__init__(name, port, print_stream)
        self._decode = decode_fn
        self._delimiter = delimiter
        self._buf = b""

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
        # TODO: feed record into EKF


class VelHitsReader(_BaseReader):
    """Reads the velodyne_hits binary stream."""

    _MAGIC       = b'\x9c\xad' * 4   # 8 bytes
    _MAGIC_SZ    = 8
    _HDR_FMT     = '<IQ4s'           # num_hits(u32), utime(u64), pad(4)
    _HDR_SZ      = struct.calcsize(_HDR_FMT)
    _POINT_SZ    = 8
    _POINT_SCALE = 0.005
    _POINT_BIAS  = -100.0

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
        # TODO: feed packet into EKF


class VelSyncReader(_BaseReader):
    """Reads the velodyne_sync binary stream."""

    _HDR_FMT  = '<QI'              # utime(u64), num_pts(u32) — 12 bytes
    _HDR_SZ   = struct.calcsize(_HDR_FMT)
    _POINT_SZ = 8
    _SCALE    = 0.005
    _BIAS     = -100.0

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
        # TODO: feed scan into EKF


# ---------------------------------------------------------------------------
# CSV decode functions
# ---------------------------------------------------------------------------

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
        utime  = int(fields[0]),
        fields = [float(v) for v in fields[1:]],
    )


def _decode_imu_euler(fields: list[str]) -> ImuEulerRecord:
    return ImuEulerRecord(
        utime   = int(fields[0]),
        roll    = float(fields[1]),
        pitch   = float(fields[2]),
        heading = float(fields[3]),
    )


# ---------------------------------------------------------------------------
# EKF placeholder
# ---------------------------------------------------------------------------

class ExtendedKalmanFilter:
    """Placeholder — state estimation logic goes here."""

    def update_odometry(self, record: OdometryRecord): ...
    def update_imu(self, record: ImuRecord): ...
    def update_imu_euler(self, record: ImuEulerRecord): ...
    def update_velodyne_hits(self, packet: VelodyneHitsPacket): ...
    def update_velodyne_sync(self, scan: VelodyneSyncScan): ...


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _build_readers(print_stream: Optional[str]) -> list[_BaseReader]:
    def should_print(name: str) -> bool:
        return print_stream is not None and print_stream == name

    return [
        CsvReader(
            name="odometry",
            port=STREAM_PORTS["odometry"],
            print_stream=should_print("odometry"),
            decode_fn=_decode_odometry,
        ),
        CsvReader(
            name="imu",
            port=STREAM_PORTS["imu"],
            print_stream=should_print("imu"),
            decode_fn=_decode_imu,
        ),
        CsvReader(
            name="imu_euler",
            port=STREAM_PORTS["imu_euler"],
            print_stream=should_print("imu_euler"),
            decode_fn=_decode_imu_euler,
        ),
        VelHitsReader(
            name="velodyne_hits",
            port=STREAM_PORTS["velodyne_hits"],
            print_stream=should_print("velodyne_hits"),
        ),
        VelSyncReader(
            name="velodyne_sync",
            port=STREAM_PORTS["velodyne_sync"],
            print_stream=should_print("velodyne_sync"),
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
    args = parser.parse_args()

    readers = _build_readers(args.print_stream)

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


if __name__ == "__main__":
    main()
