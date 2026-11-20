"""
data_stream.py

Foundation for replaying mobile robot data sources over TCP sockets
on localhost.  Each data source runs in its own thread and streams raw
bytes to a TCP socket that a consumer script can connect to.

Usage
-----
Define each stream as a StreamConfig and pass a list of them to
StreamManager, then call StreamManager.start().

Supported file types
--------------------
- CSV              : timestamps in the first column (epoch microseconds, int).
                     Each row is sent as raw bytes (the original line).
                     Tab and comma delimiters are detected automatically.
- VEL_HITS         : velodyne_hits.bin from the NCLT dataset.
                     Packets: 24-byte header (8-byte magic, 4-byte num_hits,
                     8-byte utime µs, 4-byte padding) + num_hits × 8-byte
                     points (x,y,z: 2 bytes each; intensity: 1 byte;
                     laser_id: 1 byte).  Each complete packet is sent as a
                     single write; pacing is driven by the utime field.
- VEL_SYNC         : velodyne_sync/ directory from the NCLT dataset.
                     Each file is named <UTIME>.bin and contains one
                     revolution of motion-compensated points stored as
                     consecutive 8-byte records (same x,y,z,i,l layout).
                     Files are replayed in timestamp order; a 4-byte
                     little-endian utime header is prepended to each
                     scan before sending so the consumer knows when it
                     was captured.

Consumer connection
-------------------
Connect to 127.0.0.1 on the port given in StreamConfig.port
(default: 50000 + an auto-incrementing offset per stream).
The server accepts one client at a time per stream; a consumer that
disconnects can reconnect and replay will resume from where it left off.
"""

import csv
import os
import socket
import struct
import threading
import time
import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class FileType(Enum):
    CSV       = auto()
    BIN       = auto()   # generic binary (kept for backward compat)
    VEL_HITS  = auto()   # velodyne_hits.bin  — packetised raw hits
    VEL_SYNC  = auto()   # velodyne_sync/     — per-image scan files


_next_port = 50000  # auto-assigned base port


@dataclass
class StreamConfig:
    """Configuration for a single data stream.

    Parameters
    ----------
    name : str
        Human-readable label used in logs.
    file_path : str | Path
        Path to the CSV or binary file (or directory for VEL_SYNC) to replay.
    file_type : FileType
        FileType.CSV, FileType.VEL_HITS, or FileType.VEL_SYNC.
    record_size : int, optional
        Required for the generic BIN file type. Number of bytes per record.
    port : int, optional
        TCP port on localhost for this stream.  If omitted, ports are
        assigned automatically starting at 50000.
    timestamp_col : int
        Column index (0-based) of the epoch-microsecond timestamp in a CSV.
        Defaults to 0.
    """

    name: str
    file_path: Path
    file_type: FileType
    record_size: Optional[int] = None   # required for BIN
    port: Optional[int] = None          # filled in __post_init__
    timestamp_col: int = 0

    def __post_init__(self):
        global _next_port
        self.file_path = Path(self.file_path)
        if self.port is None:
            self.port = _next_port
            _next_port += 1
        if self.file_type is FileType.BIN and self.record_size is None:
            raise ValueError(
                f"Stream '{self.name}': record_size is required for BIN streams."
            )


# ---------------------------------------------------------------------------
# Individual stream worker
# ---------------------------------------------------------------------------

class StreamWorker:
    """Replays one data file over a Unix socket.

    The worker opens a listening socket, waits for the global start event,
    then accepts a client connection and begins streaming.  Timing between
    records is derived from the difference between consecutive timestamps
    in the file.
    """

    def __init__(self, config: StreamConfig, start_event: threading.Event):
        self.config = config
        self.start_event = start_event
        self.log = logging.getLogger(f"stream.{config.name}")
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def start(self):
        """Spawn the worker thread."""
        self._thread = threading.Thread(
            target=self._run,
            name=f"worker-{self.config.name}",
            daemon=True,
        )
        self._thread.start()

    def stop(self):
        """Signal the worker to stop and wait for it to finish."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run(self):
        host = "127.0.0.1"
        port = self.config.port

        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            server_sock.bind((host, port))
            server_sock.listen(1)
            server_sock.settimeout(1.0)   # allows checking _stop_event
            self.log.info("Listening on %s:%d", host, port)

            # Wait until all workers are ready before accepting.
            self.start_event.wait()

            while not self._stop_event.is_set():
                try:
                    conn, addr = server_sock.accept()
                except socket.timeout:
                    continue

                self.log.info("Client connected from %s", addr)
                try:
                    self._stream(conn)
                except (BrokenPipeError, ConnectionResetError):
                    self.log.warning("Client disconnected mid-stream")
                finally:
                    conn.close()
                    self.log.info("Client connection closed")

        finally:
            server_sock.close()
            self.log.info("Socket closed")

    def _stream(self, conn: socket.socket):
        """Read the file and send records to the connected client."""
        ft = self.config.file_type
        if ft is FileType.CSV:
            self._stream_csv(conn)
        elif ft is FileType.VEL_HITS:
            self._stream_vel_hits(conn)
        elif ft is FileType.VEL_SYNC:
            self._stream_vel_sync(conn)
        elif ft is FileType.BIN:
            self._stream_bin(conn)
        else:
            raise ValueError(f"Unknown file type: {ft}")

    # ------------------------------------------------------------------
    # CSV streaming
    # ------------------------------------------------------------------

    def _stream_csv(self, conn: socket.socket):
        ts_col = self.config.timestamp_col
        prev_ts: Optional[float] = None

        with open(self.config.file_path, "rb") as f:
            # Detect delimiter and whether a header row is present.
            first_line = f.readline().decode()
            # Use tab if a tab is present in the first line, else comma.
            delimiter = "\t" if "\t" in first_line else ","
            try:
                float(first_line.split(delimiter)[ts_col])
                has_header = False
            except ValueError:
                has_header = True  # first line is a header, skip it

        with open(self.config.file_path, "r", newline="") as f:
            reader = csv.reader(f, delimiter=delimiter)
            if has_header:
                next(reader)  # skip header

            for row in reader:
                if self._stop_event.is_set():
                    break
                if not row:
                    continue

                try:
                    # Timestamps are in microseconds; convert to seconds
                    # before computing the inter-record delay.
                    ts = float(row[ts_col]) / 1e6
                except (IndexError, ValueError) as exc:
                    self.log.warning("Skipping malformed row: %s (%s)", row, exc)
                    continue

                # Pace replay by inter-record timestamp differences.
                if prev_ts is not None:
                    delay = ts - prev_ts
                    if delay > 0:
                        time.sleep(delay)
                prev_ts = ts

                # Reconstruct and send the original row as raw bytes,
                # preserving the detected delimiter.
                line_bytes = (delimiter.join(row) + "\n").encode()
                self._send_all(conn, line_bytes)

        self.log.info("Finished replaying %s", self.config.file_path)

    # ------------------------------------------------------------------
    # Velodyne hits streaming  (velodyne_hits.bin)
    # ------------------------------------------------------------------

    # Packet layout (little-endian):
    #   Bytes  0– 7 : magic sequence  (4 × uint16 = 0xAD9C repeated)
    #   Bytes  8–11 : num_hits        (uint32)
    #   Bytes 12–19 : utime           (uint64, microseconds since UNIX epoch)
    #   Bytes 20–23 : padding         (4 bytes, ignored)
    #   Then num_hits × 8-byte point records:
    #     x, y, z  : uint16 each  (scaled: value * 0.005 − 100.0  → metres)
    #     intensity: uint8
    #     laser_id : uint8

    _VEL_HITS_MAGIC   = b'\x9c\xad' * 4   # 8 bytes
    _VEL_HITS_HDR_FMT = '<IQ4s'           # num_hits(u32), utime(u64), pad(4)
    _VEL_HITS_HDR_SZ  = struct.calcsize(_VEL_HITS_HDR_FMT)   # 16 bytes
    _VEL_POINT_SZ     = 8                 # x(2)+y(2)+z(2)+i(1)+l(1)

    def _stream_vel_hits(self, conn: socket.socket):
        """Stream velodyne_hits.bin packet by packet.

        Each complete packet (header + all point records) is sent as a
        single write.  Replay is paced by the difference between consecutive
        packet utimes.
        """
        magic_sz = len(self._VEL_HITS_MAGIC)
        hdr_sz   = self._VEL_HITS_HDR_SZ
        prev_ts: Optional[float] = None

        with open(self.config.file_path, "rb") as f:
            while not self._stop_event.is_set():
                # --- Read the 8-byte magic sequence ---
                magic = f.read(magic_sz)
                if len(magic) == 0:
                    break                   # clean EOF
                if len(magic) < magic_sz:
                    self.log.warning("Truncated magic at EOF; stopping")
                    break
                if magic != self._VEL_HITS_MAGIC:
                    self.log.warning("Bad magic bytes; file may be corrupt")

                # --- Read the fixed header (num_hits, utime, padding) ---
                hdr_raw = f.read(hdr_sz)
                if len(hdr_raw) < hdr_sz:
                    self.log.warning("Truncated header at EOF; stopping")
                    break
                num_hits, utime, _pad = struct.unpack(self._VEL_HITS_HDR_FMT, hdr_raw)

                # --- Read the point records ---
                points_sz  = num_hits * self._VEL_POINT_SZ
                points_raw = f.read(points_sz)
                if len(points_raw) < points_sz:
                    self.log.warning(
                        "Truncated point data (expected %d bytes, got %d); stopping",
                        points_sz, len(points_raw),
                    )
                    break

                # --- Pace replay ---
                ts = utime / 1e6          # µs → seconds
                if prev_ts is not None:
                    delay = ts - prev_ts
                    if delay > 0:
                        time.sleep(delay)
                prev_ts = ts

                # --- Send the full packet as one write ---
                packet = magic + hdr_raw + points_raw
                self._send_all(conn, packet)
                self.log.debug("Sent packet utime=%d num_hits=%d", utime, num_hits)

        self.log.info("Finished replaying %s", self.config.file_path)

    # ------------------------------------------------------------------
    # Velodyne sync streaming  (velodyne_sync/ directory)
    # ------------------------------------------------------------------

    # Each file in the directory is named <UTIME>.bin and holds one full
    # Velodyne revolution of motion-compensated points recorded in the
    # Segway body frame.  Points use the same 8-byte layout as above;
    # there is no per-file header in the original data.
    #
    # Wire format sent to the consumer per scan:
    #   Bytes  0– 7 : utime  (uint64 LE, taken from the filename stem)
    #   Bytes  8–11 : num_pts (uint32 LE, number of 8-byte point records)
    #   Remaining  : raw point records (num_pts × 8 bytes)
    #
    # This prepended header lets the consumer decode each scan without
    # knowing the file name or scan size in advance.

    def _stream_vel_sync(self, conn: socket.socket):
        """Stream each velodyne_sync/<UTIME>.bin file in timestamp order.

        A lightweight 12-byte header (utime uint64 + num_pts uint32) is
        prepended to each scan before sending so the consumer can frame
        the stream unambiguously.
        """
        sync_dir = Path(self.config.file_path)
        if not sync_dir.is_dir():
            raise ValueError(
                f"Stream '{self.config.name}': VEL_SYNC expects a directory, "
                f"got '{sync_dir}'"
            )

        # Sort files by their numeric timestamp stem.
        scan_files = sorted(
            sync_dir.glob("*.bin"),
            key=lambda p: int(p.stem),
        )
        if not scan_files:
            self.log.warning("No .bin files found in %s", sync_dir)
            return

        prev_ts: Optional[float] = None

        for scan_path in scan_files:
            if self._stop_event.is_set():
                break

            utime = int(scan_path.stem)
            ts    = utime / 1e6           # µs → seconds

            # --- Pace replay ---
            if prev_ts is not None:
                delay = ts - prev_ts
                if delay > 0:
                    time.sleep(delay)
            prev_ts = ts

            # --- Read and send the scan ---
            raw = scan_path.read_bytes()
            if len(raw) % self._VEL_POINT_SZ != 0:
                self.log.warning(
                    "%s has %d bytes, not a multiple of %d; skipping",
                    scan_path.name, len(raw), self._VEL_POINT_SZ,
                )
                continue

            num_pts = len(raw) // self._VEL_POINT_SZ
            header  = struct.pack('<QI', utime, num_pts)   # 12 bytes
            self._send_all(conn, header + raw)
            self.log.debug("Sent scan utime=%d num_pts=%d", utime, num_pts)

        self.log.info("Finished replaying %s", sync_dir)

    # ------------------------------------------------------------------
    # Generic binary streaming  (original placeholder, kept for compat)
    # ------------------------------------------------------------------

    def _stream_bin(self, conn: socket.socket):
        """Stream a generic binary file one record at a time.

        Uses self.config.record_size bytes per record.  No timestamp-based
        pacing — records are sent as fast as the socket allows.
        """
        record_size = self.config.record_size  # validated in StreamConfig
        with open(self.config.file_path, "rb") as f:
            while not self._stop_event.is_set():
                record = f.read(record_size)
                if len(record) == 0:
                    break
                if len(record) < record_size:
                    self.log.warning("Partial record at EOF; discarding")
                    break
                self._send_all(conn, record)
        self.log.info("Finished replaying %s", self.config.file_path)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _send_all(self, conn: socket.socket, data: bytes):
        """Send all bytes, retrying on partial sends."""
        total = 0
        while total < len(data):
            sent = conn.send(data[total:])
            if sent == 0:
                raise BrokenPipeError("Socket connection broken")
            total += sent


# ---------------------------------------------------------------------------
# Stream manager
# ---------------------------------------------------------------------------

class StreamManager:
    """Coordinates multiple StreamWorkers.

    All workers bind their sockets and signal readiness before any of them
    begin streaming, achieving a best-effort simultaneous start.

    Parameters
    ----------
    configs : list[StreamConfig]
        One config per data stream.
    """

    def __init__(self, configs: list[StreamConfig]):
        if not configs:
            raise ValueError("At least one StreamConfig is required.")
        self._start_event = threading.Event()
        self._workers = [StreamWorker(c, self._start_event) for c in configs]
        self._log = logging.getLogger("StreamManager")

    def start(self):
        """Start all workers and release them together."""
        self._log.info("Starting %d stream(s)...", len(self._workers))
        for w in self._workers:
            w.start()

        # Give every worker a moment to bind its socket before releasing.
        time.sleep(0.05)
        self._log.info("Releasing all streams")
        self._start_event.set()

    def stop(self):
        """Stop all workers cleanly."""
        self._log.info("Stopping all streams...")
        for w in self._workers:
            w.stop()
        self._log.info("All streams stopped")

    def join(self):
        """Block until all worker threads finish (e.g. end of file)."""
        for w in self._workers:
            if w._thread:
                w._thread.join()


# ---------------------------------------------------------------------------
# Entry point example
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    dataset_dir   = "nclt_dataset"
    session_date  = "2012-09-28"
    vel_dir       = os.path.join(dataset_dir, "velodyne_data", session_date)

    configs = [
        StreamConfig(
            name      = "odometry",
            file_path = os.path.join(dataset_dir, "sensor_data", session_date, "odometry_mu_100hz.csv"),
            file_type = FileType.CSV,
        ),
        StreamConfig(
            name      = "velodyne_hits",
            file_path = os.path.join(vel_dir, "velodyne_hits.bin"),
            file_type = FileType.VEL_HITS,
        ),
        StreamConfig(
            name      = "velodyne_sync",
            file_path = os.path.join(vel_dir, "velodyne_sync"),
            file_type = FileType.VEL_SYNC,
        ),
    ]

    manager = StreamManager(configs)
    try:
        manager.start()
        manager.join()
    except KeyboardInterrupt:
        manager.stop()
