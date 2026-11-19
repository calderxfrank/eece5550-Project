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
- CSV  : timestamps in the first column (epoch microseconds, int).
         Each row is sent as raw bytes (the original line).
         Tab and comma delimiters are detected automatically.
- BIN  : placeholder — raises NotImplementedError until the format
         is known. record_size (bytes) is required when adding a
         binary stream.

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
    CSV = auto()
    BIN = auto()


_next_port = 50000  # auto-assigned base port


@dataclass
class StreamConfig:
    """Configuration for a single data stream.

    Parameters
    ----------
    name : str
        Human-readable label used in logs.
    file_path : str | Path
        Path to the CSV or binary file to replay.
    file_type : FileType
        FileType.CSV or FileType.BIN.
    record_size : int, optional
        Required for BIN streams. Number of bytes that make up one
        datapoint in the binary file.
    port : int, optional
        TCP port on localhost for this stream.  If omitted, ports are
        assigned automatically starting at 50000.
    timestamp_col : int
        Column index (0-based) of the epoch-second timestamp in a CSV.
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
    # Binary streaming  (placeholder)
    # ------------------------------------------------------------------

    def _stream_bin(self, conn: socket.socket):
        """Stream a binary file one record at a time.

        The binary format is not yet defined.  Implement this method once
        the per-record layout is known.  record_size (bytes per record)
        is already validated and available via self.config.record_size.
        """
        raise NotImplementedError(
            f"Stream '{self.config.name}': binary streaming is not yet "
            "implemented.  Provide the record layout and this method will "
            "be filled in."
        )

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
    dataset_dir = "nclt_dataset"
    session_date = "2012-09-28"
    # Replace these with real file paths and stream names.
    # This block is intentionally minimal — streams will be added in later
    # prompts once each data source is defined.
    file_path = os.path.join(dataset_dir, "sensor_data", session_date, "odometry_mu_100hz.csv")
    print(file_path)
    configs = [
        # Example CSV stream (commented out until a real file is available):
        # StreamConfig(
        #     name="example_sensor",
        #     file_path="/path/to/sensor_data.csv",
        #     file_type=FileType.CSV,
        # ),
        StreamConfig(
            name="odometry",
            file_path=os.path.join(dataset_dir, "sensor_data", session_date, "odometry_mu_100hz.csv"),
            file_type=FileType.CSV,
        )
    ]
    print(configs)

    if not configs:
        print("No streams configured. Add StreamConfig entries to the configs list.")
    else:
        manager = StreamManager(configs)
        try:
            manager.start()
            manager.join()
        except KeyboardInterrupt:
            manager.stop()
