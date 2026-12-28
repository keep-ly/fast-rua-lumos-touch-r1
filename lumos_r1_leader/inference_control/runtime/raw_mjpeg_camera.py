"""Low-overhead V4L2 MJPEG capture for remote inference."""
from __future__ import annotations

import subprocess
import tempfile
import threading
import time


SOI = b"\xff\xd8"
EOI = b"\xff\xd9"


def extract_jpegs(buffer: bytes):
    """Return complete JPEG frames and the incomplete suffix."""
    frames = []
    while True:
        start = buffer.find(SOI)
        if start < 0:
            return frames, buffer[-1:]
        end = buffer.find(EOI, start + 2)
        if end < 0:
            return frames, buffer[start:]
        frame = buffer[start:end + 2]
        if 1024 <= len(frame) <= 2 * 1024 * 1024:
            frames.append(frame)
        buffer = buffer[end + 2:]


class RawMjpegCamera:
    def __init__(self, device, width=640, height=480, fps=30, monitor=None):
        self.device = str(device)
        self.width, self.height, self.fps = int(width), int(height), int(fps)
        self.monitor = monitor
        self.process = None
        self.thread = None
        self.stop = threading.Event()
        self.cv = threading.Condition()
        self.latest = None
        self.sequence = 0
        self.delivered_sequence = 0
        self.failure = None
        self.info_by_id = {}
        self.stderr = None

    def connect(self):
        if self.process is not None:
            raise RuntimeError("raw MJPEG camera is already connected")
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-fflags", "nobuffer",
            "-f", "v4l2", "-input_format", "mjpeg",
            "-video_size", f"{self.width}x{self.height}", "-framerate", str(self.fps),
            "-i", self.device, "-an", "-c:v", "copy", "-f", "mjpeg", "pipe:1",
        ]
        # A file avoids a rarely noticed deadlock: ffmpeg can fill a stderr
        # pipe while the camera reader is busy consuming stdout.
        self.stderr = tempfile.TemporaryFile()
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=self.stderr, bufsize=0)
        self.thread = threading.Thread(target=self._reader, name="raw-mjpeg-camera", daemon=True)
        self.thread.start()

    def _reader(self):
        buffer = b""
        try:
            while not self.stop.is_set():
                chunk = self.process.stdout.read(65536)
                if not chunk:
                    if self.process.poll() is not None:
                        self.stderr.seek(0)
                        error = self.stderr.read().decode("utf-8", "replace").strip()
                        raise RuntimeError(f"ffmpeg MJPEG capture exited: {error}")
                    continue
                frames, buffer = extract_jpegs(buffer + chunk)
                for frame in frames:
                    stamp = time.monotonic()
                    with self.cv:
                        self.sequence += 1
                        self.latest = (frame, stamp, self.sequence)
                        self.cv.notify_all()
        except Exception as exc:
            with self.cv:
                self.failure = exc
                self.cv.notify_all()

    def async_read(self, timeout_ms=500):
        started = time.monotonic()
        deadline = started + timeout_ms / 1000.0
        with self.cv:
            while self.sequence <= self.delivered_sequence and self.failure is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"raw MJPEG camera timeout after {timeout_ms} ms")
                self.cv.wait(remaining)
            if self.failure is not None:
                raise RuntimeError(str(self.failure))
            frame, stamp, sequence = self.latest
            self.delivered_sequence = sequence
            self.info_by_id[id(frame)] = (stamp, sequence, started)
            while len(self.info_by_id) > 16:
                del self.info_by_id[next(iter(self.info_by_id))]
        if self.monitor:
            self.monitor.event("camera.delivered_frame", stamp - started)
        return frame

    def frame_info(self, frame):
        with self.cv:
            return self.info_by_id.get(id(frame))

    def disconnect(self):
        self.stop.set()
        process = self.process
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait(timeout=2)
        if self.thread is not None:
            self.thread.join(timeout=2)
        self.thread = None
        self.process = None
        if self.stderr is not None:
            self.stderr.close()
            self.stderr = None
