"""Observed rates only. No motor construction, commands or CAN configuration."""
import argparse
from collections import deque
import json
from pathlib import Path
import socket
import threading
import time


class FrequencyMonitor:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.start = clock()
        self.events = {}
        self.lock = threading.Lock()

    def event(self, name, latency=None):
        now = self.clock()
        with self.lock:
            row = self.events.setdefault(name, {'count': 0, 'times': deque(maxlen=4096),
                                                'latencies': deque(maxlen=4096)})
            row['count'] += 1
            row['times'].append(now)
            if latency is not None:
                row['latencies'].append(float(latency))

    def snapshot(self, window=5.0):
        now = self.clock()
        duration = min(window, now-self.start)
        with self.lock:
            result = {}
            for name, row in self.events.items():
                times = [t for t in row['times'] if now-window < t <= now]
                gaps = [b-a for a, b in zip(times, times[1:])]
                latencies = sorted(row['latencies'])
                result[name] = {'total': row['count'],
                    'observed_hz': len(times)/duration if duration > 0 else None,
                    'window_seconds': duration,
                    'mean_interval_ms': 1000*sum(gaps)/len(gaps) if gaps else None,
                    'max_interval_ms': 1000*max(gaps) if gaps else None,
                    'latency_p95_ms_recent': 1000*latencies[int(.95*(len(latencies)-1))] if latencies else None,
                    'window_truncated': len(row['times']) == 4096 and row['times'][0] > now-window}
        return {'monotonic_seconds': now, 'stages': result}

    def call(self, name, function, *args, **kwargs):
        start = self.clock()
        value = function(*args, **kwargs)
        self.event(name, self.clock()-start)
        return value


class MonitoredCamera:
    """Wrap an existing capture; delivered frames are not sensor exposure FPS."""
    def __init__(self, capture, monitor):
        self.capture, self.monitor = capture, monitor

    def read(self):
        start = self.monitor.clock()
        ok, frame = self.capture.read()
        self.monitor.event('camera.delivered_frame' if ok else 'camera.read_failure',
                           self.monitor.clock()-start)
        return ok, frame


def main():
    parser = argparse.ArgumentParser(description='Passive camera/CAN observed frequency monitor; no motor commands')
    parser.add_argument('--can')
    parser.add_argument('--camera', help='Optional camera device; do not use while another process owns it')
    parser.add_argument('--seconds', type=float, default=30)
    parser.add_argument('--report', required=True)
    args = parser.parse_args()
    if not (args.can or args.camera) or args.seconds <= 0:
        parser.error('Specify --can and/or --camera and positive --seconds')
    report = Path(args.report)
    if report.exists():
        parser.error('Refusing to overwrite existing report')
    report.parent.mkdir(parents=True, exist_ok=True)
    monitor = FrequencyMonitor()
    stop = threading.Event()
    errors = []
    workers = []

    def can_worker():
        try:
            with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as sock:
                sock.bind((args.can,))
                sock.settimeout(.2)
                while not stop.is_set():
                    try:
                        data, _, flags, _ = sock.recvmsg(72)
                    except socket.timeout:
                        continue
                    identifier = int.from_bytes(data[:4], 'little')
                    direction = 'local_tx_echo' if flags & socket.MSG_DONTROUTE else 'bus_rx'
                    monitor.event(f'can.{direction}.0x{identifier:08x}')
        except Exception as exc:
            errors.append(f'CAN: {exc}')
            stop.set()

    def camera_worker():
        capture = None
        try:
            import cv2
            capture = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
            if not capture.isOpened():
                raise RuntimeError('Cannot open camera')
            camera = MonitoredCamera(capture, monitor)
            while not stop.is_set():
                ok, _ = camera.read()
                if not ok:
                    raise RuntimeError('Camera read failed')
        except Exception as exc:
            errors.append(f'Camera: {exc}')
            stop.set()
        finally:
            if capture is not None:
                capture.release()

    for enabled, worker in ((args.can, can_worker), (args.camera, camera_worker)):
        if enabled:
            thread = threading.Thread(target=worker, daemon=True)
            thread.start()
            workers.append(thread)
    deadline = time.monotonic()+args.seconds
    try:
        with report.open('x', encoding='utf8') as output:
            while not stop.wait(min(5, max(0, deadline-time.monotonic()))):
                snapshot = monitor.snapshot()
                snapshot['errors'] = list(errors)
                line = json.dumps(snapshot, ensure_ascii=False)+'\n'
                if output.tell()+len(line.encode('utf8')) > 10*1024*1024:
                    raise RuntimeError('Report reached 10 MiB cap')
                output.write(line)
                output.flush()
                print(line, end='', flush=True)
                if time.monotonic() >= deadline:
                    break
            if errors:
                raise RuntimeError('; '.join(errors))
    finally:
        stop.set()
        for thread in workers:
            thread.join(timeout=1)


if __name__ == '__main__':
    main()
