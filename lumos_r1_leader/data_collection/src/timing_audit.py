"""Persistent host timing evidence; never claims hardware synchronization."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import platform
import queue
import shutil
import socket
import threading
import time
import uuid
import sys
import struct
from protocol import clock_identity, decode_packet, MAX_PACKET_BYTES


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as out:
        json.dump(value, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.flush()
        os.fsync(out.fileno())


class TimingAudit:
    """Receive and journal ALL delivered events, including unselected samples.

    Every delivered event is journaled. A single latest-sample cache is only a
    recorder view; replacing it never removes raw evidence, even during review.
    """
    def __init__(self, root, sock, configuration):
        self.directory = Path(root) / 'timing_audit' / str(uuid.uuid4())
        self.directory.mkdir(parents=True)
        self.clock = clock_identity()
        self.error = None
        self.queue = queue.Queue(maxsize=1)
        self._cache_lock = threading.Lock()
        self.sample_events = 0
        self.raw_events = 0
        self.cache_replacements = 0
        self.latest_publish_ns = 0
        self.latest_feedback_ns = 0
        self.sequences = {}
        self.closed = False
        self.stop = threading.Event()
        self.minimum_free_bytes = int(configuration.get('min_free_space_mb', 256) * 1024 * 1024)
        self.sock = sock
        self.udp_rx_overflow_total = 0
        self._overflow_enabled = False
        if sys.platform.startswith('linux') and hasattr(sock, 'recvmsg'):
            try:
                # Linux SO_RXQ_OVFL: cumulative drops on THIS socket, not host-wide.
                sock.setsockopt(socket.SOL_SOCKET, 40, 1)
                self._overflow_enabled = True
            except OSError:
                pass
        self.attempt = None
        self.raw = (self.directory / 'robot_events.jsonl').open('x', encoding='utf-8')
        sources = {}
        for name in ('protocol.py', 'timing_audit.py', 'record_lerobot_v3.py',
                     'official_teleop_recording.py', 'official_serial_diagnostic.py',
                     'isolated_video.py', 'save_transaction.py'):
            path = Path(__file__).parent / name
            sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.session_id = self.directory.name
        write_json(self.directory / 'session.json', dict(
            schema_version=3, utc_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(),
            clock=self.clock, configuration=configuration, sources_sha256=sources,
            python=platform.python_version(), platform=platform.platform(),
            pairing='legacy_latest_after_camera_read', camera_hardware_timestamp='unavailable',
            robot_hardware_timestamp='unavailable', feedback_semantics='SDK read; cache age unknown',
            action_semantics='last joint and gripper SDK calls that returned; execution acknowledgement unknown',
            coverage='all UDP events delivered during this recording session; UDP loss must be audited',
            udp_receive_buffer_bytes=sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF),
            udp_socket_overflow_counter_enabled=self._overflow_enabled))
        self.thread = threading.Thread(target=self._receive, daemon=True)
        self.thread.start()

    def _receive(self):
        try:
            next_disk_check = 0
            while not self.stop.is_set():
                if time.monotonic_ns() >= next_disk_check:
                    if shutil.disk_usage(self.directory).free < self.minimum_free_bytes:
                        raise OSError('free disk space below configured audit reserve')
                    next_disk_check = time.monotonic_ns() + 1_000_000_000
                try:
                    if self._overflow_enabled:
                        payload, ancillary, flags, peer = self.sock.recvmsg(
                            MAX_PACKET_BYTES + 1, socket.CMSG_SPACE(4))
                        for level, kind, data in ancillary:
                            if level == socket.SOL_SOCKET and kind == 40 and len(data) >= 4:
                                self.udp_rx_overflow_total = struct.unpack('=I', data[:4])[0]
                    else:
                        payload, peer = self.sock.recvfrom(MAX_PACKET_BYTES + 1)
                except BlockingIOError:
                    self.stop.wait(0.001)
                    continue
                received = time.monotonic_ns()
                if peer[0] not in ('127.0.0.1', '::1'):
                    continue
                if len(payload) > MAX_PACKET_BYTES:
                    raise ValueError('oversize UDP event')
                event = json.loads(payload)
                if event.get('kind') not in ('command', 'leader', 'telemetry_error'):
                    event = decode_packet(payload)
                clock = event.get('clock') if event.get('kind') in ('command', 'leader', 'telemetry_error') else event.get('timing', {}).get('clock')
                if not clock or not clock.get('boot_id') or clock['boot_id'] != self.clock['boot_id'] or clock.get('clock') != self.clock['clock']:
                    raise RuntimeError('V2 requires instrumented bridge on the same Linux boot/clock')
                self.raw.write(json.dumps(dict(receive_ns=received, event=event,
                    udp_rx_overflow_total=self.udp_rx_overflow_total), allow_nan=False) + '\n')
                self.raw.flush()
                self.raw_events += 1
                key = clock['stream_id'] + '/' + event.get('kind', 'sample')
                summary = self.sequences.setdefault(key, dict(first=event['sequence'], last=None, count=0))
                summary['last'] = event['sequence']
                summary['count'] += 1
                if event.get('kind') == 'telemetry_error':
                    raise RuntimeError(f'feedback sampler failed: {event.get("error", "unknown error")}')
                if event.get('kind') not in ('command', 'leader'):
                    event['receive_ns'] = received
                    with self._cache_lock:
                        if not self.queue.empty():
                            self.queue.get_nowait()
                            self.cache_replacements += 1
                        self.queue.put_nowait((event, peer))
                        self.sample_events += 1
                        self.latest_publish_ns = event['monotonic_ns']
                        timing = event.get('timing', {})
                        self.latest_feedback_ns = min(timing['joint_feedback_end_ns'], timing['gripper_feedback_end_ns'])
        except Exception as exc:
            self.error = exc
            try:
                write_json(self.directory / 'receiver_failure.json', dict(error=str(exc), monotonic_ns=time.monotonic_ns()))
            except Exception:
                pass

    def recvfrom(self, size):
        if self.error:
            raise RuntimeError(f'timing audit receiver failed: {self.error}')
        with self._cache_lock:
            try:
                event, peer = self.queue.get_nowait()
            except queue.Empty:
                raise BlockingIOError
        return json.dumps(event).encode('utf-8'), peer

    def wait_for_history(self, minimum=2, timeout=5):
        deadline = time.monotonic() + timeout
        while self.sample_events < minimum:
            self.check()
            if time.monotonic() >= deadline:
                raise RuntimeError('insufficient raw robot pre-roll samples')
            time.sleep(.005)

    def wait_for_after(self, reference_ns, timeout=2):
        deadline = time.monotonic() + timeout
        while self.latest_feedback_ns <= reference_ns:
            self.check()
            if time.monotonic() >= deadline:
                raise RuntimeError('missing post-roll robot sample for offline interpolation')
            time.sleep(.005)

    def check(self):
        if self.error:
            raise RuntimeError(f'timing audit receiver failed: {self.error}')

    def begin(self, episode):
        self.episode = episode
        self.attempt_id = str(uuid.uuid4())
        self.attempt = (self.directory / f'episode_{episode:06d}_{self.attempt_id}.jsonl').open('x', encoding='utf-8')

    def frame(self, value):
        if self.error:
            raise RuntimeError(f'timing audit failed: {self.error}')
        self.attempt.write(json.dumps(dict(kind='frame', **value), allow_nan=False) + '\n')
        self.attempt.flush()

    def finish(self, status, **extra):
        if self.attempt is None:
            return
        self.attempt.write(json.dumps(dict(kind='outcome', status=status, episode_index=self.episode,
                                         monotonic_ns=time.monotonic_ns(), **extra), ensure_ascii=False) + '\n')
        self.attempt.flush()
        os.fsync(self.attempt.fileno())
        self.attempt.close()
        self.attempt = None

    def close(self):
        if self.closed:
            self.check()
            return
        self.finish('interrupted_or_failed')
        self.stop.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise RuntimeError('timing receiver did not stop')
        self.raw.flush()
        os.fsync(self.raw.fileno())
        self.raw.close()
        self.closed = True
        write_json(self.directory / 'receiver_summary.json', dict(
            status='failed' if self.error else 'closed', raw_events=self.raw_events,
            sample_events=self.sample_events, cache_replacements=self.cache_replacements,
            sequences=self.sequences, monotonic_ns=time.monotonic_ns(),
            udp_rx_overflow_total=self.udp_rx_overflow_total,
            boundary_semantics='counts of received events only; not sender delivery acknowledgement'))
        if self.error:
            raise RuntimeError(f'timing audit failed: {self.error}')

    def finalized(self, status='finalize_returned'):
        write_json(self.directory / 'dataset_finalized.json',
                   dict(status=status, monotonic_ns=time.monotonic_ns()))


def frame_evidence(episode, index, fps, image, start, end, sample, write_start, write_end):
    timing = sample.get('timing', {})
    return dict(episode_index=episode, frame_index=index, dataset_timestamp=index / fps,
                image_sequence=index, image_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                camera_read_start_ns=start, camera_read_end_ns=end,
                camera_hardware_ns=None, camera_hardware_clock=None,
                camera_timestamp_semantics='host read interval; exposure and driver queue age unknown',
                robot_sequence=sample['sequence'], robot_publish_ns=sample['monotonic_ns'],
                robot_receive_ns=sample.get('receive_ns'), robot_timing=timing,
                state=sample['observation'], action=sample['action'],
                feedback_minus_image_ms=(timing['joint_feedback_end_ns'] - end) / 1e6,
                write_start_ns=write_start, write_end_ns=write_end)
