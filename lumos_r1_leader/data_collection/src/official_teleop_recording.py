#!/usr/bin/env python3
"""Run the verified official teleop entry and publish passive recording samples.

All motion mapping, calibration, clipping, rate limiting, and cleanup remain in
the verified product teleoperation source.  This wrapper only observes
the commands that the official entry has already sent and publishes feedback on
localhost for ``record_lerobot_v3.py``.
An explicit recording startup tolerance overrides only the verified pose guard
in memory; the official SDK and entry files are never rewritten.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import socket
import signal
import sys
import time
import json
import hashlib
import threading
import math
import ast

from protocol import DEFAULT_HOST, DEFAULT_PORT, encode_packet, make_packet, clock_identity, sdk_result, sdk_identity

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OFFICIAL_ENTRY = PROJECT_ROOT / "teleoperation" / "upstream" / "stararm102_lumos_teleop.py"
DEFAULT_CALIBRATION = PROJECT_ROOT / "teleoperation" / "config" / "calibration.json"
DEFAULT_SDK_ROOT = PROJECT_ROOT / "teleoperation" / "vendor" / "startouch_sdk"


def startup_pose_report(current, calibration, tolerance=.15):
    """Explain the effective startup guard without changing the returned pose."""
    current = [float(value) for value in current]
    reference = [float(value) for value in calibration['lumos_home_rad']]
    if len(current) != 6 or len(reference) != 6 or not all(math.isfinite(v) for v in current+reference):
        raise ValueError('startup diagnostic requires six finite current/reference angles')
    delta = [now-home for now, home in zip(current, reference)]
    return dict(current_rad=current, reference_rad=reference, delta_rad=delta,
                reference_deg=[math.degrees(v) for v in reference],
                delta_deg=[math.degrees(v) for v in delta],
                threshold_rad=tolerance, outside_joints=[i+1 for i,v in enumerate(delta) if abs(v)>tolerance])


def diagnose_leader_read(original, *values, **kwargs):
    """Observe bytes and thread CPU time; preserve the SDK result and exceptions."""
    leader = values[0] if values else kwargs.get('leader')
    uart = getattr(leader, 'uart', None)
    real_read = getattr(uart, 'read', None)
    diagnostic = dict(serial_observed=False, bytes_read=0, read_calls=0,
                      semantics='consumed bytes only; not validated fresh joint replies')
    patched = False
    had_instance_read = hasattr(uart, '__dict__') and 'read' in vars(uart)
    old_instance_read = vars(uart).get('read') if had_instance_read else None
    handlers = getattr(leader, 'response_handle_funcs', None)
    monitor_code = getattr(leader, 'CODE_QUERY_SERVO_MONITOR', None)
    monitor_handler = handlers.get(monitor_code) if isinstance(handlers, dict) else None
    diagnostic['validated_monitor_ids'] = []
    diagnostic['monitor_handler_observed'] = callable(monitor_handler)
    def pending_bytes():
        try:
            return int(uart.in_waiting)
        except Exception:
            return None
    diagnostic['pending_bytes_before'] = pending_bytes()
    def observed_monitor(param_bytes):
        result = monitor_handler(param_bytes)
        if isinstance(param_bytes, (bytes, bytearray)) and len(param_bytes) == 16:
            diagnostic['validated_monitor_ids'].append(param_bytes[0])
        return result
    def observed_read(*args, **kw):
        result = real_read(*args, **kw)
        diagnostic['read_calls'] += 1
        if isinstance(result, (bytes, bytearray)):
            diagnostic['bytes_read'] += len(result)
        return result
    if callable(real_read) and hasattr(uart, '__dict__'):
        try:
            uart.read = observed_read
            patched = True
            diagnostic['serial_observed'] = True
        except (AttributeError, TypeError):
            pass
    started = time.monotonic_ns()
    cpu_started = time.thread_time_ns()
    if callable(monitor_handler):
        handlers[monitor_code] = observed_monitor
    try:
        result = original(*values, **kwargs)
    finally:
        diagnostic['elapsed_ns'] = time.monotonic_ns() - started
        diagnostic['thread_cpu_ns'] = time.thread_time_ns() - cpu_started
        diagnostic['non_cpu_ns'] = max(0, diagnostic['elapsed_ns'] - diagnostic['thread_cpu_ns'])
        diagnostic['pending_bytes_after'] = pending_bytes()
        if callable(monitor_handler):
            handlers[monitor_code] = monitor_handler
        if patched:
            if had_instance_read:
                uart.read = old_instance_read
            else:
                del uart.read
    return result, diagnostic


class FeedbackSampler:
    """Host-clock scheduler; skips missed ticks instead of fabricating catch-up samples."""

    def __init__(self, rate, callback, on_error):
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError('feedback rate must be finite and positive')
        self.period_ns = round(1e9 / rate)
        self.callback, self.on_error = callback, on_error
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name='follower-feedback', daemon=True)
        self.error = None

    def start(self):
        self.thread.start()

    def _run(self):
        scheduled = time.monotonic_ns()
        missed = 0
        while not self.stop_event.is_set():
            if self.stop_event.wait(max(0, scheduled-time.monotonic_ns()) / 1e9):
                break
            started = time.monotonic_ns()
            timing = dict(mode='independent', period_ns=self.period_ns, scheduled_ns=scheduled,
                          started_ns=started, lateness_ns=max(0, started-scheduled),
                          missed_periods_total=missed, clock_semantics='host polling; not motor sample time')
            try:
                self.callback(timing)
            except Exception as exc:
                self.error = exc
                try:
                    self.on_error(exc)
                finally:
                    self.stop_event.set()
                break
            scheduled += self.period_ns
            now = time.monotonic_ns()
            if scheduled <= now:
                skipped = (now-scheduled) // self.period_ns + 1
                missed += skipped
                scheduled += skipped * self.period_ns

    def stop(self):
        self.stop_event.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=2)
            if self.thread.is_alive():
                raise RuntimeError('feedback read did not finish; SDK cleanup must not race with an active read')


def load_official_entry(path: Path, startup_tolerance=.15):
    """Patch the verified startup guard in memory only; fail closed on source drift."""
    if not math.isfinite(startup_tolerance) or startup_tolerance <= 0:
        raise ValueError('startup tolerance must be finite and positive')
    if not path.is_file():
        raise RuntimeError(f"official entry not found: {path}")
    spec = importlib.util.spec_from_file_location("verified_stararm102_lumos_teleop", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import official entry: {path}")
    module = importlib.util.module_from_spec(spec)
    if startup_tolerance == .15:
        spec.loader.exec_module(module)
    else:
        source = path.read_text(encoding='utf-8')
        tree = ast.parse(source, filename=str(path))
        expected = ast.parse('args.execute and any(error > 0.15 for error in home_error)', mode='eval').body
        matches = [node for node in ast.walk(tree) if isinstance(node, ast.If)
                   and ast.dump(node.test) == ast.dump(expected)]
        if len(matches) != 1:
            raise RuntimeError('official startup guard changed or ambiguous; refusing in-memory override')
        guard = matches[0]
        messages = [node for node in ast.walk(guard) if isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and node.value == 'Lumos 当前姿态与校准参考姿态相差超过 0.15 rad。请摆回参考姿态或重新校准。']
        if len(messages) != 1 or len(guard.body) != 1 or not isinstance(guard.body[0], ast.Raise):
            raise RuntimeError('official startup rejection changed; refusing in-memory override')
        # Exact AST match above identifies this comparator and no other limit.
        guard.test.values[1].args[0].elt.comparators[0].value = startup_tolerance
        messages[0].value = messages[0].value.replace('0.15 rad', f'{startup_tolerance:g} rad（数采启动容限）')
        exec(compile(tree, str(path), 'exec'), module.__dict__)
    module.recording_startup_override = dict(original_rad=.15, effective_rad=startup_tolerance,
                                            applied=startup_tolerance != .15, in_memory_only=True,
                                            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    required = ("CONTROL_RATE_HZ", "load_sdk", "main")
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise RuntimeError(f"official entry is missing required symbols: {missing}")
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Official StarArm teleop with passive LeRobot telemetry")
    parser.add_argument("--official-entry", type=Path, default=DEFAULT_OFFICIAL_ENTRY)
    parser.add_argument("--sdk-root", type=Path, default=DEFAULT_SDK_ROOT)
    parser.add_argument("--calibration-file", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--leader-port", default="/dev/ttyUSB0")
    parser.add_argument("--can", help="CAN interface; defaults to can_interface in the calibration file")
    parser.add_argument("--joint-map", default="0,1,2,3,4,5")
    parser.add_argument("--gripper", action="store_true")
    parser.add_argument("--invert-gripper", action="store_true")
    parser.add_argument("--button-disable", action="store_true", help="Disable official HD button")
    parser.add_argument("--button-id", type=int, default=7, choices=range(7,254))
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--publish-rate", type=float, default=30.0)
    parser.add_argument("--diagnostics-file", type=Path,
                        help="Optional upstream control-loop diagnostics CSV")
    parser.add_argument('--feedback-mode', choices=('independent', 'inline'), default='independent',
                        help='Independent host feedback polling; inline is the previous loop-coupled fallback')
    parser.add_argument('--startup-pose-tolerance-rad', type=float, default=.15,
                        help='Recording-only in-memory startup guard; default keeps the official 0.15rad')
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dry-check", action="store_true")
    return parser.parse_args()


def main() -> int:
    def handle_requested_stop(signum, _frame):
        print(f"\nreceived explicit stop signal {signum}; requesting official cleanup", file=sys.stderr)
        raise KeyboardInterrupt

    # An SSH transport loss must not silently remove motor support. The
    # teleoperation process is detached from the login session and ignores
    # SIGHUP. SIGINT/SIGTERM remain explicit operator stop requests routed
    # through the official entry's KeyboardInterrupt/finally cleanup.
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, handle_requested_stop)
    args = parse_args()
    if args.can is None:
        if not args.calibration_file.is_file():
            raise RuntimeError(f"calibration file not found: {args.calibration_file}")
        calibration = json.loads(args.calibration_file.read_text(encoding="utf-8"))
        args.can = calibration.get("can_interface")
        if not isinstance(args.can, str) or not args.can:
            raise RuntimeError("calibration file has no valid can_interface")
    official = load_official_entry(args.official_entry, args.startup_pose_tolerance_rad)
    # Device-specific mapping, not an old control implementation.
    official.JOINT_SIGNS = (-1.0, 1.0, 1.0, 1.0, 1.0, -1.0)
    if not 0.0 < args.publish_rate <= float(official.CONTROL_RATE_HZ):
        raise RuntimeError("publish rate must be positive and no faster than the official control rate")
    if not args.sdk_root.is_dir():
        raise RuntimeError(f"SDK root not found: {args.sdk_root}")

    print(f"OFFICIAL CONTROL ENTRY: {args.official_entry}")
    print("motion mapping and limits: executed exclusively by the official main()")
    print(f"telemetry only: udp://{args.host}:{args.port} at {args.publish_rate:g} Hz")
    print(f'feedback mode: {args.feedback_mode}; SDK calls serialized; leader I/O outside SDK lock')
    print(f'startup pose tolerance: {args.startup_pose_tolerance_rad:g} rad; '
          'recording process only; official file unchanged')
    if args.dry_check:
        print("DRY CHECK OK: official entry loaded; no serial, CAN, camera, or robot connection opened")
        return 0
    if not args.execute:
        raise RuntimeError("hardware execution requires --execute")
    if not sys.stdin.isatty():
        raise RuntimeError('teleop requires its own foreground terminal; run start_official_teleop.sh in terminal 1')

    serial_module, uservo_module, real_single_arm = official.load_sdk()
    leader_observer = [None]

    class TelemetrySingleArm:
        """Transparent proxy; it does not calculate or alter any motion target."""

        def __init__(self, *inner_args, **inner_kwargs):
            self._inner = real_single_arm(*inner_args, **inner_kwargs)
            self._sdk_lock = threading.RLock()
            self._event_lock = threading.RLock()
            self._sampler = None
            self._closed = False
            self._startup_report_done = False
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.setblocking(False)
            self._clock = clock_identity()
            self._clock['provenance'] = dict(
                official_entry_sha256=hashlib.sha256(args.official_entry.read_bytes()).hexdigest(),
                bridge_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                calibration_sha256=hashlib.sha256(args.calibration_file.read_bytes()).hexdigest()
                if args.calibration_file.is_file() else None,
                startup_pose_override=official.recording_startup_override,
                configuration={key: str(value) if isinstance(value, Path) else value
                               for key, value in vars(args).items()}, sdk_modules=sdk_identity(real_single_arm))
            self._command_sequence = 0
            self._leader_sequence = 0
            self._last_leader_sequence = None
            self._instrumentation_errors = 0
            self._last_instrumentation_error = None
            self._timing = {}
            self._send_errors = 0
            self._last_send = None
            self._period = 1.0 / args.publish_rate
            self._next_publish = time.monotonic()
            self._sequence = 0
            self._last_joint_target: list[float] | None = None
            self._last_gripper_target: float | None = None
            leader_observer[0] = self

        def __getattr__(self, name):
            value = getattr(self._inner, name)
            if not callable(value):
                return value
            def serialized(*values, **kwargs):
                with self._sdk_lock:
                    result = value(*values, **kwargs)
                if name == 'get_joint_positions' and not self._startup_report_done:
                    self._startup_report_done = True
                    try:
                        report = startup_pose_report(result, json.loads(args.calibration_file.read_text(encoding='utf-8')),
                                                     args.startup_pose_tolerance_rad)
                        print('STARTUP POSE CHECK: joint/current_rad/reference_rad/delta_deg', flush=True)
                        for i, (current, reference, delta) in enumerate(zip(report['current_rad'], report['reference_rad'], report['delta_deg']), 1):
                            print(f'  J{i}: {current:.4f} / {reference:.4f} / {delta:+.2f} deg', flush=True)
                        if report['outside_joints']:
                            print(f'Outside effective {args.startup_pose_tolerance_rad:g}rad guard: {report["outside_joints"]}. '
                                  'Return to the calibrated pose before starting. Keep teleop running between recordings; '
                                  'q stops only the recorder. Calibration and motion mapping are unchanged.', flush=True)
                    except Exception as exc:
                        print(f'Startup pose diagnostic unavailable: {exc}', file=sys.stderr)
                return result
            return serialized

        def set_joint_raw(self, positions, velocities):
            waiting = time.monotonic_ns()
            with self._sdk_lock:
                started = time.monotonic_ns()
                result = self._inner.set_joint_raw(positions, velocities)
                ended = time.monotonic_ns()
            with self._event_lock:
                self._last_joint_target = [float(value) for value in positions]
                self._command_event('joint', started, ended, self._last_joint_target, [float(v) for v in velocities], result, started-waiting)
            return result

        def setGripperPosition(self, position):
            waiting = time.monotonic_ns()
            with self._sdk_lock:
                started = time.monotonic_ns()
                result = self._inner.setGripperPosition(position)
                ended = time.monotonic_ns()
            with self._event_lock:
                self._last_gripper_target = float(position)
                self._command_event('gripper', started, ended, [float(position)], None, result, started-waiting)
                if args.feedback_mode == 'independent' and self._sampler is None and self._last_joint_target is not None:
                    self._sampler = FeedbackSampler(args.publish_rate, self._publish_sample, self._sampling_failed)
                    self._sampler.start()
            if args.feedback_mode == 'inline':
                self._publish_if_due()
            return result

        def _send(self, payload, kind, sequence):
            with self._event_lock:
                self._send_locked(payload, kind, sequence)

        def _send_locked(self, payload, kind, sequence):
            started = time.monotonic_ns()
            try:
                size = self._sock.sendto(payload, (args.host, args.port))
                status = 'sendto_returned'
            except OSError as exc:
                self._send_errors += 1
                size = None
                status = str(exc)
            self._last_send = dict(kind=kind, sequence=sequence, start_ns=started,
                                   end_ns=time.monotonic_ns(), bytes=size, status=status)

        def _command_event(self, channel, started, ended, target, velocities, result, lock_wait_ns=0):
            event = dict(kind='command', channel=channel, sequence=self._command_sequence,
                         start_ns=started, end_ns=ended, target=target, velocities=velocities,
                         clock={key: self._clock[key] for key in ('clock', 'boot_id', 'stream_id')},
                         hardware_ns=None, hardware_clock=None,
                         result='sdk_call_returned', sdk_return=sdk_result(result), sdk_lock_wait_ns=lock_wait_ns,
                         leader_sequence=self._last_leader_sequence,
                         previous_send=self._last_send, send_errors=self._send_errors)
            self._timing[channel + '_command'] = event
            self._command_sequence += 1
            self._send(json.dumps(event, allow_nan=False).encode('utf-8'), 'command', event['sequence'])

        def _record_leader(self, values, started, ended, diagnostics=None):
            with self._event_lock:
                self._record_leader_locked(values, started, ended, diagnostics)

        def _record_leader_locked(self, values, started, ended, diagnostics=None):
            event = dict(kind='leader', channel='leader', sequence=self._leader_sequence,
                         start_ns=started, end_ns=ended, values=[float(value) for value in values],
                         units='degrees; channel order is official joint_map then optional gripper',
                         clock={key: self._clock[key] for key in ('clock', 'boot_id', 'stream_id')},
                         hardware_ns=None, previous_send=self._last_send, send_errors=self._send_errors)
            if diagnostics is not None:
                event['read_diagnostics'] = diagnostics
            self._last_leader_sequence = self._leader_sequence
            self._leader_sequence += 1
            self._send(json.dumps(event, allow_nan=False).encode('utf-8'), 'leader', event['sequence'])

        def _publish_if_due(self) -> None:
            now = time.monotonic()
            if now < self._next_publish:
                return
            if self._last_joint_target is None or self._last_gripper_target is None:
                return
            self._publish_sample(dict(mode='inline', period_ns=round(self._period*1e9)))
            self._next_publish += self._period
            if self._next_publish < now - self._period:
                self._next_publish = now

        def _read_feedback(self, name):
            waiting = time.monotonic_ns()
            with self._sdk_lock:
                started = time.monotonic_ns()
                value = getattr(self._inner, name)()
                ended = time.monotonic_ns()
            return value, started, ended, started-waiting

        def _sampling_failed(self, exc):
            now = time.monotonic_ns()
            event = dict(kind='telemetry_error', sequence=self._sequence, start_ns=now, end_ns=now,
                         error=str(exc)[:1024], clock={key: self._clock[key] for key in ('clock', 'boot_id', 'stream_id')})
            self._send(json.dumps(event, allow_nan=False).encode('utf-8'), 'telemetry_error', self._sequence)
            print(f'FEEDBACK SAMPLER FAILED: {exc}; recording must stop; official control continues', file=sys.stderr)

        def _publish_sample(self, sampling):
            with self._event_lock:
                action = [*self._last_joint_target, self._last_gripper_target]
                action_snapshot_ns = time.monotonic_ns()
                timing = dict(self._timing)
                previous_send = self._last_send
                send_errors = self._send_errors
                instrumentation_errors = self._instrumentation_errors
                last_instrumentation_error = self._last_instrumentation_error
            follower, joint_start, joint_end, joint_wait = self._read_feedback('get_joint_positions')
            follower = [float(value) for value in follower]
            follower_gripper, gripper_start, gripper_end, gripper_wait = self._read_feedback('get_gripper_position')
            follower_gripper = float(follower_gripper)
            gripper_metadata = dict(available=False)
            getter = getattr(self._inner, 'get_gripper_state', None)
            if getter is not None:
                meta_start = time.monotonic_ns()
                try:
                    state, meta_start, meta_end, meta_wait = self._read_feedback('get_gripper_state')
                    gripper_metadata = dict(available=True, fields={name: sdk_result(getattr(state, name, None))
                        for name in ('feedback_age_ms', 'feedback_valid', 'error_code', 'position', 'distance_m',
                                     'motor_position_rad', 'motor_velocity_rad_s', 'effort_nm', 'commanded_effort_nm',
                                     'mos_temperature_c', 'rotor_temperature_c', 'enabled', 'force_control_active')},
                        sdk_lock_wait_ns=meta_wait, sdk_read_end_ns=meta_end)
                except Exception as exc:
                    gripper_metadata = dict(available=False, error=str(exc))
                gripper_metadata.update(read_start_ns=meta_start, read_end_ns=time.monotonic_ns())
            joint_diagnostics = {}
            for name in ('get_joint_velocities', 'get_joint_torques'):
                getter = getattr(self._inner, name, None)
                if getter is None:
                    joint_diagnostics[name] = dict(available=False)
                    continue
                meta_start = time.monotonic_ns()
                try:
                    values, meta_start, meta_end, meta_wait = self._read_feedback(name)
                    joint_diagnostics[name] = dict(available=True, values=[sdk_result(float(value)) for value in values],
                                                  sdk_lock_wait_ns=meta_wait, sdk_read_end_ns=meta_end)
                except Exception as exc:
                    joint_diagnostics[name] = dict(available=False, error=str(exc))
                joint_diagnostics[name].update(read_start_ns=meta_start, read_end_ns=time.monotonic_ns())
            packet = make_packet(
                sequence=self._sequence,
                monotonic_ns=time.monotonic_ns(),
                action=action,
                observation=[*follower, follower_gripper],
                timing=dict(timing, clock=self._clock,
                            action_snapshot_ns=action_snapshot_ns,
                            joint_feedback_start_ns=joint_start, joint_feedback_end_ns=joint_end,
                            gripper_feedback_start_ns=gripper_start, gripper_feedback_end_ns=gripper_end,
                            hardware_ns=None, hardware_clock=None, sdk_cache_age_ns=None,
                            gripper_metadata=gripper_metadata, previous_send=previous_send,
                            sampling=dict(sampling, feedback_end_ns=gripper_end, cycle_end_ns=time.monotonic_ns(),
                                          joint_sdk_lock_wait_ns=joint_wait, gripper_sdk_lock_wait_ns=gripper_wait),
                            joint_diagnostics=joint_diagnostics,
                            instrumentation_errors=instrumentation_errors,
                            last_instrumentation_error=last_instrumentation_error,
                            send_errors=send_errors),
            )
            self._send(encode_packet(packet), 'sample', packet['sequence'])
            self._sequence += 1

        def cleanup(self):
            if self._closed:
                return
            if self._sampler is not None:
                self._sampler.stop()
            try:
                with self._sdk_lock:
                    return self._inner.cleanup()
            finally:
                self._closed = True
                self._sock.close()

    def instrumented_load_sdk():
        return serial_module, uservo_module, TelemetrySingleArm

    official.load_sdk = instrumented_load_sdk
    original_read_leader = getattr(official, 'read_leader', None)
    if original_read_leader is not None:
        def observed_read_leader(*values, **kwargs):
            from official_serial_diagnostic import install
            install(values[0] if values else kwargs['leader'])
            started = time.monotonic_ns()
            result, diagnostics = diagnose_leader_read(original_read_leader, *values, **kwargs)
            diagnostics['transport_mode'] = 'official'
            ended = time.monotonic_ns()
            if leader_observer[0] is not None:
                try:
                    leader_observer[0]._record_leader(result, started, ended, diagnostics)
                except Exception as exc:
                    # A passive observer failure must not trigger official motor cleanup.
                    observer = leader_observer[0]
                    observer._instrumentation_errors += 1
                    observer._last_instrumentation_error = dict(monotonic_ns=time.monotonic_ns(), error=str(exc)[:1024])
            return result
        official.read_leader = observed_read_leader
    official_args = [
        str(args.official_entry),
        "--leader-port", args.leader_port,
        "--can", args.can,
        "--joint-map", args.joint_map,
        "--calibration-file", str(args.calibration_file),
        "--gripper",
        "--execute",
    ]
    if args.invert_gripper:
        official_args.append("--invert-gripper")
    official_args.extend(["--button-id", str(args.button_id)])
    if args.button_disable:
        official_args.append("--button-disable")
    if args.diagnostics_file is not None:
        args.diagnostics_file.parent.mkdir(parents=True, exist_ok=True)
        official_args.extend(["--diagnostics-file", str(args.diagnostics_file)])
    if not args.gripper:
        raise RuntimeError("recording requires --gripper to preserve the verified seven-channel setup")

    os.chdir(args.sdk_root)
    sys.argv = official_args
    return int(official.main())


if __name__ == "__main__":
    raise SystemExit(main())
