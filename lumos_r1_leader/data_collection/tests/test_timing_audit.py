import ast
import json
from pathlib import Path
import socket
import tempfile
import time
import unittest
import threading
from unittest.mock import patch

from protocol import make_packet, encode_packet, decode_packet, sdk_result, sdk_identity, MAX_PACKET_BYTES
from timing_audit import TimingAudit, frame_evidence
from analyze_timing import analyze
from official_teleop_recording import FeedbackSampler, startup_pose_report, load_official_entry, diagnose_leader_read

SRC = Path(__file__).resolve().parents[1] / 'src'


class TimingTests(unittest.TestCase):
    def test_monitor_diagnostic_preserves_handler_and_counts_valid_dispatch(self):
        from types import SimpleNamespace
        calls = []
        handler = lambda data: calls.append(data)
        leader = SimpleNamespace(CODE_QUERY_SERVO_MONITOR=42,
                                 response_handle_funcs={42: handler})
        payload = bytes([7]) + bytes(15)
        def original(obj):
            obj.response_handle_funcs[42](payload)
            return 'original-result'
        result, diagnostic = diagnose_leader_read(original, leader)
        self.assertEqual(result, 'original-result')
        self.assertEqual(calls, [payload])
        self.assertEqual(diagnostic['validated_monitor_ids'], [7])
        self.assertIs(leader.response_handle_funcs[42], handler)
        def fails(obj):
            raise OSError('read failed')
        with self.assertRaises(OSError):
            diagnose_leader_read(fails, leader)
        self.assertIs(leader.response_handle_funcs[42], handler)

    def test_leader_byte_diagnostic_preserves_result_and_restores_uart(self):
        from types import SimpleNamespace
        class UART:
            def read(self, n): return b'x'*n
        uart=UART();leader=SimpleNamespace(uart=uart);result=[1.]*7
        def original(obj):
            self.assertEqual(obj.uart.read(21), b'x'*21)
            self.assertEqual(obj.uart.read(126), b'x'*126)
            return result
        got,diag=diagnose_leader_read(original,leader)
        self.assertIs(got,result)
        self.assertTrue(diag['serial_observed'])
        self.assertEqual(diag['bytes_read'],147)
        self.assertEqual(diag['read_calls'],2)
        self.assertNotIn('read',vars(uart))
        self.assertGreaterEqual(diag['thread_cpu_ns'],0)
        self.assertGreaterEqual(diag['non_cpu_ns'],0)
        def fails(obj):
            obj.uart.read(20)
            raise OSError('original serial failure')
        with self.assertRaisesRegex(OSError,'original serial failure'):
            diagnose_leader_read(fails,leader)
        self.assertNotIn('read',vars(uart))
        saved=uart.read;uart.read=saved
        diagnose_leader_read(original,leader)
        self.assertIs(uart.read,saved)
        got,diag=diagnose_leader_read(lambda obj:result,object())
        self.assertIs(got,result)
        self.assertFalse(diag['serial_observed'])

    def test_automatic_raw_resume_preserves_data_and_checks_compatibility(self):
        from types import SimpleNamespace
        source = SRC / 'record_lerobot_v3.py'
        helper = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body
                      if isinstance(n, ast.FunctionDef) and n.name == 'resolve_raw_dataset_mode')
        env = dict(json=json)
        exec(compile(ast.Module(body=[helper], type_ignores=[]), str(source), 'exec'), env)
        resolve = env['resolve_raw_dataset_mode']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'raw'
            args = SimpleNamespace(root=root, resume=False, repo_id='hxy/test', camera='/dev/video0',
                                   width=640, height=480, fps=30, episodes=50)
            resolve(args)
            self.assertFalse(root.exists())
            (root/'meta').mkdir(parents=True)
            info = dict(codebase_version='v3.0', robot_type='stararm102_lumos_single_arm', fps=30,
                total_episodes=2, total_frames=10, features={
                'observation.state': dict(dtype='float32',shape=[7]),
                'action': dict(dtype='float32',shape=[7]),
                'episode.quality': dict(dtype='float32',shape=[1]),
                'observation.images.front': dict(dtype='video',shape=[480,640,3])})
            (root/'meta/info.json').write_text(json.dumps(info))
            with self.assertRaisesRegex(RuntimeError, 'V1'):
                resolve(args)
            audit=root/'timing_audit'/'first';audit.mkdir(parents=True)
            config={k:getattr(args,k) for k in ('repo_id','camera','width','height','fps')}
            (audit/'session.json').write_text(json.dumps(dict(schema_version=3,configuration=config)))
            with self.assertRaisesRegex(RuntimeError, 'finalized'):
                resolve(args)
            (audit/'dataset_finalized.json').write_text('{}')
            for index in range(2):
                (audit/f'commit_{index}.json').write_text(json.dumps(dict(
                    episode_index=index,frame_count=5,status='save_episode_returned')))
            before={str(f.relative_to(root)):f.read_bytes() for f in root.rglob('*') if f.is_file()}
            resolve(args)
            self.assertTrue(args.resume)
            self.assertEqual(args.episodes,50)  # Keep the existing per-run meaning.
            self.assertEqual(before,{str(f.relative_to(root)):f.read_bytes() for f in root.rglob('*') if f.is_file()})
            args.fps=20
            with self.assertRaisesRegex(RuntimeError, 'FPS'):
                resolve(args)
            args.fps=30;args.repo_id='hxy/other'
            with self.assertRaisesRegex(RuntimeError, 'repo_id'):
                resolve(args)
            args.repo_id='hxy/test'
            (root/'synchronization').mkdir()
            with self.assertRaisesRegex(RuntimeError, 'original raw'):
                resolve(args)

    def test_frame_receiver_recovery_keeps_age_and_image_limits(self):
        source = SRC / 'record_lerobot_v3.py'
        parsed = ast.parse(source.read_text(encoding='utf-8'))
        definitions = [
            n for n in parsed.body
            if (
                isinstance(n, ast.FunctionDef) and n.name == 'fresh_frame_sample'
            ) or (
                isinstance(n, ast.ClassDef) and n.name == 'SamplePairingUnavailable'
            )
        ]
        from types import SimpleNamespace
        ticks = [1.0]
        old = {'monotonic_ns': 674_000_000}
        fresh = {'monotonic_ns': 999_000_000}
        available = [old]
        def release_receiver(delay):
            ticks[0] += delay
            available[0] = fresh
        clock = SimpleNamespace(monotonic=lambda: ticks[0],
            monotonic_ns=lambda: round(ticks[0]*1e9), sleep=release_receiver)
        env = dict(time=clock, latest_packet=lambda sock, prior: available[0])
        exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), 'exec'), env)
        result, age = env['fresh_frame_sample'](None, old, 1_000_000_000, 150)
        self.assertIs(result, fresh)
        self.assertLess(age, 150)
        # A real outage cannot be accepted by extending the freshness threshold.
        available[0] = old
        clock.sleep = lambda delay: ticks.__setitem__(0, ticks[0]+delay)
        with self.assertRaisesRegex(env['SamplePairingUnavailable'], 'stale'):
            env['fresh_frame_sample'](None, old, 1_000_000_000, 150)
        # A newly published sample cannot repair a camera frame over 150 ms old.
        available[0] = {'monotonic_ns': round(ticks[0]*1e9)}
        with self.assertRaisesRegex(env['SamplePairingUnavailable'], 'image offset'):
            env['fresh_frame_sample'](None, old, 500_000_000, 150)

    def test_recording_tolerance_override_is_memory_only(self):
        source = '''from types import SimpleNamespace
CONTROL_RATE_HZ = 50
MAX_STEP_DEG = 2.5
def load_sdk(): raise AssertionError('hardware must not load')
def main(value):
    args = SimpleNamespace(execute=True)
    home_error = [value]
    if args.execute and any(error > 0.15 for error in home_error):
        raise RuntimeError("Lumos 当前姿态与校准参考姿态相差超过 0.15 rad。请摆回参考姿态或重新校准。")
    return MAX_STEP_DEG
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'official.py'
            path.write_text(source, encoding='utf-8')
            original = path.read_bytes()
            ordinary = load_official_entry(path)
            capture = load_official_entry(path, .30)
            with self.assertRaises(RuntimeError): ordinary.main(.20)
            self.assertEqual(capture.main(.20), 2.5)
            self.assertEqual(capture.main(.30), 2.5)
            with self.assertRaisesRegex(RuntimeError, '0.3 rad'): capture.main(.31)
            self.assertEqual(path.read_bytes(), original)
            # A subsequent ordinary load must still enforce the official guard.
            with self.assertRaises(RuntimeError): load_official_entry(path).main(.20)
            self.assertEqual(capture.recording_startup_override['effective_rad'], .30)
            self.assertEqual(startup_pose_report([.2]*6, {'lumos_home_rad': [0.]*6}, .30)['outside_joints'], [])

    def test_tolerance_override_rejects_source_drift_and_invalid_values(self):
        for value in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError): load_official_entry(Path('not-opened.py'), value)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'official.py'
            path.write_text('CONTROL_RATE_HZ=50\ndef load_sdk(): pass\ndef main(): pass\n')
            with self.assertRaisesRegex(RuntimeError, 'guard changed'): load_official_entry(path, .30)
    def test_startup_pose_report_preserves_reference_and_signed_errors(self):
        calibration = {'lumos_home_rad': [.1]*6}
        report = startup_pose_report([.1, .3, -.1, .1, .1, .1], calibration)
        self.assertEqual(report['outside_joints'], [2, 3])
        self.assertGreater(report['delta_deg'][1], 0)
        self.assertLess(report['delta_deg'][2], 0)
        self.assertEqual(calibration, {'lumos_home_rad': [.1]*6})
        with self.assertRaises(ValueError): startup_pose_report([float('nan')]*6, calibration)
    def clock(self):
        return dict(clock='CLOCK_MONOTONIC', boot_id='test-boot', stream_id='bridge')

    def packet(self, sequence=0):
        now = time.monotonic_ns()
        return make_packet(sequence, now, [0.] * 7, [1.] * 7,
                           dict(clock=self.clock(), joint_feedback_start_ns=now - 2000,
                                joint_feedback_end_ns=now - 1000,
                                gripper_feedback_start_ns=now - 1000,
                                gripper_feedback_end_ns=now, hardware_ns=None))

    def test_protocol_preserves_timing(self):
        packet = self.packet()
        self.assertEqual(packet, decode_packet(encode_packet(packet)))

    def test_frame_keeps_source_and_signed_offset(self):
        packet = self.packet()
        class Image:
            def tobytes(self):
                return b'image'
        end = packet['monotonic_ns'] + 1000000
        row = frame_evidence(2, 3, 30, Image(), end - 10, end, packet, end, end + 20)
        self.assertLess(row['feedback_minus_image_ms'], 0)
        self.assertEqual(row['dataset_timestamp'], .1)
        self.assertIsNone(row['camera_hardware_ns'])
        self.assertEqual(row['state'], packet['observation'])

    def run_receiver(self, events, frame=False, boot='test-boot'):
        with tempfile.TemporaryDirectory() as root:
            receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            receiver.bind(('127.0.0.1', 0))
            receiver.setblocking(False)
            sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                with patch('timing_audit.clock_identity', return_value=dict(self.clock(), boot_id=boot)):
                    audit = TimingAudit(root, receiver, dict(fps=30))
                for event in events:
                    sender.sendto(json.dumps(event).encode(), receiver.getsockname())
                deadline = time.monotonic() + 2
                while audit.sample_events < sum(e.get('kind') not in ('command', 'leader') for e in events) and not audit.error:
                    if time.monotonic() > deadline:
                        self.fail('receiver timeout')
                    time.sleep(.005)
                if boot != 'test-boot':
                    with self.assertRaises(RuntimeError):
                        audit.recvfrom(4096)
                    with self.assertRaises(RuntimeError):
                        audit.close()
                    return
                if frame:
                    payload, _ = audit.recvfrom(4096)
                    sample = json.loads(payload)
                    audit.begin(0)
                    class Image:
                        def tobytes(self): return b'image'
                    end = time.monotonic_ns()
                    audit.frame(frame_evidence(0, 0, 30, Image(), end - 100, end, sample, end, end + 10))
                    audit.finish('operator_discarded')
                    audit.begin(0)
                    audit.frame(frame_evidence(0, 0, 30, Image(), end - 100, end, sample, end, end + 10))
                    audit.finish('prepared', frame_count=1)
                    from timing_audit import write_json
                    write_json(audit.directory / f'commit_000000_{audit.attempt_id}.json', dict(status='save_episode_returned'))
                audit.close()
                audit.finalized()
                return analyze(audit.directory)
            finally:
                sender.close()
                receiver.close()

    def test_raw_commands_and_unselected_samples_retained(self):
        now = time.monotonic_ns()
        command = dict(kind='command', clock=self.clock(), sequence=0, end_ns=now, target=[0])
        report = self.run_receiver([command, self.packet(0), self.packet(1)], frame=True)
        self.assertEqual(report['transport_age_ms']['count'], 3)
        self.assertEqual(report['issues'], [])
        self.assertEqual(len(report['episodes']), 2)
        self.assertEqual(sum(e['committed'] for e in report['episodes']), 1)

    def test_gaps_reported(self):
        report = self.run_receiver([self.packet(0), self.packet(2)])
        self.assertTrue(any('sequence 0 -> 2' in issue for issue in report['warnings']))
        self.assertEqual(report['sequence_gaps'][0]['scope'], 'waiting')

    def test_recording_boundary_gap_remains_an_error(self):
        report = self.run_receiver([self.packet(0), self.packet(2)], frame=True)
        self.assertTrue(any('sequence 0 -> 2' in issue for issue in report['issues']))
        self.assertEqual(report['sequence_gaps'][0]['scope'], 'recording_or_boundary')

    def test_leader_events_are_journaled_without_replacing_follower(self):
        now = time.monotonic_ns()
        leader = dict(kind='leader', channel='leader', clock=self.clock(), sequence=0,
                      start_ns=now-100, end_ns=now, values=[2.]*7)
        report = self.run_receiver([leader, self.packet(0)], frame=True)
        self.assertEqual(report['transport_age_ms']['count'], 2)
        self.assertEqual(report['issues'], [])

    def test_leader_observer_preserves_return_even_if_audit_fails(self):
        from types import SimpleNamespace
        source = SRC / 'official_teleop_recording.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        function = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                        and node.name == 'observed_read_leader')
        original = [2.] * 7
        def fail(*args): raise OSError('audit unavailable')
        observer = SimpleNamespace(_record_leader=fail, _instrumentation_errors=0,
                                   _last_instrumentation_error=None)
        env = dict(time=time, original_read_leader=lambda *a, **kw: original, leader_observer=[observer],
                   diagnose_leader_read=diagnose_leader_read,
                   args=__import__('types').SimpleNamespace(leader_reply_mode='official'))
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), env)
        self.assertIs(env['observed_read_leader']('leader'), original)
        self.assertEqual(observer._instrumentation_errors, 1)
        self.assertIn('audit unavailable', observer._last_instrumentation_error['error'])

    def test_clock_mismatch_stops_recording(self):
        self.run_receiver([self.packet()], boot='different-boot')

    def test_waiting_over_old_queue_capacity_retains_every_raw_event(self):
        with tempfile.TemporaryDirectory() as root:
            class FakeSocket:
                count = 0
                def getsockopt(inner, level, option):
                    return 0  # Synthetic source has no kernel receive buffer.
                def recvfrom(inner, size):
                    if inner.count >= 2300:
                        raise BlockingIOError
                    inner.count += 1
                    return encode_packet(self.packet(inner.count)), ('127.0.0.1', 1)
            with patch('timing_audit.clock_identity', return_value=self.clock()):
                audit = TimingAudit(root, FakeSocket(), {})
            deadline = time.monotonic() + 5
            while audit.sample_events < 2300 and time.monotonic() < deadline:
                time.sleep(.005)
            self.assertEqual(audit.sample_events, 2300)
            self.assertIsNone(audit.error)
            self.assertEqual(audit.queue.qsize(), 1)
            payload, _ = audit.recvfrom(MAX_PACKET_BYTES)
            self.assertEqual(json.loads(payload)['sequence'], 2300)
            audit.close()
            with (audit.directory / 'robot_events.jsonl').open() as raw:
                self.assertEqual(sum(1 for _ in raw), 2300)
            self.assertEqual(audit.cache_replacements, 2299)

    def test_storage_failure_is_not_silent(self):
        with tempfile.TemporaryDirectory() as root:
            receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            receiver.bind(('127.0.0.1', 0))
            receiver.setblocking(False)
            sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                with patch('timing_audit.clock_identity', return_value=self.clock()):
                    audit = TimingAudit(root, receiver, {})
                original = audit.raw
                class FailingFile:
                    def write(self, value): raise OSError('disk full')
                    def flush(self): pass
                    def fileno(self): return original.fileno()
                    def close(self): original.close()
                audit.raw = FailingFile()
                sender.sendto(encode_packet(self.packet()), receiver.getsockname())
                audit.thread.join(timeout=2)
                self.assertIsInstance(audit.error, OSError)
                with self.assertRaises(RuntimeError): audit.recvfrom(4096)
                with self.assertRaises(RuntimeError): audit.close()
            finally:
                receiver.close()
                sender.close()

    def test_disk_reserve_stops_receiver(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as root:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
                receiver.bind(('127.0.0.1', 0))
                receiver.setblocking(False)
                with patch('timing_audit.clock_identity', return_value=self.clock()), \
                     patch('timing_audit.shutil.disk_usage', return_value=SimpleNamespace(free=0)):
                    audit = TimingAudit(root, receiver, {})
                    audit.thread.join(timeout=2)
                self.assertIsInstance(audit.error, OSError)
                with self.assertRaises(RuntimeError): audit.close()

    def test_sampler_failure_is_journaled_and_stops_collection(self):
        with tempfile.TemporaryDirectory() as root:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver, \
                 socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                receiver.bind(('127.0.0.1', 0))
                receiver.setblocking(False)
                with patch('timing_audit.clock_identity', return_value=self.clock()):
                    audit = TimingAudit(root, receiver, {})
                now = time.monotonic_ns()
                event = dict(kind='telemetry_error', sequence=0, start_ns=now, end_ns=now,
                             clock=self.clock(), error='test SDK feedback failure')
                sender.sendto(json.dumps(event).encode(), receiver.getsockname())
                audit.thread.join(timeout=2)
                self.assertIn('feedback sampler failed', str(audit.error))
                self.assertEqual(json.loads((audit.directory/'robot_events.jsonl').read_text())['event'], event)
                with self.assertRaises(RuntimeError): audit.close()

    def test_sampler_skips_overruns_without_fabricating_reads(self):
        calls = []
        observed = threading.Event()
        errors = []
        def read(timing):
            calls.append(timing)
            if len(calls) == 1:
                # Some Windows timers wake early; measure the delay rather
                # than assume one sleep exceeded four complete 20ms ticks.
                until = time.monotonic() + .09
                while time.monotonic() < until:
                    time.sleep(max(0, until-time.monotonic()))
            else:
                observed.set()
        sampler = FeedbackSampler(50, read, errors.append)
        sampler.start()
        try:
            self.assertTrue(observed.wait(2))
        finally:
            sampler.stop()
        self.assertFalse(errors)
        self.assertGreaterEqual(calls[1]['missed_periods_total'], 4)
        self.assertGreaterEqual(calls[1]['scheduled_ns']-calls[0]['scheduled_ns'], 100_000_000)

    def test_sampler_read_failure_does_not_retry_or_call_cleanup(self):
        errors = []
        observed = threading.Event()
        def fail(timing): raise OSError('feedback read failed')
        def on_error(exc): errors.append(exc); observed.set()
        sampler = FeedbackSampler(30, fail, on_error)
        sampler.start()
        self.assertTrue(observed.wait(2))
        sampler.stop()
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(sampler.error, OSError)

    def test_bridge_proxy_keeps_commands_and_records_intervals(self):
        import hashlib
        from types import SimpleNamespace
        from protocol import clock_identity
        source = SRC / 'official_teleop_recording.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        proxy = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'TelemetrySingleArm')
        class Arm:
            def __init__(self): self.calls = []; self.reading = False
            def set_joint_raw(self, p, v):
                if self.reading: raise AssertionError('SDK concurrent access')
                self.calls.append((p, v)); return 'joint-result'
            def setGripperPosition(self, p): self.calls.append(p); return 'gripper-result'
            def get_joint_positions(self):
                self.reading = True
                time.sleep(.005)
                self.reading = False
                return [1.] * 6
            def get_gripper_position(self): return .5
            def get_joint_velocities(self): return [0.2] * 6
            def get_joint_torques(self): return [0.1] * 6
            def get_gripper_state(self):
                return SimpleNamespace(feedback_valid=True, feedback_age_ms=2., error_code=0, effort_nm=.03)
            def cleanup(self):
                if self.reading: raise AssertionError('cleanup races with feedback read')
                self.calls.append('cleanup')
        class Sock:
            def __init__(self, *args): self.payloads = []
            def setblocking(self, v): pass
            def sendto(self, payload, address): self.payloads.append(payload)
            def close(self): pass
        env = dict(real_single_arm=Arm, socket=SimpleNamespace(socket=Sock, AF_INET=2, SOCK_DGRAM=2),
                   args=SimpleNamespace(publish_rate=30, feedback_mode='inline', startup_pose_tolerance_rad=.15,
                                        official_entry=source, calibration_file=source,
                                        host='127.0.0.1', port=58080), time=time, Path=Path,
                   hashlib=hashlib, __file__=str(source), clock_identity=clock_identity,
                   json=json, make_packet=make_packet, encode_packet=encode_packet, leader_observer=[None],
                   threading=threading, FeedbackSampler=FeedbackSampler, startup_pose_report=startup_pose_report,
                   sys=__import__('sys'), official=SimpleNamespace(recording_startup_override={'effective_rad': .15}))
        env.update(sdk_result=sdk_result, sdk_identity=sdk_identity)
        exec(compile(ast.Module(body=[proxy], type_ignores=[]), str(source), 'exec'), env)
        arm = env['TelemetrySingleArm']()
        leader_started = time.monotonic_ns()
        arm._record_leader([2.] * 7, leader_started, time.monotonic_ns())
        positions, velocities = [0.] * 6, [1.] * 6
        self.assertEqual(arm.set_joint_raw(positions, velocities), 'joint-result')
        self.assertEqual(arm.setGripperPosition(.3), 'gripper-result')
        self.assertEqual(arm._inner.calls, [(positions, velocities), .3])
        self.assertEqual(len(arm._sock.payloads), 4)
        packet = decode_packet(arm._sock.payloads[-1])
        self.assertEqual(packet['action'], positions + [.3])
        self.assertEqual(packet['timing']['joint_command']['sdk_return'], 'joint-result')
        self.assertEqual(packet['timing']['joint_command']['leader_sequence'], 0)
        self.assertTrue(packet['timing']['gripper_metadata']['fields']['feedback_valid'])
        self.assertEqual(packet['timing']['gripper_metadata']['fields']['feedback_age_ms'], 2.)
        self.assertEqual(packet['timing']['previous_send']['kind'], 'command')
        self.assertEqual(packet['timing']['joint_diagnostics']['get_joint_velocities']['values'], [.2]*6)
        self.assertLessEqual(packet['timing']['joint_command']['start_ns'], packet['timing']['joint_command']['end_ns'])
        # Simulate a main-thread leader read waiting on I/O: follower samples
        # must continue without new command calls or targets.
        env['args'].feedback_mode = 'independent'
        arm.setGripperPosition(.3)
        try:
            first = len([p for p in arm._sock.payloads if json.loads(p).get('kind') not in ('leader', 'command')])
            time.sleep(.18)
            packets = [decode_packet(p) for p in arm._sock.payloads if json.loads(p).get('kind') not in ('leader', 'command')]
            self.assertGreaterEqual(len(packets)-first, 3)
            self.assertEqual(packets[-1]['action'], positions+[.3])
            self.assertEqual(packets[-1]['timing']['sampling']['mode'], 'independent')
            self.assertIn('sdk_lock_wait_ns', packets[-1]['timing']['joint_command'])
            for _ in range(10):
                self.assertEqual(arm.set_joint_raw(positions, velocities), 'joint-result')
                time.sleep(.004)
            self.assertIsNone(arm._sampler.error)
        finally:
            arm.cleanup()
        count = len(arm._sock.payloads)
        time.sleep(.05)
        self.assertEqual(count, len(arm._sock.payloads))
        self.assertEqual(arm._inner.calls[-1], 'cleanup')

    def test_recorder_end_to_end_with_fake_camera_and_dataset(self):
        self._run_fake_recording()

    def test_recorder_interrupt_finalizes_saved_audit_and_discards_current(self):
        self._run_fake_recording(interrupt=True)

    def _run_fake_recording(self, interrupt=False):
        import threading
        from contextlib import nullcontext
        from types import SimpleNamespace
        source = SRC / 'record_lerobot_v3.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        functions = [
            n for n in tree.body
            if (
                isinstance(n, ast.FunctionDef)
                and n.name in (
                    'main', 'latest_packet', 'wait_for_sample',
                    'wait_for_fresh_sample', 'fresh_frame_sample',
                )
            ) or (
                isinstance(n, ast.ClassDef) and n.name == 'SamplePairingUnavailable'
            )
        ]
        class Image:
            def tobytes(self): return b'image'
        class Camera:
            def __init__(self): self.after_save = 0
            def read(self):
                if interrupt and Dataset.instance.meta.total_episodes:
                    self.after_save += 1
                    if self.after_save == 2: raise KeyboardInterrupt
                return True, Image()
            def release(self): pass
        class Dataset:
            @classmethod
            def create(cls, **kwargs):
                Path(kwargs['root']).mkdir()
                cls.instance = cls()
                return cls.instance
            def __init__(self):
                self.meta = SimpleNamespace(total_episodes=0)
                self.episode_buffer = None
            def add_frame(self, row):
                if self.episode_buffer is None: self.episode_buffer = dict(size=0)
                self.episode_buffer['size'] += 1
            def save_episode(self): self.meta.total_episodes += 1
            def stop_image_writer(self): pass
            def finalize(self): pass
            def clear_episode_buffer(self, delete_images): self.episode_buffer = None
        with tempfile.TemporaryDirectory() as root:
            root = Path(root) / 'dataset'
            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
            probe.close()
            args = SimpleNamespace(root=root, repo_id='test/test', task='test', episodes=2 if interrupt else 1,
                fps=30, episode_seconds=.1, camera='fake', width=2, height=2, host='127.0.0.1',
                port=port, max_sample_age_ms=150., telemetry_recovery_seconds=2.0,
                resume=False, auto_start=True, auto_review=True)
            env = dict(parse_args=lambda: args, validate_args=lambda a: None, open_camera=lambda a: Camera(),
                       LeRobotDataset=Dataset, TimingAudit=TimingAudit, frame_evidence=frame_evidence,
                       annotate_episode_buffer=lambda *a: None, Path=Path, socket=socket, time=time,
                       signal=SimpleNamespace(signal=lambda *a: None, SIGHUP=1, SIGTERM=2, SIGINT=3, default_int_handler=None),
                       CODEBASE_VERSION='v3.0', STATE_NAMES=['x']*7, decode_packet=decode_packet,
                       MAX_PACKET_BYTES=MAX_PACKET_BYTES,
                       importlib=SimpleNamespace(metadata=SimpleNamespace(version=lambda name: 'test')),
                       json=json, nullcontext=nullcontext,
                       sys=__import__('sys'),
                       np=SimpleNamespace(asarray=lambda a, **kw: a, float32=float),
                       cv2=SimpleNamespace(cvtColor=lambda img, mode: img, COLOR_BGR2RGB=1))
            exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), env)
            stop = threading.Event()
            def publish():
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                    seq = 0
                    while not stop.is_set():
                        sender.sendto(encode_packet(self.packet(seq)), ('127.0.0.1', port))
                        seq += 1
                        stop.wait(.01)
            publisher = threading.Thread(target=publish)
            publisher.start()
            try:
                with patch('timing_audit.clock_identity', return_value=self.clock()):
                    self.assertEqual(env['main'](), 130 if interrupt else 0)
            finally:
                stop.set()
                publisher.join()
            session = next((root / 'timing_audit').iterdir())
            report = analyze(session)
            self.assertEqual(report['issues'], [])
            self.assertEqual(report['episodes'][0]['frames'], 3)
            self.assertTrue(report['episodes'][0]['committed'])
            self.assertTrue((session/'dataset_finalized.json').exists())
            self.assertEqual(Dataset.instance.meta.total_episodes, 1)
            if interrupt:
                self.assertIsNone(Dataset.instance.episode_buffer)
                self.assertEqual(len(list(session.glob('commit_*.json'))), 1)

if __name__ == '__main__':
    unittest.main()
