"""X5 ACT control client using the official Lumos SDK and a remote S100 BPU.

Training actions are 30 Hz; command dispatch is 50 Hz. No firmware/parameter writes.
"""
from product_paths import product_path as _product_path
import argparse
import json
from pathlib import Path
import queue
import socket
import struct
import sys
import threading
import time
import numpy as np
from act_frequency_monitor import FrequencyMonitor
from act_motion_guard import ActMotionGuard, GuardedActDispatcher
from remote_bpu_backend import RemoteBPUBackend
from act_trial_controls import TerminalKeys, TrajectoryJournal, slow_return_step
from act_image_trace import ImageTrace
from act_return_reference import load_return_reference

def chunk_index(elapsed, action_hz=30.0, execute_steps=100):
    return min(execute_steps - 1, max(0, int(elapsed * action_hz)))

def inference_deadline(start, seconds=None):
    if seconds is None:
        return float('inf')
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError('Duration must be positive and finite, or omitted')
    return start + seconds

def completed_return_target(reference):
    target = reference.copy()
    target[6] = 0.0
    return target


def background_failure_transition(mode, failure):
    """Convert an asynchronous inference failure into a powered hold.

    The control loop, rather than the worker, owns the actual hold target.  This
    helper only decides whether the current mode should transition and keeps the
    decision independently testable.
    """
    if failure is None or mode not in ('inference', 'restarting'):
        return mode, None
    stage, message = failure
    return 'hold', f'{stage}: {message}'

def drain_predictions(*channels):
    for channel in channels:
        while True:
            try:
                channel.get_nowait()
            except queue.Empty:
                break

def pop_ordered_ready(completed_buffer, expected_result_id):
    """Pop the contiguous result/marker prefix starting at the expected ID."""
    ready = []
    while expected_result_id is not None and expected_result_id in completed_buffer:
        ready.append((expected_result_id, completed_buffer.pop(expected_result_id)))
        expected_result_id += 1
    return expected_result_id, ready

def print_key_help(mode, return_completed=False):
    print('\n=== 终端按键说明（焦点放在此终端，直接按键，无需回车） ===', flush=True)
    print('[r] 先以10°/s回GoHome零位，再回最新校准参考姿态；夹爪保持当前位置，完成后继续使能。', flush=True)
    print('[n] 仅成功归位后的保持阶段可用：摆好场景、移开手后重新推理；清空旧预测，不失能。', flush=True)
    print('[s] 停止推理或中止归位，保持当前反馈姿态并继续使能；再次推理前需[r]完成归位。', flush=True)
    print('[q] 仅保持阶段退出程序并失能；务必先支撑机械臂，防止掉落。', flush=True)
    available = {'inference': '[r]归位 / [s]保持', 'return': '[s]中止归位并保持 / [r]重新归位', 'restarting': '[r]归位 / [s]取消重新推理并保持', 'hold': '[r]归位 / [s]重新保持 / [q]退出失能' + (' / [n]重新推理' if return_completed else '')}
    print('当前可用：' + available[mode], flush=True)
    print('Ctrl+C、断联或异常退出可能失能，不保证归位或支撑；夹爪关闭会产生夹持动作。\n', flush=True)

def can_counters(interface):
    base = Path('/sys/class/net') / interface / 'statistics'
    return {name: int((base / name).read_text()) for name in ['rx_packets', 'tx_packets', 'rx_errors', 'tx_errors', 'rx_dropped', 'tx_dropped']}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--confirm')
    parser.add_argument('--seconds', type=float, default=None, help='Optional time limit; omitted means manual stop')
    parser.add_argument('--execute-steps', type=int, default=100)
    parser.add_argument('--selection', choices=['queue', 'temporal'], default='queue')
    parser.add_argument('--ensemble-coefficient', type=float, default=0.01)
    parser.add_argument('--trajectory-filter', choices=['none', 'butterworth'], default='none')
    parser.add_argument('--filter-cutoff', type=float, default=5)
    parser.add_argument('--camera', default='/dev/video0')
    parser.add_argument('--camera-transport', choices=['opencv', 'raw-mjpeg'], default='opencv',
                        help='opencv decodes frames on X5; raw-mjpeg forwards camera JPEG bytes directly')
    parser.add_argument('--can', default='can0')
    parser.add_argument('--server', default=None, help='S100 gRPC address in IP:port form')
    parser.add_argument('--model-id', default='M2.2', help='Expected remote model identity')
    parser.add_argument('--network-timeout', type=float, default=1.0)
    parser.add_argument('--jpeg-quality', type=int, default=95,
                        help='Observation JPEG quality, 50..100; training image shape remains 640x480')
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-inflight', type=int, default=3)
    parser.add_argument('--dry-check', action='store_true')
    parser.add_argument('--interactive', action='store_true')
    parser.add_argument('--save-input-images', action='store_true')
    args = parser.parse_args()
    try:
        inference_deadline(0, args.seconds)
    except ValueError as exc:
        parser.error(str(exc))
    if not 1 <= args.execute_steps <= 100:
        parser.error('Execute steps must be between 1 and the model output length 100')
    guard = ActMotionGuard()
    if args.dry_check:
        assert chunk_index(1) == 30 and chunk_index(100 / 30) == 99
        assert chunk_index(0.3, execute_steps=10) == 9
        assert chunk_index(1, execute_steps=10) == 9
        print('DRY_CHECK_OK: 30 Hz action timeline, 50 Hz command budget; no hardware imports/connections')
        return
    if not args.server:
        parser.error('--server is required for remote inference')
    if not np.isfinite(args.network_timeout) or args.network_timeout <= 0:
        parser.error('--network-timeout must be positive')
    if not 50 <= args.jpeg_quality <= 100:
        parser.error('--jpeg-quality must be between 50 and 100')
    if not 1 <= args.max_inflight <= 4:
        parser.error('--max-inflight must be between 1 and 4')
    if args.camera_transport == 'raw-mjpeg' and args.save_input_images:
        parser.error('--save-input-images is not supported with --camera-transport raw-mjpeg')
    if args.seconds is None and (not args.interactive):
        parser.error('Unlimited inference requires --interactive for manual stopping')
    duration_token = 'UNLIMITED' if args.seconds is None else f'{args.seconds:g}S'
    confirmation = f'BPU_MOVE_{duration_token}_' + ('RETURN' if args.interactive else 'DISABLE')
    if not args.execute or args.confirm != confirmation:
        parser.error(f'Explicit --execute --confirm {confirmation} required')
    if args.interactive and (not sys.stdin.isatty()):
        parser.error('Interactive mode requires a terminal; use ssh -t')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    return_values, return_metadata = load_return_reference(_product_path('teleoperation/config/calibration.json'), guard.lower, guard.upper)
    (output / 'return_reference.json').write_text(json.dumps(return_metadata, ensure_ascii=False, indent=2), encoding='utf8')
    print('r归位目标：最新校准文件 ' + return_metadata['path'], flush=True)
    print('校准参考六轴角度(°)：' + str([round(v, 2) for v in return_metadata['joint_degrees']]), flush=True)
    from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from raw_mjpeg_camera import RawMjpegCamera
    from act_execution_plugins import PolicyPipeline
    from startouchclass import SingleArm
    monitor = FrequencyMonitor()
    stop = threading.Event()
    lock = threading.Lock()
    latest = {}
    failures = queue.Queue()
    requests = queue.Queue(maxsize=1)
    results = queue.Queue(maxsize=1)
    threads = []
    arm = None
    capture = None
    status = 'initializing'
    motion_started = None
    measured_report = None
    journal = None
    image_trace = None
    image_report = None
    keys = None
    inference_stop = threading.Event()
    inference_thread = None
    inference_run = 0
    if args.interactive:
        journal = TrajectoryJournal(_product_path('var/inference/trajectory_logs'), output)
    if args.save_input_images:
        image_trace = ImageTrace(journal.path.with_suffix('') if journal else output / 'policy_inputs')
    backend = RemoteBPUBackend(args.server, monitor=monitor, timeout_s=args.network_timeout,
                               model_id=args.model_id, jpeg_quality=args.jpeg_quality,
                               max_workers=args.max_inflight)
    pipeline = PolicyPipeline(backend, args.selection, args.execute_steps, args.ensemble_coefficient, args.trajectory_filter, args.filter_cutoff)
    backend.infer(np.zeros((1, 3, 480, 640), dtype=np.float32), np.zeros(7, dtype=np.float32))

    class ObservedCamera(OpenCVCamera):

        def read(self, *a, **kw):
            started = time.monotonic()
            frame = super().read(*a, **kw)
            stamp = time.monotonic()
            monitor.event('camera.delivered_frame', stamp - started)
            with lock:
                latest['frame_sequence'] = latest.get('frame_sequence', 0) + 1
                frame_id = latest['frame_sequence']
                latest.setdefault('frame_stamps', {})[id(frame)] = (stamp, latest['frame_sequence'], started)
                stamps = latest['frame_stamps']
                while len(stamps) > 16:
                    del stamps[next(iter(stamps))]
            return frame

    def can_worker():
        try:
            with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as sock:
                # This socket is diagnostics-only.  Let the kernel discard
                # command loopback and unused motor IDs instead of waking a
                # Python thread ~2600 times/s.  The two retained feedback IDs
                # are exactly the health rates printed in runtime reports.
                can_filters = b''.join(
                    struct.pack('=II', can_id, 0x7FF) for can_id in (0x11, 0x17)
                )
                sock.setsockopt(socket.SOL_CAN_RAW, 1, can_filters)  # CAN_RAW_FILTER
                sock.bind((args.can,))
                sock.settimeout(0.1)
                while not stop.is_set():
                    try:
                        data, _, flags, _ = sock.recvmsg(72)
                    except socket.timeout:
                        continue
                    identifier = int.from_bytes(data[:4], 'little')
                    direction = 'local_tx_echo' if flags & socket.MSG_DONTROUTE else 'bus_rx'
                    monitor.event(f'can.{direction}.0x{identifier:08x}')
        except Exception as exc:
            failures.put(('can', str(exc)))

    def inference_worker():
        try:
            state = requests.get(timeout=10)
            pipeline.reset(state)
            deadline = time.monotonic()
            sequence = 0
            pending = {}
            expected_result_id = None
            completed_buffer = {}
            while not stop.is_set() and (not inference_stop.is_set()):
                now = time.monotonic()
                with lock:
                    state_now = latest.get('state', state).copy()
                frame = capture.async_read()
                if args.camera_transport == 'raw-mjpeg':
                    frame_info = capture.frame_info(frame)
                else:
                    with lock:
                        frame_info = latest['frame_stamps'].get(id(frame))
                if frame_info is None:
                    raise RuntimeError('Missing camera host timestamp')
                stamp, frame_id, read_start = frame_info
                # async_read may block until the next 30 Hz frame.  Submission
                # pacing must use the time *after* that wait; using the stale
                # pre-read timestamp periodically skipped a fresh frame and
                # limited an otherwise healthy pipeline to about 20 Hz.
                now = time.monotonic()
                completed_items = []
                # Reclaim completed slots before deciding whether the current
                # fresh frame can be submitted.  Checking capacity first lost
                # a full camera period whenever a future completed just before
                # this iteration.
                for token, item in list(pending.items()):
                    future, request_frame, request_stamp, request_frame_id, request_read_start, infer_state, submitted = item
                    if future.done():
                        pending.pop(token)
                        try:
                            result_rid, chunk, metrics = future.result()
                        except Exception as exc:
                            failures.put(('inference_request', f'token={token}: {exc!r}'))
                            completed_buffer[token] = ('__failed__', exc)
                            continue
                        completed_items.append((result_rid, request_frame, request_stamp, request_frame_id,
                                                request_read_start, infer_state, submitted, chunk, metrics))
                    elif now - submitted > args.network_timeout:
                        pending.pop(token)
                        future.cancel()
                        monitor.event('async.request_expired')
                        monitor.event('async.request_dropped')
                        completed_buffer[token] = ('__expired__', None)
                        with lock:
                            latest['async_last_expired'] = token
                for rid, request_frame, request_stamp, request_frame_id, request_read_start, infer_state, submitted, chunk, metrics in completed_items:
                    completed_buffer[rid] = (request_frame, request_stamp, request_frame_id,
                                             request_read_start, infer_state, submitted, chunk, metrics)

                # async_read returns a fresh camera frame and therefore is the
                # only 30 Hz clock required here.
                if len(pending) < args.max_inflight:
                    if args.camera_transport == 'raw-mjpeg':
                        future = backend.infer_jpeg_async(frame, state_now)
                    else:
                        future = backend.infer_async(frame, state_now)
                    token = future.request_id
                    if expected_result_id is None:
                        expected_result_id = token
                    pending[token] = (future, frame, stamp, frame_id, read_start,
                                      state_now, time.monotonic())
                    monitor.event('async.request_submitted')
                expected_result_id, ordered_ready = pop_ordered_ready(
                    completed_buffer, expected_result_id
                )
                for rid, completed_item in ordered_ready:
                    if completed_item and str(completed_item[0]).startswith('__'):
                        continue
                    request_frame, stamp, frame_id, read_start, infer_state, submitted, chunk, metrics = completed_item
                    raw, target = pipeline.step_from_chunk(chunk)
                    sequence += 1
                    timing = {'policy_start': submitted, 'policy_end': time.monotonic(), 'image_host_time': stamp, 'image_read_start': read_start, 'frame_id': frame_id, 'feedback_read_start': latest['feedback_times'][0], 'feedback_read_end': latest['feedback_times'][1], 'policy_sequence': sequence, 'request_id': rid, 'inference_state': infer_state.tolist(), 'raw_action': raw.tolist(), 'filtered_action': target.tolist(), 'result_age_ms': (time.monotonic()-submitted)*1000, 'metrics': metrics}
                    if image_trace: image_trace.submit(request_frame, timing)
                    item=(raw,target,stamp,infer_state.tolist(),sequence,timing)
                    if results.full():
                        try: results.get_nowait()
                        except queue.Empty: pass
                    results.put_nowait(item)
                with lock:
                    latest['async_pending_count'] = len(pending)
                if len(pending) >= args.max_inflight: monitor.event('async.pending_count')
        except Exception as exc:
            failures.put(('inference', str(exc)))

    def take_failure():
        try:
            return failures.get_nowait()
        except queue.Empty:
            return None

    def check_failures():
        failure = take_failure()
        if failure is not None:
            stage, message = failure
            raise RuntimeError(f'{stage}: {message}')

    def feedback():
        read_start = time.monotonic()
        joints = monitor.call('sdk.joint_feedback_read_completed', arm.get_joint_positions)
        gripper = monitor.call('sdk.gripper_feedback_read_completed', arm.get_gripper_position)
        state = np.r_[joints, gripper].astype(float)
        if state.shape != (7,) or not np.isfinite(state).all():
            raise RuntimeError('Invalid seven-channel SDK feedback')
        with lock:
            latest['state'] = state.copy()
            latest['feedback_times'] = (read_start, time.monotonic())
        return state
    try:
        if args.camera_transport == 'raw-mjpeg':
            capture = RawMjpegCamera(args.camera, fps=30, width=640, height=480, monitor=monitor)
            camera_metadata = {'configured_fps': 30, 'width': 640, 'height': 480,
                               'implementation': 'V4L2 MJPEG byte passthrough'}
        else:
            capture = ObservedCamera(OpenCVCameraConfig(index_or_path=args.camera, fps=30, width=640, height=480, fourcc='MJPG'))
            camera_metadata = {'configured_fps': 30, 'width': 640, 'height': 480,
                               'implementation': 'LeRobot OpenCVCamera'}
        capture.connect()
        # ffmpeg/V4L2 process startup is slower than a steady-state frame on
        # X5.  This happens before SingleArm is constructed, so allow a
        # bounded two-second camera warm-up without enabling the robot.
        if args.camera_transport == 'raw-mjpeg':
            capture.async_read(timeout_ms=2000)
        else:
            capture.async_read()
        for target in (can_worker, inference_worker):
            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            threads.append(thread)
            if target is inference_worker:
                inference_thread = thread
        print('CONNECTING OFFICIAL SingleArm: constructor enables motors; cleanup will disable', flush=True)
        arm = SingleArm(can_interface_=args.can, gripper=True, enable_fd_=False)
        time.sleep(2.0)
        check_failures()
        state = feedback()
        print('initial_feedback:', state.tolist(), flush=True)
        (output / 'initial_feedback.json').write_text(json.dumps({'state_rad_and_gripper': state.tolist(), 'joint_degrees': np.rad2deg(state[:6]).tolist(), 'lower_rad_and_gripper': guard.lower.tolist(), 'upper_rad_and_gripper': guard.upper.tolist(), 'outside_joint_bounds': ((state[:6] < guard.lower[:6] - 1e-09) | (state[:6] > guard.upper[:6] + 1e-09)).tolist()}, indent=2), encoding='utf8')
        dispatcher = GuardedActDispatcher(arm, state, guard=guard, rate_hz=50, monitor=monitor)
        reference = np.asarray(return_values, dtype=float)
        gohome_reference = np.zeros(7, dtype=float)
        return_phase = 'gohome'
        requests.put(state.copy())
        try:
            raw, target, frame_stamp, inference_state, policy_sequence, policy_timing = results.get(timeout=3)
        except queue.Empty as exc:
            check_failures()
            raise RuntimeError('initial inference result timeout after 3 seconds') from exc
        can_before = can_counters(args.can)
        with monitor.lock:
            monitor.start = time.monotonic()
            monitor.events.clear()
        motion_started = anchor = time.monotonic()
        end = inference_deadline(motion_started, args.seconds)
        pending = False
        next_report = motion_started + 5
        count = 0
        position_clips = velocity_clips = 0
        background_hold_reasons = []
        mode = 'inference'
        return_started = None
        return_completed = False
        if args.interactive:
            keys = TerminalKeys().__enter__()
            print_key_help(mode)
            print('推理无时间上限，请手动停止。' if args.seconds is None else '推理超时进入归位。', flush=True)
        with (output / 'control.jsonl').open('x', encoding='utf8') as trace, (output / 'frequency.jsonl').open('x', encoding='utf8') as rates:
            print(f'MOTION START: BPU, duration={duration_token}; action timeline=30Hz, dispatch ceiling=50Hz; execute_steps={args.execute_steps}/100', flush=True)
            while args.interactive or time.monotonic() < end:
                previous_mode = mode
                previous_return_completed = return_completed
                if mode in ('inference', 'restarting'):
                    mode_after_failure, failure_reason = background_failure_transition(mode, take_failure())
                    if failure_reason is not None:
                        inference_stop.set()
                        mode = mode_after_failure
                        target = feedback().copy()
                        return_completed = False
                        background_hold_reasons.append({'t': time.monotonic() - motion_started, 'reason': failure_reason})
                        print('推理链路异常，已丢弃旧预测并转为当前姿态使能保持。', flush=True)
                        print(f'原因：{failure_reason}', flush=True)
                        print('网络恢复后先按[r]归位，再按[n]重新推理；如需退出，先可靠支撑机械臂再按[q]失能。', flush=True)
                key = keys.poll() if keys else None
                if args.interactive and (key == 'r' or (mode == 'inference' and time.monotonic() >= end)):
                    inference_stop.set()
                    mode = 'return'
                    return_started = time.monotonic()
                    return_completed = False
                    return_phase = 'gohome'
                    print('推理停止，先缓慢返回GoHome零位，再返回校准参考姿态；请观察路径，[s]可中止归位。', flush=True)
                if args.interactive and key == 's':
                    inference_stop.set()
                    mode = 'hold'
                    target = feedback().copy()
                    return_completed = False
                    print('保持姿态；[r]重新归位；[q]退出并失能，先支撑机械臂。', flush=True)
                if args.interactive and key == 'n':
                    if mode != 'hold' or not return_completed:
                        print('请先按[r]完成归位；只有归位完成的保持阶段可按[n]重新推理。', flush=True)
                    elif inference_thread.is_alive():
                        print('上一轮推理仍在结束，请稍后再按[n]；继续使能保持。', flush=True)
                    else:
                        drain_predictions(requests, results)
                        state = feedback()
                        requests.put_nowait(state.copy())
                        inference_stop.clear()
                        inference_run += 1
                        threads[:] = [thread for thread in threads if thread.is_alive()]
                        inference_thread = threading.Thread(target=inference_worker, daemon=True)
                        threads.append(inference_thread)
                        mode = 'restarting'
                        return_completed = False
                        restart_started = time.monotonic()
                        inference_thread.start()
                        print('已清空旧预测，使用新观测重新推理；首个新目标到达前继续使能保持。', flush=True)
                if args.interactive and key == 'q':
                    if mode == 'hold':
                        break
                    print('先按[s]保持或[r]归位；保持阶段[q]才退出失能。', flush=True)
                now = time.monotonic()
                if dispatcher.last_send is not None:
                    remaining = dispatcher.last_send + 0.02 - now
                    if remaining > 0:
                        time.sleep(remaining)
                now = time.monotonic()
                if now >= end and (not args.interactive):
                    break
                state = feedback()
                with lock:
                    latest['state'] = state.copy()
                if mode == 'inference' and (not results.empty()):
                    raw, target, frame_stamp, inference_state, policy_sequence, policy_timing = results.get_nowait()
                if mode == 'restarting':
                    if not results.empty():
                        raw, target, frame_stamp, inference_state, policy_sequence, policy_timing = results.get_nowait()
                        mode = 'inference'
                        end = inference_deadline(time.monotonic(), args.seconds)
                        print('新一轮推理已开始；[r]归位，[s]保持。', flush=True)
                    elif time.monotonic() - restart_started > 3:
                        inference_stop.set()
                        mode = 'hold'
                        target = state.copy()
                        print('重新推理3秒内未产生新目标，转使能保持；按[r]重新归位后再试。', flush=True)
                if mode == 'return':
                    active_reference = gohome_reference if return_phase == 'gohome' else reference
                    target = slow_return_step(dispatcher.previous, active_reference)
                    if np.max(np.abs(state[:6] - active_reference[:6])) < np.deg2rad(1):
                        if return_phase == 'gohome':
                            return_phase = 'calibration'
                            print('GoHome已到位，开始返回校准参考姿态；请继续观察路径。', flush=True)
                        else:
                            mode = 'hold'
                            target = completed_return_target(reference)
                            return_completed = True
                            print('已回到校准参考姿态±1°，夹爪目标设为0关闭，继续使能保持；场景就绪按[n]重新推理，支撑后[q]退出失能。', flush=True)
                    elif time.monotonic() - return_started > 60:
                        mode = 'hold'
                        target = state.copy()
                        print('归位60秒仍未到达，转保持，不继续重复归位；[q]失能退出。', flush=True)
                index = None
                if args.interactive and (mode != previous_mode or return_completed != previous_return_completed):
                    print_key_help(mode, return_completed)
                command_start = time.monotonic()
                sent, changes = dispatcher.send(target)
                command_end = time.monotonic()
                position_clips += sum(changes['position_changed'])
                velocity_clips += sum(changes['velocity_changed'])
                count += 1
                row = {'t': time.monotonic() - motion_started, 'mode': mode, 'inference_run': inference_run, 'state': state.tolist(), 'raw_action': raw.tolist(), 'filtered_action': target.tolist(), 'sent_action': sent.tolist(), 'policy_sequence': policy_sequence, 'dispatch_start': command_start, 'dispatch_end': command_end, 'feedback_host_times': latest['feedback_times'], 'policy_timing': policy_timing if mode == 'inference' else None, 'chunk_index': index, 'image_host_time': frame_stamp, 'position_clipped': changes['position_changed'], 'velocity_clipped': changes['velocity_changed']}
                if journal:
                    journal.write(row)
                else:
                    trace.write(json.dumps(row) + '\n')
                if time.monotonic() >= next_report:
                    report = monitor.snapshot()
                    if rates.tell() < 10 * 1024 * 1024:
                        rates.write(json.dumps(report) + '\n')
                    rates.flush()
                    trace.flush()
                    selected = ['camera.delivered_frame', 'control.dispatch_completed', 'inference.remote_chunk_completed', 'network.inference_roundtrip_completed', 'can.bus_rx.0x00000011', 'can.bus_rx.0x00000017']
                    print('FREQUENCIES:', json.dumps({k: report['stages'].get(k, {}).get('observed_hz', 0) for k in selected}), flush=True)
                    next_report += 5
            if rates.tell() < 10 * 1024 * 1024:
                rates.write(json.dumps(monitor.snapshot()) + '\n')
        measured_report = monitor.snapshot()
        measured_elapsed = time.monotonic() - motion_started
        can_after = can_counters(args.can)
        for row in measured_report['stages'].values():
            row['whole_trial_hz'] = row['total'] / measured_elapsed
        status = 'completed'
    except BaseException as exc:
        status = f'failed: {type(exc).__name__}: {exc}'
        print(status, flush=True)
        raise
    finally:
        if keys:
            keys.__exit__()
        if journal:
            try:
                journal.close()
            except Exception as exc:
                print('Trajectory analysis save failed:', exc, flush=True)
        if arm is not None:
            print('Trial exited: calling official cleanup (may disable/drop arm)', flush=True)
            arm.cleanup()
        stop.set()
        for thread in threads:
            thread.join(timeout=1)
        if image_trace:
            image_report = image_trace.close()
        if capture is not None:
            capture.disconnect()
        backend.close()
        summary = {'status': status, 'motion_elapsed_seconds': time.monotonic() - motion_started if motion_started else 0, 'backend': 'remote_action_chunk_service', 'server': args.server, 'model_id': args.model_id, 'last_network_metrics': backend.last_metrics, 'camera_transport': args.camera_transport, 'jpeg_quality': args.jpeg_quality if args.camera_transport == 'opencv' else None, 'action_hz': 30, 'dispatch_requested_hz': 50, 'inference_time_limit_seconds': args.seconds, 'prediction_steps': 100, 'execute_steps': args.execute_steps, 'selection': args.selection, 'ensemble_coefficient': args.ensemble_coefficient, 'trajectory_filter': args.trajectory_filter, 'filter_cutoff': args.filter_cutoff, 'interactive': args.interactive, 'image_trace': image_report, 'trajectory_file': str(journal.path) if journal else str(output / 'control.jsonl'), 'return_reference': return_metadata, 'inference_runs_started': inference_run + 1, 'background_hold_reasons': background_hold_reasons if motion_started else [], 'frequency': measured_report or monitor.snapshot(), 'notes': ['Remote service returns 100x7 action chunks; X5 applies temporal ensemble, limits and 50Hz dispatch locally', 'A runtime inference/network failure discards queued predictions and enters a powered hold; q after physical support performs official cleanup', 'SDK read frequency is not hardware feedback frequency', 'Camera timestamps are host frame-return timestamps, not exposure timestamps', 'Official ACTPolicy selection at requested 30Hz; latest target dispatched at 50Hz', 'Filter is optional SciPy causal Butterworth, not an official ACT feature']}
        if status == 'completed':
            summary.update(commands=count, position_clipped_channels=position_clips, velocity_clipped_channels=velocity_clips, camera_properties=camera_metadata, measured_control_seconds=measured_elapsed)
            summary.update(can_counters_before=can_before, can_counters_after=can_after, can_counters_delta={k: can_after[k] - can_before[k] for k in can_before})
        (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf8')
        print('REPORT:', str(output / 'summary.json'), flush=True)
if __name__ == '__main__':
    main()
