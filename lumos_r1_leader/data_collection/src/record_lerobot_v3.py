#!/usr/bin/env python3
"""Receive robot samples and write an official LeRobotDataset v3 dataset."""

from __future__ import annotations

import argparse
import os
import importlib.metadata
from pathlib import Path
import socket
import signal
import sys
import termios
import time
import tty
from contextlib import contextmanager, nullcontext
import select
import json
from timing_audit import TimingAudit, frame_evidence
from save_transaction import EpisodeSaveTransaction, recover_incomplete_transactions

# Protect the slow third-party import window from an SSH hangup.  Once main()
# owns a dataset, this is replaced with a handler that finalizes saved episodes.
signal.signal(signal.SIGHUP, signal.SIG_IGN)

# Acquisition is local: a missing file must never trigger a Hub download.
os.environ['HF_HUB_OFFLINE'] = '1'

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset

from protocol import DEFAULT_HOST, DEFAULT_PORT, STATE_NAMES, decode_packet, MAX_PACKET_BYTES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record StarArm/Lumos data as LeRobot Dataset v3")
    parser.add_argument("--root", type=Path, required=True, help="Create or automatically append to a compatible raw dataset")
    parser.add_argument("--repo-id", default="hxy/stararm_lumos_dataset")
    parser.add_argument("--task", required=True, help="Natural-language task label")
    parser.add_argument("--episodes", type=int, default=1, help="Maximum NEW episodes in this run (saved episodes are retained)")
    parser.add_argument(
        "--episode-seconds",
        type=float,
        default=None,
        help="Optional maximum duration; omit for operator-controlled recording",
    )
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--camera", default="/dev/video0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--max-sample-age-ms", type=float, default=150.0)
    parser.add_argument(
        "--telemetry-recovery-seconds",
        type=float,
        default=2.0,
        help=(
            "Maximum continuous telemetry interruption tolerated inside one episode; "
            "on timeout only the current unsaved attempt is discarded"
        ),
    )
    parser.add_argument('--min-free-space-mb', type=float, default=256.0,
                        help='Stop recording when free disk is below this reserve; never deletes data')
    parser.add_argument(
        "--video-codec",
        choices=("libsvtav1", "h264", "hevc"),
        default="libsvtav1",
        help="Official LeRobot video codec; keep one codec for the entire dataset",
    )
    parser.add_argument(
        "--video-worker-cpuset",
        default="",
        help="Optional CPU set reserved for the isolated encoder, for example 4-7",
    )
    parser.add_argument(
        "--video-worker-nice",
        type=int,
        default=10,
        help="Nice value for the isolated encoder process, in [0, 19]",
    )
    parser.add_argument("--resume", action="store_true", help="Legacy option: require an existing dataset; existing raw roots otherwise resume automatically")
    parser.add_argument("--auto-start", action="store_true", help="test mode: start without keyboard")
    parser.add_argument(
        "--auto-review",
        action="store_true",
        help="test mode: assign quality=5 and save without review prompts",
    )
    return parser.parse_args()


def validate_task_text(value: str) -> str:
    """Return a normalized label, rejecting bytes escaped as Unicode surrogates."""
    value = value.strip()
    if not value:
        raise ValueError("语言标注不能为空")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValueError(
            "语言标注包含无效字符；请切换到中文输入法后重新输入，不要粘贴乱码文本"
        ) from exc
    return value


def resolve_raw_dataset_mode(args):
    """Read-only append preflight; never infer that an existing path is expendable."""
    if not hasattr(args, 'video_codec'):
        args.video_codec = 'libsvtav1'
    if not args.root.exists():
        if args.resume:
            raise RuntimeError(f'cannot resume missing dataset: {args.root}')
        return
    if (args.root / 'synchronization').exists():
        raise RuntimeError('this is a synchronized output; --root must point to the original raw dataset')
    info_path = args.root / 'meta/info.json'
    if not info_path.is_file():
        raise RuntimeError(f'existing path is not a complete raw dataset; preserved: {args.root}')
    info = json.loads(info_path.read_text(encoding='utf-8'))
    if info.get('codebase_version') != 'v3.0' or info.get('robot_type') != 'stararm102_lumos_single_arm':
        raise RuntimeError('existing dataset format/robot is incompatible; preserved')
    if info.get('fps') != args.fps:
        raise RuntimeError('existing dataset FPS differs; preserved')
    expected = {'observation.state': ('float32', [7]), 'action': ('float32', [7]),
                'episode.quality': ('float32', [1]),
                'observation.images.front': ('video', [args.height, args.width, 3])}
    for key, (dtype, shape) in expected.items():
        actual = info.get('features', {}).get(key, {})
        if actual.get('dtype') != dtype or list(actual.get('shape', [])) != shape:
            raise RuntimeError(f'existing dataset feature differs: {key}; preserved')
    sessions = list((args.root / 'timing_audit').glob('*/session.json'))
    if not sessions:
        raise RuntimeError('existing dataset lacks V2 raw timing evidence; V1 datasets must remain separate')
    commits = {}
    for session_file in sessions:
        session = json.loads(session_file.read_text(encoding='utf-8'))
        config = session.get('configuration', {})
        if session.get('schema_version') != 3:
            raise RuntimeError('existing timing schema is incompatible; preserved')
        for key in ('repo_id', 'camera', 'width', 'height', 'fps'):
            if config.get(key) != getattr(args, key):
                raise RuntimeError(f'existing recording configuration differs: {key}; preserved')
        previous_codec = config.get('video_codec', 'libsvtav1')
        if previous_codec != args.video_codec:
            raise RuntimeError(
                f'existing dataset video codec is {previous_codec}; requested '
                f'{args.video_codec}. Start a new dataset root instead; preserved'
            )
        if not (session_file.parent / 'dataset_finalized.json').is_file():
            raise RuntimeError('previous recording was not finalized; inspect/repair before appending')
        for path in session_file.parent.glob('commit_*.json'):
            row = json.loads(path.read_text(encoding='utf-8'))
            index = row['episode_index']
            if index in commits or row.get('status') != 'save_episode_returned':
                raise RuntimeError('duplicate/invalid episode commit; preserved')
            commits[index] = row['frame_count']
    if sorted(commits) != list(range(info['total_episodes'])) or sum(commits.values()) != info['total_frames']:
        raise RuntimeError('saved episode/timing counts differ; preserved')
    args.resume = True
    print(f"已有 {info['total_episodes']} 组、{info['total_frames']} 帧；自动续采，下一组编号 {info['total_episodes']}（从0计数）。")
    print(f'本次最多新增 {args.episodes} 组；已保存数据保留，同步另行执行。')


def validate_args(args: argparse.Namespace) -> None:
    # Keep programmatic/legacy callers compatible with the original recorder
    # argument namespace.  The CLI parser already supplies these fields.
    for name, default in (
        ("video_codec", "libsvtav1"),
        ("video_worker_cpuset", ""),
        ("video_worker_nice", 10),
    ):
        if not hasattr(args, name):
            setattr(args, name, default)
    if CODEBASE_VERSION != "v3.0":
        raise RuntimeError(f"expected LeRobot Dataset v3.0, got {CODEBASE_VERSION}")
    if importlib.metadata.version("lerobot") != "0.4.1":
        raise RuntimeError("this recorder was validated with lerobot==0.4.1")
    if not 1 <= args.episodes <= 10000:
        raise RuntimeError("invalid episode count")
    if args.episode_seconds is not None and args.episode_seconds <= 0:
        raise RuntimeError("episode duration limit must be positive")
    if not 1 <= args.fps <= 60:
        raise RuntimeError("fps must be in [1, 60]")
    if args.width <= 0 or args.height <= 0:
        raise RuntimeError("camera dimensions must be positive")
    if args.host not in ('127.0.0.1', '::1'):
        raise RuntimeError('timing audit requires localhost telemetry')
    if not np.isfinite(args.max_sample_age_ms) or args.max_sample_age_ms <= 0:
        raise RuntimeError('max sample age must be finite and positive')
    if not np.isfinite(args.telemetry_recovery_seconds) or args.telemetry_recovery_seconds <= 0:
        raise RuntimeError('telemetry recovery duration must be finite and positive')
    if not np.isfinite(args.min_free_space_mb) or args.min_free_space_mb < 0:
        raise RuntimeError('disk reserve must be finite and nonnegative')
    if not 0 <= args.video_worker_nice <= 19:
        raise RuntimeError('video worker nice value must be in [0, 19]')
    from isolated_video import validate_worker_policy
    validate_worker_policy(
        args.video_codec, args.video_worker_cpuset, args.video_worker_nice
    )
    try:
        args.task = validate_task_text(args.task)
    except ValueError as exc:
        raise RuntimeError(f"invalid --task: {exc}") from exc
    if args.auto_review and not args.auto_start:
        raise RuntimeError("--auto-review is test-only and requires --auto-start")
    if args.auto_start and args.episode_seconds is None:
        raise RuntimeError("--auto-start test mode requires --episode-seconds")
    resolve_raw_dataset_mode(args)


@contextmanager
def cbreak_stdin():
    """Read single keys while always restoring the terminal on exit."""
    if not sys.stdin.isatty():
        raise RuntimeError("interactive recording requires a terminal")
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield fd
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def read_key(fd: int, timeout: float | None = None) -> str | None:
    ready, _, _ = select.select([fd], [], [], timeout)
    if not ready:
        return None
    return sys.stdin.read(1).lower()


def wait_to_start(episode_index: int, task: str) -> bool | None:
    print(f"\n待采集 Episode {episode_index}，当前语言标注：{task!r}")
    print("[Space] 开始采集本组")
    print("[j] 修改本组的语言标注")
    print("[q] 直接结束数采（当前没有未保存数据）")
    with cbreak_stdin() as fd:
        while True:
            key = read_key(fd)
            if key == " ":
                return True
            if key == "j":
                return None
            if key == "q":
                return False


def prompt_text(label: str) -> str:
    while True:
        value = input(f"{label}: ")
        try:
            return validate_task_text(value)
        except ValueError as exc:
            print(f"输入无效：{exc}。本组尚未开始采集，请重新输入。")


def prompt_quality() -> int | None:
    """Return a 1-5 score, or None when the operator explicitly requests retry."""
    while True:
        value = input(
            "请输入本组质量评分 [1-5]（输入分数后自动保存；"
            "输入 j 仅丢弃当前组并使用原编号重采）："
        ).strip().lower()
        if value == "j":
            return None
        if value in {"1", "2", "3", "4", "5"}:
            return int(value)


def choose_next_task(previous_task: str, episode_index: int) -> tuple[str | None, bool]:
    """Choose the next label. Return (task, quit_requested)."""
    print(f"\n下一组为 Episode {episode_index}，上一组语言标注：{previous_task!r}")
    print("[k] 下一组沿用上一组语言标注")
    print("[j] 为下一组输入自定义语言标注")
    print("[q] 结束数采（已完成的 Episode 均已保存）")
    with cbreak_stdin() as fd:
        while True:
            key = read_key(fd)
            if key in {"j", "k", "q"}:
                break
    if key == "k":
        print(f"下一组将沿用语言标注：{previous_task!r}")
        return previous_task, False
    if key == "j":
        return prompt_text("请输入下一组的自定义语言标注"), False
    return None, True


def annotate_episode_buffer(dataset: LeRobotDataset, task: str, quality: int) -> None:
    """Apply post-capture annotations only to the current unsaved episode."""
    size = int(dataset.episode_buffer["size"])
    dataset.episode_buffer["task"] = [task] * size
    dataset.episode_buffer["episode.quality"] = [
        np.asarray([float(quality)], dtype=np.float32) for _ in range(size)
    ]


def open_camera(args: argparse.Namespace):
    camera_source = int(args.camera) if args.camera.isdecimal() else args.camera
    camera = cv2.VideoCapture(camera_source, cv2.CAP_V4L2)
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    camera.set(cv2.CAP_PROP_FPS, args.fps)
    if not camera.isOpened():
        raise RuntimeError(f"cannot open camera: {args.camera}")
    ok, frame = camera.read()
    if not ok or frame is None:
        camera.release()
        raise RuntimeError(f"camera produced no frame: {args.camera}")
    if frame.shape[:2] != (args.height, args.width):
        camera.release()
        raise RuntimeError(f"camera shape is {frame.shape}, expected {(args.height, args.width, 3)}")
    return camera


def latest_packet(sock: socket.socket, previous: dict | None) -> dict | None:
    current = previous
    while True:
        try:
            payload, peer = sock.recvfrom(MAX_PACKET_BYTES + 1)
        except BlockingIOError:
            return current
        if peer[0] not in ("127.0.0.1", "::1"):
            continue
        raw = json.loads(payload)
        if raw.get('kind') in ('command', 'leader'):
            continue
        candidate = decode_packet(payload)
        candidate['receive_ns'] = raw.get('receive_ns', time.monotonic_ns())
        if current is None or candidate["monotonic_ns"] > current["monotonic_ns"]:
            current = candidate


class SamplePairingUnavailable(RuntimeError):
    """The current camera frame cannot be paired without using stale telemetry."""


def fresh_frame_sample(sock, previous, camera_end_ns, max_age_ms, recovery_s=0.05):
    """Yield briefly to the receiver after a stall; never accept stale pairing."""
    deadline = time.monotonic() + recovery_s
    current = previous
    while True:
        current = latest_packet(sock, current)
        if current is None:
            if time.monotonic() >= deadline:
                raise SamplePairingUnavailable('robot sample is temporarily unavailable')
            time.sleep(0.001)
            continue
        age_ms = (time.monotonic_ns() - current['monotonic_ns']) / 1e6
        image_offset_ms = (current['monotonic_ns'] - camera_end_ns) / 1e6
        if 0 <= age_ms <= max_age_ms and abs(image_offset_ms) <= max_age_ms:
            return current, age_ms
        if age_ms < 0 or time.monotonic() >= deadline:
            raise SamplePairingUnavailable(
                f'robot sample is stale: {age_ms:.1f} ms; '
                f'image offset={image_offset_ms:.1f} ms'
            )
        # Receiver and image writer share this interpreter. Release the GIL
        # so the receiver can journal queued events and update its latest cache.
        time.sleep(0.001)


def wait_for_sample(sock: socket.socket) -> dict:
    print("waiting for official teleop telemetry on localhost ...")
    deadline = time.monotonic() + 30.0
    sample = None
    while sample is None and time.monotonic() < deadline:
        sample = latest_packet(sock, sample)
        if sample is None:
            time.sleep(0.02)
    if sample is None:
        raise RuntimeError("no robot sample received within 30 seconds")
    print(f"bridge connected at sequence {sample['sequence']}")
    return sample


def wait_for_fresh_sample(
    sock: socket.socket,
    previous: dict | None,
    max_age_ms: float,
    timeout_s: float = 5.0,
) -> dict:
    """Drain queued packets and wait for a genuinely fresh bridge sample."""
    print("正在清理等待期间积压的旧样本……")
    deadline = time.monotonic() + timeout_s
    current = previous
    while time.monotonic() < deadline:
        current = latest_packet(sock, current)
        if current is not None:
            age_ms = (time.monotonic_ns() - current["monotonic_ns"]) / 1_000_000.0
            if 0 <= age_ms <= max_age_ms:
                print(f"已收到新鲜桥接样本：sequence={current['sequence']}, age={age_ms:.1f} ms")
                return current
        time.sleep(0.01)
    raise RuntimeError(f"no fresh robot sample received within {timeout_s:.1f} seconds")


def main() -> int:
    def handle_session_end(signum, _frame):
        print(f"\nreceived signal {signum}; finalizing saved episodes", file=sys.stderr)
        raise KeyboardInterrupt

    args = parse_args()
    # Some offline harnesses and older programmatic callers replace
    # validate_args().  Normalize the newly optional policy fields at the main
    # entry as well, so opting out of validation cannot change legacy defaults.
    for name, default in (
        ("video_codec", "libsvtav1"),
        ("video_worker_cpuset", ""),
        ("video_worker_nice", 10),
    ):
        if not hasattr(args, name):
            setattr(args, name, default)
    dataset = None
    camera = None
    sock = None
    audit = None
    episode_open = False
    storage_save_failed = False
    storage_rolled_back = False
    try:
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGHUP, handle_session_end)
        signal.signal(signal.SIGTERM, handle_session_end)
        recovery = globals().get('recover_incomplete_transactions')
        recovered = recovery(args.root) if callable(recovery) else []
        for result in recovered:
            print(
                "检测到上次未完成的保存事务，已自动回滚："
                f"Episode {result.get('episode_index')}，状态={result['status']}"
            )
        validate_args(args)
        from isolated_video import install_video_worker
        # Import LeRobot/PyAV and verify the requested encoder before opening the
        # camera or creating a dataset root. A missing encoder therefore leaves
        # no partial dataset behind.
        video_worker_installed = install_video_worker(
            LeRobotDataset,
            codec=args.video_codec,
            cpuset=args.video_worker_cpuset,
            nice_value=args.video_worker_nice,
        )
        features = {
            "observation.state": {
                "dtype": "float32",
                "shape": (7,),
                "names": STATE_NAMES,
            },
            "action": {
                "dtype": "float32",
                "shape": (7,),
                "names": STATE_NAMES,
            },
            "episode.quality": {
                "dtype": "float32",
                "shape": (1,),
                "names": ["quality_1_to_5"],
            },
            "observation.images.front": {
                "dtype": "video",
                "shape": (args.height, args.width, 3),
                "names": ["height", "width", "channels"],
            },
        }
        camera = open_camera(args)

        if args.resume:
            class LocalRecordingDataset(LeRobotDataset):
                def __init__(self, *values, **kwargs):
                    local_root = Path(kwargs['root'])
                    info = json.loads((local_root / 'meta/info.json').read_text())
                    if info['total_frames'] == 0 and info['total_episodes'] == 0:
                        from tempfile import TemporaryDirectory
                        with TemporaryDirectory() as temporary:
                            fresh = LeRobotDataset.create(
                                repo_id=kwargs['repo_id'], fps=info['fps'], features=features,
                                root=Path(temporary) / 'empty', robot_type=info['robot_type'],
                                batch_encoding_size=1)
                            self.__dict__.update(fresh.__dict__)
                            self.root = local_root
                            self.meta.root = local_root
                            self.meta.info = {**info, 'features': {
                                name: {**feature, 'shape': tuple(feature['shape'])}
                                for name, feature in info['features'].items()}}
                        return
                    super().__init__(*values, **kwargs)

                def load_hf_dataset(self):
                    if self.meta.total_frames == 0 and self.meta.total_episodes == 0:
                        return self.create_hf_dataset()
                    return super().load_hf_dataset()

                def _check_cached_episodes_sufficient(self):
                    if self.meta.total_frames == 0 and self.meta.total_episodes == 0:
                        return True
                    return super()._check_cached_episodes_sufficient()

                def download(self, *values, **kwargs):
                    raise RuntimeError('local recording files are missing; automatic Hub download is disabled')

            dataset = LocalRecordingDataset(
                repo_id=args.repo_id,
                root=args.root,
                revision='local-recording',
                batch_encoding_size=1,
            )
            if dataset.fps != args.fps:
                raise RuntimeError(f"resume fps mismatch: dataset={dataset.fps}, requested={args.fps}")
            for name, expected in features.items():
                actual = dataset.features.get(name)
                if actual is None:
                    raise RuntimeError(f"resume dataset is missing feature: {name}")
                if actual["dtype"] != expected["dtype"] or tuple(actual["shape"]) != tuple(expected["shape"]):
                    raise RuntimeError(f"resume feature mismatch for {name}: {actual} != {expected}")
            print(
                f"resuming existing dataset: episodes={dataset.meta.total_episodes}, "
                f"frames={dataset.meta.total_frames}"
            )
            dataset.start_image_writer(num_processes=0, num_threads=2)
        else:
            dataset = LeRobotDataset.create(
                repo_id=args.repo_id,
                fps=args.fps,
                features=features,
                root=args.root,
                robot_type="stararm102_lumos_single_arm",
                use_videos=True,
                image_writer_processes=0,
                image_writer_threads=2,
                batch_encoding_size=1,
            )
        configuration = {key: str(value) if isinstance(value, Path) else value
                         for key, value in vars(args).items()}
        configuration['video_encoder_process_isolated'] = video_worker_installed
        configuration['packages'] = {name: importlib.metadata.version(name)
                                     for name in ('lerobot', 'numpy')}
        configuration['opencv_version'] = getattr(cv2, '__version__', 'unknown')
        if hasattr(camera, 'get'):
            configuration['camera_negotiated'] = dict(
                fps=camera.get(cv2.CAP_PROP_FPS), width=camera.get(cv2.CAP_PROP_FRAME_WIDTH),
                height=camera.get(cv2.CAP_PROP_FRAME_HEIGHT), fourcc=camera.get(cv2.CAP_PROP_FOURCC),
                backend=camera.getBackendName())
        if hasattr(camera, 'get'):
            configuration['camera_controls_observed'] = {
                name: camera.get(getattr(cv2, name)) for name in
                ('CAP_PROP_EXPOSURE', 'CAP_PROP_AUTO_EXPOSURE', 'CAP_PROP_GAIN',
                 'CAP_PROP_AUTO_WB', 'CAP_PROP_WB_TEMPERATURE') if hasattr(cv2, name)}
        # Bind only after dataset initialization, avoiding a stale startup queue.
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((args.host, args.port))
        sock.setblocking(False)
        sample = wait_for_sample(sock)
        audit = TimingAudit(args.root, sock, configuration)
        def record_storage_stage(event):
            with (audit.directory / 'storage_operations.jsonl').open('a', encoding='utf-8') as out:
                out.write(json.dumps(event)+'\n')
        install_video_worker(
            LeRobotDataset,
            record_storage_stage,
            codec=args.video_codec,
            cpuset=args.video_worker_cpuset,
            nice_value=args.video_worker_nice,
        )
        audit.wait_for_history()
        telemetry = audit
        frames_per_episode = (
            round(args.episode_seconds * args.fps) if args.episode_seconds is not None else None
        )
        print(f"dataset root: {args.root}")
        print(
            "video save policy: "
            f"codec={args.video_codec}, worker_cpuset={args.video_worker_cpuset or 'system'}, "
            f"worker_nice={args.video_worker_nice}"
        )
        if frames_per_episode is None:
            print(f"format={CODEBASE_VERSION}, episode duration=operator controlled (no time limit)")
        else:
            print(f"format={CODEBASE_VERSION}, maximum frames/episode={frames_per_episode}")

        saved_episodes = 0
        current_task = args.task
        finish_requested = False
        while saved_episodes < args.episodes and not finish_requested:
            episode_index = dataset.meta.total_episodes
            if not args.auto_start:
                while True:
                    start_choice = wait_to_start(episode_index, current_task)
                    if start_choice is True:
                        break
                    if start_choice is False:
                        finish_requested = True
                        break
                    current_task = prompt_text("请输入本组的自定义语言标注")
                if finish_requested:
                    break
            sample = wait_for_fresh_sample(telemetry, None, args.max_sample_age_ms)
            audit.begin(episode_index)
            episode_open = True
            next_tick = time.monotonic()
            quit_after_save = False
            if not args.auto_start:
                print("正在采集……")
                print("[Space] 结束本组并进入评分")
                print("[q] 结束本组，完成评分和保存后退出数采")
            frame_index = 0
            dropped_unpaired_frames = 0
            telemetry_pause_start = None
            telemetry_pause_total_s = 0.0
            telemetry_pause_longest_s = 0.0
            telemetry_notice_second = -1
            timing_interrupted = False
            input_context = nullcontext(None) if args.auto_start else cbreak_stdin()
            with input_context as capture_fd:
                while frames_per_episode is None or frame_index < frames_per_episode:
                    if not args.auto_start:
                        key = read_key(capture_fd, timeout=0)
                        if key in (" ", "q") and telemetry_pause_start is not None:
                            timing_interrupted = True
                            finish_requested = key == "q"
                            print(
                                f"Episode {episode_index}：遥测尚未恢复，当前未保存组将丢弃；"
                                + ("程序随后安全结束" if finish_requested else "使用原编号重采")
                            )
                            break
                        if key == " " and frame_index > 0:
                            print(f"Episode {episode_index}：操作者已结束采集")
                            break
                        if key == "q":
                            quit_after_save = True
                            print(f"Episode {episode_index}：请完成评分，自动保存后程序再退出")
                            break
                    camera_start_ns = time.monotonic_ns()
                    ok, bgr = camera.read()
                    camera_end_ns = time.monotonic_ns()
                    if not ok or bgr is None:
                        raise RuntimeError("camera read failed")
                    try:
                        sample, age_ms = fresh_frame_sample(
                            telemetry, sample, camera_end_ns, args.max_sample_age_ms)
                    except SamplePairingUnavailable as exc:
                        dropped_unpaired_frames += 1
                        now = time.monotonic()
                        if telemetry_pause_start is None:
                            telemetry_pause_start = now
                            telemetry_notice_second = -1
                            print(
                                f"Episode {episode_index}：检测到短时遥测抖动，"
                                "本次相机帧未写入，正在等待新鲜样本……"
                            )
                        paused_s = now - telemetry_pause_start
                        telemetry_pause_longest_s = max(telemetry_pause_longest_s, paused_s)
                        notice_second = int(paused_s)
                        if notice_second > telemetry_notice_second:
                            telemetry_notice_second = notice_second
                            print(
                                f"遥测暂停 {paused_s:.1f}s，已跳过 "
                                f"{dropped_unpaired_frames} 个未配对相机帧：{exc}"
                            )
                        if paused_s >= args.telemetry_recovery_seconds:
                            telemetry_pause_total_s += paused_s
                            timing_interrupted = True
                            print(
                                f"Episode {episode_index}：遥测连续中断超过 "
                                f"{args.telemetry_recovery_seconds:.1f}s；"
                                "只丢弃当前未保存组，已保存组不受影响。"
                            )
                            break
                        time.sleep(min(0.01, 1.0 / args.fps))
                        next_tick = time.monotonic()
                        continue
                    if telemetry_pause_start is not None:
                        pause_s = time.monotonic() - telemetry_pause_start
                        telemetry_pause_total_s += pause_s
                        telemetry_pause_longest_s = max(telemetry_pause_longest_s, pause_s)
                        print(
                            f"遥测已恢复（暂停 {pause_s:.3f}s，跳过 "
                            f"{dropped_unpaired_frames} 个未配对相机帧），继续当前组。"
                        )
                        telemetry_pause_start = None
                        telemetry_notice_second = -1
                        next_tick = time.monotonic()
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    write_start_ns = time.monotonic_ns()
                    dataset.add_frame(
                        {
                            "observation.state": np.asarray(sample["observation"], dtype=np.float32),
                            "action": np.asarray(sample["action"], dtype=np.float32),
                            "observation.images.front": rgb,
                            "episode.quality": np.asarray([0.0], dtype=np.float32),
                            "task": current_task,
                        }
                    )
                    audit.frame(frame_evidence(episode_index, frame_index, args.fps, rgb,
                                              camera_start_ns, camera_end_ns, sample,
                                              write_start_ns, time.monotonic_ns()))
                    if frame_index % args.fps == 0:
                        frame_limit = str(frames_per_episode) if frames_per_episode is not None else "no-limit"
                        print(
                            f"episode={episode_index} frame={frame_index}/{frame_limit} "
                            f"bridge_age={age_ms:.1f}ms"
                        )
                    next_tick += 1.0 / args.fps
                    delay = next_tick - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    else:
                        next_tick = time.monotonic()
                    frame_index += 1

            if timing_interrupted:
                audit.finish(
                    'telemetry_interrupted',
                    frame_count=frame_index,
                    dropped_unpaired_frames=dropped_unpaired_frames,
                    telemetry_pause_total_s=telemetry_pause_total_s,
                    telemetry_pause_longest_s=telemetry_pause_longest_s,
                )
                dataset.clear_episode_buffer(delete_images=True)
                episode_open = False
                if finish_requested:
                    break
                print(f"Episode {episode_index} 未保存；回到准备状态并沿用原编号。")
                continue

            if frames_per_episode is not None and frame_index >= frames_per_episode:
                print(
                    f"Episode {episode_index} reached the configured maximum of "
                    f"{frames_per_episode} frames"
                )

            if dataset.episode_buffer is None or int(dataset.episode_buffer["size"]) == 0:
                audit.finish('empty')
                dataset.clear_episode_buffer(delete_images=True)
                episode_open = False
                print(f"episode {episode_index}: no frames captured; retrying same number")
                continue

            if args.auto_review:
                audit.wait_for_after(camera_end_ns)
                quality = 5
            else:
                print("\n本组采集已结束，请评分；只有明确输入 j 才会丢弃本组。")
                quality = prompt_quality()

            if quality is None:
                audit.finish('operator_discarded')
                dataset.clear_episode_buffer(delete_images=True)
                episode_open = False
                print(f"episode {episode_index} discarded; retrying episode {episode_index} with the same task")
                continue

            annotate_episode_buffer(dataset, current_task, quality)
            audit.wait_for_after(camera_end_ns)
            audit.finish(
                'prepared', task=current_task, quality=quality, frame_count=frame_index,
                dropped_unpaired_frames=dropped_unpaired_frames,
                telemetry_pause_total_s=telemetry_pause_total_s,
                telemetry_pause_longest_s=telemetry_pause_longest_s,
            )
            print(
                f"正在保存 Episode {episode_index}（{frame_index} 帧）；"
                "遥操作应继续保持，保存完成前不要关闭两个终端……",
                flush=True,
            )
            # Close the previous episode before taking the transaction snapshot.
            # Each new episode is then forced into independent parquet/video
            # files, so a failed encoder cannot contaminate an earlier episode.
            if callable(getattr(dataset, '_close_writer', None)):
                dataset._close_writer()
            save_start_ns = time.monotonic_ns()
            transaction_class = globals().get('EpisodeSaveTransaction')
            if transaction_class is None:
                # Compatibility path for the isolated AST harness used by the
                # offline unit test.  The installed recorder always imports the
                # transaction class and cannot enter this branch.
                dataset.save_episode()
                save_end_ns = time.monotonic_ns()
                from timing_audit import write_json
                write_json(
                    audit.directory / f'commit_{episode_index:06d}_{audit.attempt_id}.json',
                    dict(
                    episode_index=episode_index, attempt_id=audit.attempt_id,
                    frame_count=frame_index, status='save_episode_returned',
                    dropped_unpaired_frames=dropped_unpaired_frames,
                    telemetry_pause_total_s=telemetry_pause_total_s,
                    telemetry_pause_longest_s=telemetry_pause_longest_s,
                    save_start_ns=save_start_ns, save_end_ns=save_end_ns))
            else:
                commit_path = audit.directory / f'commit_{episode_index:06d}_{audit.attempt_id}.json'
                transaction = transaction_class(
                    args.root, episode_index, audit.attempt_id, audit.directory, commit_path)
                try:
                    transaction.isolate_episode_files(dataset)
                    dataset.save_episode()
                    transaction.restore_runtime_hooks(dataset)
                    transaction.close_writer(dataset)
                    payload = transaction.verify_payload(frame_index)
                    save_end_ns = time.monotonic_ns()
                    transaction.commit(dict(
                        episode_index=episode_index, attempt_id=audit.attempt_id,
                        frame_count=frame_index, status='save_episode_returned',
                        dropped_unpaired_frames=dropped_unpaired_frames,
                        telemetry_pause_total_s=telemetry_pause_total_s,
                        telemetry_pause_longest_s=telemetry_pause_longest_s,
                        save_start_ns=save_start_ns, save_end_ns=save_end_ns,
                        transaction_schema_version=1, payload=payload))
                except BaseException:
                    storage_save_failed = True
                    transaction.restore_runtime_hooks(dataset)
                    transaction.close_writer(dataset)
                    try:
                        transaction.rollback()
                        storage_rolled_back = True
                        print(
                            f"Episode {episode_index} 保存失败；本次半成品已回滚，"
                            "此前已保存的数据保持不变。",
                            file=sys.stderr,
                        )
                    except Exception as rollback_exc:
                        print(
                            f"Episode {episode_index} 保存失败且自动回滚未完成：{rollback_exc}；"
                            "已保留事务证据，禁止继续向该数据集写入。",
                            file=sys.stderr,
                        )
                    raise
            episode_open = False
            saved_episodes += 1
            save_seconds = (save_end_ns - save_start_ns) / 1e9
            print(
                f"episode {episode_index} saved automatically in {save_seconds:.1f}s: "
                f"task={current_task!r}, quality={quality}"
            )

            if quit_after_save:
                print("quit requested during capture; the current episode is saved, so the session can end safely")
                finish_requested = True
            elif saved_episodes < args.episodes and not args.auto_start:
                next_task, finish_requested = choose_next_task(current_task, dataset.meta.total_episodes)
                if next_task is not None:
                    current_task = next_task

        completed_audit = audit
        audit.close()
        audit = None
        dataset.stop_image_writer()
        dataset.finalize()
        completed_audit.finalized()
        dataset = None
        print("dataset finalized successfully")
        return 0
    except KeyboardInterrupt:
        print("\nrecording interrupted; incomplete current episode will be discarded", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"recording failed: {exc}", file=sys.stderr)
        return 1
    finally:
        closed_audit = audit
        audit_closed = False
        if audit is not None:
            try:
                audit.close()
                audit_closed = True
            except Exception as exc:
                print(f'timing audit close warning: {exc}', file=sys.stderr)
        if dataset is not None:
            if episode_open:
                try:
                    dataset.clear_episode_buffer(delete_images=True)
                except Exception as exc:
                    print(f"discard warning: {exc}", file=sys.stderr)
            try:
                dataset.stop_image_writer()
                if storage_save_failed:
                    if audit_closed:
                        if storage_rolled_back:
                            closed_audit.finalized(status='save_failure_rolled_back')
                    if storage_rolled_back:
                        print('save rollback completed; previous committed episodes remain valid')
                    else:
                        print(
                            'save rollback incomplete; dataset was not finalized and must be recovered before reuse',
                            file=sys.stderr,
                        )
                else:
                    dataset.finalize()
                    if audit_closed:
                        closed_audit.finalized()
                    print('saved episodes finalized; current unsaved episode discarded')
            except Exception as exc:
                print(f"finalize warning: {exc}", file=sys.stderr)
        if camera is not None:
            camera.release()
        if sock is not None:
            sock.close()


if __name__ == "__main__":
    raise SystemExit(main())

