"""Run the unchanged official video encoder in one persistent worker process.

The worker imports LeRobot/PyAV once at recorder startup. Keeping it alive
avoids paying the aarch64 import cost for every episode while preserving process
isolation between video work and the telemetry receiver interpreter.
"""
import atexit
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback


SUPPORTED_VIDEO_CODECS = ("libsvtav1", "h264", "hevc")
_CPUSET_PATTERN = re.compile(r"^\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*$")


def validate_worker_policy(codec="libsvtav1", cpuset="", nice_value=10):
    if codec not in SUPPORTED_VIDEO_CODECS:
        raise ValueError(
            f"unsupported video codec {codec!r}; expected one of {SUPPORTED_VIDEO_CODECS}"
        )
    cpuset = str(cpuset or "").strip()
    if cpuset and not _CPUSET_PATTERN.fullmatch(cpuset):
        raise ValueError("video worker cpuset must look like '4-7' or '4,5,6,7'")
    nice_value = int(nice_value)
    if not 0 <= nice_value <= 19:
        raise ValueError("video worker nice value must be in [0, 19]")
    return codec, cpuset, nice_value


def build_worker_command(python_executable, script_path, codec="libsvtav1", cpuset="", nice_value=10):
    codec, cpuset, nice_value = validate_worker_policy(codec, cpuset, nice_value)
    command = [python_executable, str(script_path), "--worker"]
    if nice_value:
        command = ["nice", "-n", str(nice_value), *command]
    if cpuset:
        if shutil.which("taskset") is None:
            raise RuntimeError("video worker CPU isolation requested but taskset is unavailable")
        command = ["taskset", "-c", cpuset, *command]
    return command


class _PersistentVideoWorker:
    def __init__(self, codec="libsvtav1", cpuset="", nice_value=10):
        codec, cpuset, nice_value = validate_worker_policy(codec, cpuset, nice_value)
        self.policy = (codec, cpuset, nice_value)
        environment = os.environ.copy()
        environment["LEROBOT_VIDEO_CODEC"] = codec
        command = build_worker_command(
            sys.executable,
            Path(__file__).resolve(),
            codec=codec,
            cpuset=cpuset,
            nice_value=nice_value,
        )
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=environment,
        )
        self._lock = threading.Lock()
        ready = self._read_response()
        if ready.get("status") != "ready":
            self.close()
            raise RuntimeError(f"video worker did not become ready: {ready}")

    def _read_response(self):
        if self._process.stdout is None:
            raise RuntimeError("video worker stdout is unavailable")
        line = self._process.stdout.readline()
        if not line:
            code = self._process.poll()
            raise RuntimeError(f"video worker stopped unexpectedly (exit={code})")
        return json.loads(line)

    def call(self, function, args, kwargs):
        with self._lock:
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"video worker is not running (exit={self._process.returncode})"
                )
            if self._process.stdin is None:
                raise RuntimeError("video worker stdin is unavailable")
            request = dict(function=function, args=args, kwargs=kwargs)
            self._process.stdin.write(json.dumps(request, default=str) + "\n")
            self._process.stdin.flush()
            response = self._read_response()
            if response.get("status") != "returned":
                raise RuntimeError(
                    f"video worker {function} failed: {response.get('error', response)}"
                )

    def close(self):
        process = getattr(self, "_process", None)
        if process is None:
            return
        try:
            if process.poll() is None:
                try:
                    if process.stdin is not None:
                        process.stdin.write(json.dumps({"command": "close"}) + "\n")
                        process.stdin.flush()
                except (BrokenPipeError, OSError):
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=5)
        finally:
            for stream in (process.stdin, process.stdout):
                if stream is not None and not stream.closed:
                    stream.close()


_WORKER = None
_WORKER_LOCK = threading.Lock()


def _get_worker(codec="libsvtav1", cpuset="", nice_value=10):
    global _WORKER
    policy = validate_worker_policy(codec, cpuset, nice_value)
    with _WORKER_LOCK:
        if _WORKER is None:
            _WORKER = _PersistentVideoWorker(*policy)
            atexit.register(_WORKER.close)
        elif _WORKER.policy != policy:
            raise RuntimeError(
                f"video worker already started with policy {_WORKER.policy}; requested {policy}"
            )
        return _WORKER


def _run_official(function, args, kwargs, on_stage=None, codec="libsvtav1", cpuset="", nice_value=10):
    started = time.monotonic_ns()
    if on_stage:
        on_stage(dict(operation=function, phase='start', monotonic_ns=started))
    status = 'failed'
    try:
        _get_worker(codec, cpuset, nice_value).call(function, args, kwargs)
        status = 'returned'
    finally:
        if on_stage:
            on_stage(dict(operation=function, phase='end', status=status,
                          monotonic_ns=time.monotonic_ns(), start_ns=started))


def isolated_encode_video_frames(*args, **kwargs):
    return _run_official('encode_video_frames', args, kwargs)


def isolated_concatenate_video_files(*args, **kwargs):
    return _run_official('concatenate_video_files', args, kwargs)


def install_video_worker(
    dataset_type,
    on_stage=None,
    *,
    codec="libsvtav1",
    cpuset="",
    nice_value=10,
):
    module = inspect.getmodule(dataset_type)
    if module is None or not callable(getattr(module, 'encode_video_frames', None)):
        return False
    codec, cpuset, nice_value = validate_worker_policy(codec, cpuset, nice_value)
    _get_worker(codec, cpuset, nice_value)

    def encode(*args, **kwargs):
        return _run_official(
            'encode_video_frames', args, kwargs, on_stage, codec, cpuset, nice_value
        )

    def concatenate(*args, **kwargs):
        return _run_official(
            'concatenate_video_files', args, kwargs, on_stage, codec, cpuset, nice_value
        )

    module.encode_video_frames = encode
    module.concatenate_video_files = concatenate
    return True


def _normalize_job(job, codec=None):
    if job['function'] == 'encode_video_frames' and codec:
        job.setdefault('kwargs', {}).setdefault('vcodec', codec)
    if job['function'] == 'concatenate_video_files':
        if job['args']:
            job['args'][0] = [Path(path) for path in job['args'][0]]
        elif 'input_video_paths' in job['kwargs']:
            job['kwargs']['input_video_paths'] = [
                Path(path) for path in job['kwargs']['input_video_paths']
            ]
    return job


def _worker_main():
    import av
    from lerobot.datasets import video_utils

    codec = os.environ.get("LEROBOT_VIDEO_CODEC", "libsvtav1")
    validate_worker_policy(codec)
    # Fail before an episode is recorded if the installed PyAV build cannot encode it.
    av.codec.Codec(codec, "w")
    print(json.dumps({"status": "ready", "codec": codec}), flush=True)
    for line in sys.stdin:
        try:
            job = json.loads(line)
            if job.get('command') == 'close':
                return 0
            if job.get('function') not in (
                'encode_video_frames',
                'concatenate_video_files',
            ):
                raise ValueError('unsupported isolated video operation')
            job = _normalize_job(job, codec)
            getattr(video_utils, job['function'])(*job['args'], **job['kwargs'])
            print(json.dumps({"status": "returned"}), flush=True)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({"status": "failed", "error": str(exc)}), flush=True)
    return 0


if __name__ == '__main__':
    if sys.argv[1:] != ['--worker']:
        raise SystemExit('isolated_video.py is an internal worker entry')
    raise SystemExit(_worker_main())
