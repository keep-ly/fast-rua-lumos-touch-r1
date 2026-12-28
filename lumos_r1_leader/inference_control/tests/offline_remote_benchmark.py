"""Camera-to-GPU ACT benchmark that never imports or connects the robot SDK."""
from __future__ import annotations

import argparse
import json
import resource
import time

import numpy as np

from act_execution_plugins import PolicyPipeline
from raw_mjpeg_camera import RawMjpegCamera
from remote_bpu_backend import RemoteBPUBackend


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=float), q)) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--server', required=True)
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--camera', default='/dev/video0')
    parser.add_argument('--seconds', type=float, default=10.0)
    parser.add_argument('--max-inflight', type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error('--seconds must be positive')

    state = np.zeros(7, dtype=np.float32)
    camera = RawMjpegCamera(args.camera, 640, 480, 30)
    backend = RemoteBPUBackend(
        args.server, timeout_s=2.0, model_id=args.model_id,
        jpeg_quality=70, max_workers=args.max_inflight,
    )
    pipeline = PolicyPipeline(backend, 'temporal', 100, .01, 'none', 5)
    pipeline.reset(state)
    # Warm-up is image/model only. No startouchclass/SingleArm/CAN import exists
    # anywhere in this benchmark.
    backend.infer(np.zeros((1, 3, 480, 640), dtype=np.float32), state)

    pending = {}
    buffered = {}
    expected = None
    frames = submitted = completed = selected = expired = 0
    roundtrips = []
    server_times = []
    jpeg_sizes = []
    camera.connect()
    try:
        camera.async_read(timeout_ms=2000)
        wall_start = time.monotonic()
        cpu_start = resource.getrusage(resource.RUSAGE_SELF)
        while time.monotonic() - wall_start < args.seconds:
            frame = camera.async_read(timeout_ms=500)
            frames += 1
            now = time.monotonic()
            for request_id, (future, stamp) in list(pending.items()):
                if future.done():
                    del pending[request_id]
                    result_id, chunk, metrics = future.result()
                    buffered[result_id] = chunk
                    completed += 1
                    roundtrips.append(metrics['roundtrip_ms'])
                    server_times.append(metrics['server_inference_ms'])
                    jpeg_sizes.append(metrics['jpeg_bytes'])
                elif now - stamp > 2.0:
                    del pending[request_id]
                    expired += 1
                    buffered[request_id] = None
            if len(pending) < args.max_inflight:
                future = backend.infer_jpeg_async(frame, state)
                request_id = future.request_id
                if expected is None:
                    expected = request_id
                pending[request_id] = (future, now)
                submitted += 1
            while expected is not None and expected in buffered:
                chunk = buffered.pop(expected)
                expected += 1
                if chunk is not None:
                    pipeline.step_from_chunk(chunk)
                    selected += 1

        drain_deadline = time.monotonic() + 3
        while pending and time.monotonic() < drain_deadline:
            for request_id, (future, _) in list(pending.items()):
                if future.done():
                    del pending[request_id]
                    result_id, chunk, metrics = future.result()
                    buffered[result_id] = chunk
                    completed += 1
                    roundtrips.append(metrics['roundtrip_ms'])
                    server_times.append(metrics['server_inference_ms'])
                    jpeg_sizes.append(metrics['jpeg_bytes'])
            while expected is not None and expected in buffered:
                chunk = buffered.pop(expected)
                expected += 1
                if chunk is not None:
                    pipeline.step_from_chunk(chunk)
                    selected += 1
            time.sleep(.001)

        elapsed = time.monotonic() - wall_start
        cpu_end = resource.getrusage(resource.RUSAGE_SELF)
        cpu_seconds = (
            cpu_end.ru_utime + cpu_end.ru_stime
            - cpu_start.ru_utime - cpu_start.ru_stime
        )
        result = {
            'mode': 'offline_camera_gpu_no_arm_no_can',
            'wall_seconds': round(elapsed, 3),
            'max_inflight': args.max_inflight,
            'camera_frames': frames,
            'camera_hz': round(frames / elapsed, 2),
            'submitted': submitted,
            'submit_hz': round(submitted / elapsed, 2),
            'completed': completed,
            'complete_hz': round(completed / elapsed, 2),
            'temporally_selected': selected,
            'expired': expired,
            'pending': len(pending),
            'buffered': len(buffered),
            'process_cpu_percent': round(100 * cpu_seconds / elapsed, 1),
            'roundtrip_ms_median': round(percentile(roundtrips, 50), 3),
            'roundtrip_ms_p95': round(percentile(roundtrips, 95), 3),
            'server_ms_median': round(percentile(server_times, 50), 3),
            'server_ms_p95': round(percentile(server_times, 95), 3),
            'jpeg_bytes_median': round(percentile(jpeg_sizes, 50)),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        camera.disconnect()
        backend.close()


if __name__ == '__main__':
    main()
