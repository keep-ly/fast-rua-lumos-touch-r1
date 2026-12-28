#!/usr/bin/env python3
"""Read-only X5 data-collection readiness checks."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPECTED = {
    "lerobot": "0.4.1",
    "torch": "2.7.1",
    "torchvision": "0.22.1",
    "numpy": "2.2.6",
    "opencv-python-headless": "4.12.0.88",
    "datasets": "4.1.1",
    "pyarrow": "25.0.1",
    "av": "15.1.0",
    "huggingface-hub": "0.35.3",
}


def check(name: str, ok: bool, detail: str) -> bool:
    print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def parse_args():
    parser = argparse.ArgumentParser(description="Read-only data-collection readiness checks")
    parser.add_argument(
        "--low-load-video",
        action="store_true",
        help="also verify the optional H.264 and CPU-isolation prerequisites",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results = [check("Python", sys.version_info[:2] == (3, 10), sys.version.split()[0])]
    for package, expected in EXPECTED.items():
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            actual = "missing"
        results.append(check(package, actual == expected, actual))

    calibration = PROJECT_ROOT / "teleoperation" / "config" / "calibration.json"
    try:
        interface = json.loads(calibration.read_text(encoding="utf-8"))["can_interface"]
    except Exception as exc:
        interface = f"invalid: {exc}"
    results.append(check("calibration CAN", isinstance(interface, str) and bool(interface), str(interface)))
    results.append(check("camera /dev/video0", Path("/dev/video0").exists(), "present" if Path("/dev/video0").exists() else "missing"))

    free_gib = shutil.disk_usage(PROJECT_ROOT).free / (1024 ** 3)
    results.append(check("free disk", free_gib >= 5.0, f"{free_gib:.1f} GiB"))
    if args.low_load_video:
        cpu_count = os.cpu_count() or 0
        available_cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(cpu_count))
        isolation_ok = set(range(8)).issubset(available_cpus)
        results.append(
            check(
                "8-core isolation",
                isolation_ok,
                f"logical_cpus={cpu_count}, available={available_cpus}",
            )
        )
        taskset = shutil.which("taskset")
        results.append(check("taskset", taskset is not None, taskset or "missing"))
        try:
            import av

            codec = av.codec.Codec("h264", "w")
            codec_detail = f"{codec.name}: {codec.long_name}"
            codec_ok = True
        except Exception as exc:
            codec_detail = str(exc)
            codec_ok = False
        results.append(check("PyAV H.264 encoder", codec_ok, codec_detail))
        if isolation_ok:
            print("[INFO] candidate CPU partition: teleop=0-3 recorder/video=4-7")
    ready = all(results)
    print("DATA_COLLECTION_READY" if ready else "DATA_COLLECTION_NOT_READY")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())

