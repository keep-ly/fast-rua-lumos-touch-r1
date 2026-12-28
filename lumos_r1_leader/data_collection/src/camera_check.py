#!/usr/bin/env python3
"""Read a few camera frames without touching serial, CAN, or robot hardware."""

from __future__ import annotations

import argparse
import time

import cv2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", default="/dev/video0")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frames", type=int, default=30)
    args = parser.parse_args()
    if args.frames < 2 or min(args.width, args.height, args.fps) <= 0:
        raise RuntimeError("invalid camera parameters")

    source = int(args.camera) if args.camera.isdecimal() else args.camera
    camera = cv2.VideoCapture(source, cv2.CAP_V4L2)
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    camera.set(cv2.CAP_PROP_FPS, args.fps)
    if not camera.isOpened():
        raise RuntimeError(f"cannot open camera: {args.camera}")
    try:
        start = time.monotonic()
        shape = None
        for _ in range(args.frames):
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("camera read failed")
            shape = frame.shape
        elapsed = time.monotonic() - start
    finally:
        camera.release()
    measured_fps = args.frames / elapsed
    if shape[:2] != (args.height, args.width):
        raise RuntimeError(f"unexpected frame shape: {shape}")
    print("CAMERA CHECK OK")
    print(f"device={args.camera}, shape={shape}, frames={args.frames}, measured_fps={measured_fps:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

