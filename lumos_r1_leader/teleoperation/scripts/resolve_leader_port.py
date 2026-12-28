#!/usr/bin/env python3
"""Find a Star Arm leader on USB serial or the X5 board UART using ping only."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import fashionstar_uart_sdk as uservo
import serial


def candidates(calibration: Path | None, explicit: str | None) -> list[str]:
    if explicit:
        return [explicit]
    values: list[str] = []
    values.extend(sorted(glob.glob("/dev/serial/by-id/*")))
    values.extend(sorted(glob.glob("/dev/ttyUSB*")))
    values.extend(sorted(glob.glob("/dev/ttyACM*")))
    if calibration and calibration.is_file():
        try:
            value = json.loads(calibration.read_text(encoding="utf-8")).get("leader_port")
            if isinstance(value, str) and value:
                values.append(value)
        except (OSError, ValueError):
            pass
    values.append("/dev/ttyS1")

    result: list[str] = []
    devices: set[tuple[int, int]] = set()
    for value in values:
        try:
            stat = os.stat(value)
        except OSError:
            continue
        identity = (stat.st_dev, stat.st_rdev)
        if identity in devices:
            continue
        devices.add(identity)
        result.append(value)
    return result


def probe(port: str, ids: list[int], baudrate: int) -> tuple[bool, list[int], str | None]:
    try:
        with serial.Serial(port, baudrate=baudrate, timeout=0) as uart:
            bus = uservo.UartServoManager(uart)
            missing = [servo_id for servo_id in ids if not bus.ping(servo_id)]
        return not missing, missing, None
    except (serial.SerialException, OSError) as exc:
        return False, ids, str(exc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--port", help="only probe this explicit port")
    parser.add_argument("--baudrate", type=int, default=1_000_000)
    parser.add_argument("--ids", type=int, nargs="+", default=list(range(8)))
    args = parser.parse_args()
    if args.baudrate <= 0 or any(not 0 <= value <= 253 for value in args.ids):
        parser.error("baudrate must be positive and IDs must be in 0..253")

    ports = candidates(args.calibration, args.port)
    if not ports:
        print("未找到USB串口或X5板载UART候选设备。", file=sys.stderr)
        return 2
    for port in ports:
        ok, missing, error = probe(port, args.ids, args.baudrate)
        physical = str(Path(port).resolve())
        if ok:
            print(f"主臂连接已确认：{port} -> {physical}，ID {args.ids} 全部响应。", file=sys.stderr)
            print(port)
            return 0
        detail = f"打开失败：{error}" if error else f"未响应ID：{missing}"
        print(f"跳过 {port} -> {physical}（{detail}）", file=sys.stderr)
    print("候选串口均未检测到完整主臂；未发送运动、扭矩或零点指令。", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

