#!/usr/bin/env python3
"""Read-only teleoperation package and X5 readiness checks."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import sys
import glob
from pathlib import Path

from activate_calibration import validate_calibration


MODULE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = MODULE_ROOT.parent


def check(name: str, ok: bool, detail: str) -> bool:
    print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def main() -> int:
    results: list[bool] = []
    results.append(check("architecture", platform.machine() in {"aarch64", "arm64"}, platform.machine()))
    results.append(check("Python", sys.version_info[:2] == (3, 10), sys.version.split()[0]))

    manifest = json.loads((PROJECT_ROOT / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
    expected = manifest["teleoperation"]["upstream_entry_sha256"]
    entry = MODULE_ROOT / "upstream" / "stararm102_lumos_teleop.py"
    actual = hashlib.sha256(entry.read_bytes()).hexdigest() if entry.is_file() else "missing"
    results.append(check("upstream identity", actual == expected, actual))

    calibration = MODULE_ROOT / "config" / "calibration.json"
    try:
        calibration_data, calibration_actual = validate_calibration(calibration)
        results.append(check("active calibration", True, calibration_actual))
        factory_expected = manifest["device_configuration"]["calibration_sha256"]
        identity = "factory" if calibration_actual == factory_expected else "field-updated"
        print(f"[INFO] calibration provenance: {identity}; active={calibration}")
    except Exception as exc:
        calibration_data = {}
        results.append(check("active calibration", False, str(exc)))

    for module_name in ("numpy", "serial", "fashionstar_uart_sdk", "startouch", "startouchclass"):
        found = importlib.util.find_spec(module_name) is not None
        results.append(check(f"module {module_name}", found, "available" if found else "missing"))

    try:
        can_interface = calibration_data["can_interface"]
    except Exception:
        can_interface = "invalid"
    can_path = Path("/sys/class/net") / can_interface
    state = "present" if can_path.exists() else "not present; launcher may select the only available CAN interface"
    print(f"[DEVICE] {can_path}: {state}")
    serial_candidates = sorted(set(
        glob.glob("/dev/serial/by-id/*")
        + glob.glob("/dev/ttyUSB*")
        + glob.glob("/dev/ttyACM*")
        + (["/dev/ttyS1"] if Path("/dev/ttyS1").exists() else [])
    ))
    print(f"[DEVICE] leader serial candidates: {serial_candidates or 'none'}")

    ready = all(results)
    print("TELEOP_OFFLINE_READY" if ready else "TELEOP_OFFLINE_NOT_READY")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
