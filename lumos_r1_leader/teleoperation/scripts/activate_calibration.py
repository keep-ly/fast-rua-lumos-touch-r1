#!/usr/bin/env python3
"""Validate, back up and atomically activate one product calibration file."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile


MODULE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = MODULE_ROOT.parent
DEFAULT_ACTIVE = MODULE_ROOT / "config" / "calibration.json"
DEFAULT_HISTORY = PROJECT_ROOT / "var" / "calibration"


def _finite_list(data: dict, name: str, length: int) -> list[float]:
    value = data.get(name)
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f"{name} 必须是长度为 {length} 的数组")
    if any(isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) for item in value):
        raise ValueError(f"{name} 必须全部是有限数值")
    return [float(item) for item in value]


def validate_calibration(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or data.get("format_version") != 1:
        raise ValueError("只支持 format_version=1 的产品校准文件")
    if not isinstance(data.get("leader_port"), str) or not data["leader_port"]:
        raise ValueError("leader_port 缺失或无效")
    if not isinstance(data.get("can_interface"), str) or not re.fullmatch(r"can\d+", data["can_interface"]):
        raise ValueError("can_interface 必须形如 can0 或 can1")
    joint_map = data.get("joint_map")
    if not isinstance(joint_map, list) or sorted(joint_map) != list(range(6)):
        raise ValueError("joint_map 必须是 0～5 的不重复排列")
    signs = _finite_list(data, "signs", 6)
    if any(value not in (-1.0, 1.0) for value in signs):
        raise ValueError("signs 只能包含 -1 或 1")
    gain = data.get("gain")
    if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(gain) or not 0 < gain <= 1:
        raise ValueError("gain 必须在 (0, 1] 范围内")
    home = _finite_list(data, "leader_home_deg", 6)
    lower = _finite_list(data, "leader_range_min_deg", 6)
    upper = _finite_list(data, "leader_range_max_deg", 6)
    if any(lo > value or value > hi for lo, value, hi in zip(lower, home, upper)):
        raise ValueError("主臂参考姿态必须位于记录范围内")
    _finite_list(data, "lumos_home_rad", 6)
    if not isinstance(data.get("gripper_enabled"), bool):
        raise ValueError("gripper_enabled 必须是布尔值")
    if data["gripper_enabled"]:
        gripper = data.get("gripper_range")
        if not isinstance(gripper, dict):
            raise ValueError("启用夹爪时必须包含 gripper_range")
        for name in ("closed_deg", "open_deg"):
            value = gripper.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"gripper_range.{name} 必须是有限数值")
        if float(gripper["closed_deg"]) == float(gripper["open_deg"]):
            raise ValueError("夹爪完全闭合和完全打开位置不能相同")
    return data, hashlib.sha256(raw).hexdigest()


def backup_active(active: Path, history: Path) -> Path | None:
    if not active.is_file():
        return None
    _, digest = validate_calibration(active)
    history.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    destination = history / f"calibration_{stamp}_{digest[:12]}.json"
    if not destination.exists():
        shutil.copy2(active, destination)
    return destination


def record_active(active: Path, history: Path, source: Path, backup: Path | None) -> str:
    data, digest = validate_calibration(active)
    history.mkdir(parents=True, exist_ok=True)
    record = {
        "active_path": active.as_posix(),
        "sha256": digest,
        "activated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source": source.as_posix(),
        "backup": backup.as_posix() if backup else None,
        "leader_port": data["leader_port"],
        "can_interface": data["can_interface"],
        "lumos_home_rad": data["lumos_home_rad"],
    }
    target = history / "active.json"
    target.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return digest


def activate(source: Path, active: Path, history: Path) -> tuple[str, Path | None]:
    source = source.resolve()
    active = active.resolve()
    validate_calibration(source)
    if source == active:
        return record_active(active, history, source, None), None
    backup = backup_active(active, history)
    active.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=active.parent, prefix=".calibration.", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(source.read_bytes())
        handle.flush()
        os.fsync(handle.fileno())
    try:
        validate_calibration(temporary)
        os.replace(temporary, active)
    finally:
        temporary.unlink(missing_ok=True)
    return record_active(active, history, source, backup), backup


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", help="要启用的校准JSON；省略时只能配合 --backup-current")
    parser.add_argument("--active", type=Path, default=DEFAULT_ACTIVE)
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--backup-current", action="store_true", help="只备份当前生效文件，不切换")
    args = parser.parse_args()
    if args.backup_current:
        if args.source is not None:
            parser.error("--backup-current 不能同时提供 source")
        backup = backup_active(args.active, args.history)
        print(f"CALIBRATION_BACKUP: {backup or 'none'}")
        return 0
    if args.source is None:
        parser.error("必须提供要启用的校准文件")
    digest, backup = activate(args.source, args.active, args.history)
    print(f"CALIBRATION_ACTIVE: {args.active.resolve()}")
    print(f"CALIBRATION_SHA256: {digest}")
    if backup:
        print(f"PREVIOUS_CALIBRATION_BACKUP: {backup}")
    print("重新启动遥操作、数采遥操作或推理进程后，新校准才会被加载。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
