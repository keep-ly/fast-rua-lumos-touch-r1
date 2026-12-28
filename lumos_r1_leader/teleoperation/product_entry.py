#!/usr/bin/env python3
"""Fail-closed product adapter around the verified upstream teleop entry."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path


MODULE_ROOT = Path(__file__).resolve().parent
UPSTREAM_ENTRY = MODULE_ROOT / "upstream" / "stararm102_lumos_teleop.py"
EXPECTED_SHA256 = "3f251204260bc4d426d123a656f994d3f4d22a4eaf587ab66f94661f91a94ff9"
PROJECT_JOINT_SIGNS = (-1.0, 1.0, 1.0, 1.0, 1.0, -1.0)


def load_upstream():
    digest = hashlib.sha256(UPSTREAM_ENTRY.read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(
            "遥操作上游源码身份不匹配；拒绝启动。"
            f" expected={EXPECTED_SHA256}, actual={digest}"
        )
    spec = importlib.util.spec_from_file_location("lumos_verified_teleop", UPSTREAM_ENTRY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载遥操作入口：{UPSTREAM_ENTRY}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    upstream = load_upstream()
    upstream.JOINT_SIGNS = PROJECT_JOINT_SIGNS
    return int(upstream.main())


if __name__ == "__main__":
    raise SystemExit(main())
