#!/usr/bin/env python3
"""Select the active Lumos calibration profile without changing calibration data."""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path


PROFILES = {
    "dsh": "harness/calibration",
    "q12": "harness/calibration/q12_20261223",
}


def main() -> int:
    ap = argparse.ArgumentParser(description="Select the active Lumos calibration profile")
    ap.add_argument("profile", choices=sorted(PROFILES))
    ap.add_argument("--config", default="harness/config/lumos.local.json")
    args = ap.parse_args()
    config = Path(args.config).expanduser().resolve()
    root = config.parents[2] if config.parent.name == "config" else Path.cwd()
    target = PROFILES[args.profile]
    cal_dir = (root / target).resolve()
    if not (cal_dir / "cameras.yaml").is_file() or not (cal_dir / "robot.yaml").is_file():
        raise SystemExit(f"calibration profile is incomplete: {cal_dir}")
    raw = json.loads(config.read_text(encoding="utf-8"))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = config.with_name(f"{config.stem}.before_{args.profile}_{stamp}{config.suffix}")
    shutil.copy2(config, backup)
    raw["calibration_dir"] = target
    raw["active_calibration_profile"] = args.profile
    config.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"active_profile={args.profile}")
    print(f"calibration_dir={target}")
    print(f"backup={backup}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
