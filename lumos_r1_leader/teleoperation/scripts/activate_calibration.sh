#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

if [ "$#" -ne 1 ]; then
    echo "用法：bash teleoperation/scripts/activate_calibration.sh /绝对路径/calibration.json" >&2
    exit 2
fi

"$PYTHON_BIN" -B "$SCRIPT_DIR/activate_calibration.py" "$1"
bash "$SCRIPT_DIR/doctor.sh"
