#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

if [ ! -x "$RECORD_PYTHON" ]; then
    echo "数采环境不存在，请先执行：bash data_collection/scripts/setup.sh" >&2
    exit 2
fi

cd "$MODULE_ROOT/src"
exec "$RECORD_PYTHON" -B camera_check.py --fps 30 "$@"

