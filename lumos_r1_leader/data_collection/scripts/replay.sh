#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

if [ ! -x "$RECORD_PYTHON" ]; then
    echo "数采环境不存在，请先执行：bash scripts/setup.sh all" >&2
    exit 2
fi

mkdir -p "$PROJECT_ROOT/var"
exec 9>"$PROJECT_ROOT/var/control.lock"
if ! flock -n 9; then
    echo "已有遥操作、数采遥操作、回放或推理进程占用机械臂控制入口。" >&2
    exit 1
fi

export PYTHONPATH="$PROJECT_ROOT/inference_control:$PROJECT_ROOT/inference_control/runtime:$PROJECT_ROOT/data_collection/replay${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$PROJECT_ROOT/teleoperation/vendor/native:$PROJECT_ROOT/teleoperation/vendor/compat/focal-arm64/usr/lib:$PROJECT_ROOT/teleoperation/vendor/compat/focal-arm64/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$PROJECT_ROOT/teleoperation/vendor/startouch_sdk"
exec "$RECORD_PYTHON" -B "$PROJECT_ROOT/data_collection/replay/replay_episode.py" "$@"
