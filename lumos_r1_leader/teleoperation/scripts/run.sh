#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

if [ ! -t 0 ] || [ ! -t 1 ]; then
    echo "请在交互式SSH终端中前台启动遥操作。" >&2
    exit 2
fi

mkdir -p "$PROJECT_ROOT/var"
exec 9>"$PROJECT_ROOT/var/control.lock"
if ! flock -n 9; then
    echo "已有遥操作、数采遥操作或推理进程占用机械臂控制入口。" >&2
    exit 1
fi

run_dir="$PROJECT_ROOT/var/teleoperation/run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run_dir"
CAN_INTERFACE=$(resolve_can_interface)
LEADER_PORT=$(resolve_leader_port)
RUNTIME_CALIBRATION="$run_dir/calibration.json"
prepare_runtime_calibration "$RUNTIME_CALIBRATION" "$LEADER_PORT" "$CAN_INTERFACE"

echo "当前状态：准备连接主臂串口和Lumos CAN；连接后会使能从臂。"
echo "CAN：$CAN_INTERFACE"
echo "主臂：$LEADER_PORT -> $(readlink -f -- "$LEADER_PORT")"
echo "Ctrl+C将进入官方清理路径并可能失能，请先确保机械臂可靠支撑。"
echo "运行记录：$run_dir"

cd "$MODULE_ROOT/vendor/startouch_sdk"
exec "$PYTHON_BIN" -u "$MODULE_ROOT/product_entry.py" \
    --execute \
    --gripper \
    --can "$CAN_INTERFACE" \
    --leader-port "$LEADER_PORT" \
    --calibration-file "$RUNTIME_CALIBRATION" \
    --sdk-root "$MODULE_ROOT/vendor/startouch_sdk" \
    --diagnostics-file "$run_dir/diagnostics.csv" \
    "$@"
