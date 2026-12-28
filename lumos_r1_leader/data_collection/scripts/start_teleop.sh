#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

if [ ! -t 0 ] || [ ! -t 1 ]; then
    echo "请在交互式 SSH 终端中前台启动数采遥操作。" >&2
    exit 2
fi

CAN_INTERFACE=$(resolve_can_interface)
LEADER_PORT=$(resolve_leader_port)
run_dir="$PROJECT_ROOT/var/data_collection/teleop_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run_dir"
RUNTIME_CALIBRATION="$run_dir/calibration.json"
prepare_runtime_calibration "$RUNTIME_CALIBRATION" "$LEADER_PORT" "$CAN_INTERFACE"
console_log="$run_dir/console.log"
lifecycle_log="$run_dir/lifecycle.log"

mkdir -p "$PROJECT_ROOT/var"
exec 9>"$PROJECT_ROOT/var/control.lock"
if ! flock -n 9; then
    echo "已有遥操作、数采遥操作或推理进程占用机械臂控制入口。" >&2
    exit 1
fi

exec > >(tee -a "$console_log") 2>&1
printf 'started_at=%s shell_pid=%s\n' "$(date -Is)" "$$" >> "$lifecycle_log"

TELEOP_NICE=${LUMOS_TELEOP_NICE:--5}
TELEOP_CPUSET=${LUMOS_TELEOP_CPUSET:-}
if [ "$(id -u)" -ne 0 ] && [ "$TELEOP_NICE" -lt 0 ]; then
    TELEOP_NICE=0
fi
if [ -n "$TELEOP_CPUSET" ]; then
    if ! command -v taskset >/dev/null 2>&1; then
        echo "已请求遥操作CPU隔离，但系统没有taskset。" >&2
        exit 2
    fi
    case "$TELEOP_CPUSET" in
        *[!0-9,-]*|,*) echo "LUMOS_TELEOP_CPUSET格式无效，例如应为0-3。" >&2; exit 2 ;;
    esac
fi

echo "当前状态：启动带被动遥测的官方遥操作；机械臂控制仍由已验收上游执行。"
echo "主臂串口：$LEADER_PORT；从臂CAN：$CAN_INTERFACE；遥测：30 Hz；记录：$run_dir"
echo "调度优先级：nice=$TELEOP_NICE；CPU集合：${TELEOP_CPUSET:-系统调度}；完整终端日志：$console_log"
echo "保持本终端运行，在第二个终端启动数据记录器。"
echo "结束前支撑机械臂，再按 Ctrl+C 进入官方清理路径。"

export PYTHONPATH="$PROJECT_ROOT/teleoperation/vendor/native:$PROJECT_ROOT/teleoperation/vendor:$PROJECT_ROOT/teleoperation/upstream:$MODULE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$PROJECT_ROOT/teleoperation/vendor/native:$PROJECT_ROOT/teleoperation/vendor/compat/focal-arm64/usr/lib:$PROJECT_ROOT/teleoperation/vendor/compat/focal-arm64/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

cd "$PROJECT_ROOT/teleoperation/vendor/startouch_sdk"
set +e
teleop_command=(nice -n "$TELEOP_NICE" "$TELEOP_PYTHON" -u "$MODULE_ROOT/src/official_teleop_recording.py")
if [ -n "$TELEOP_CPUSET" ]; then
    teleop_command=(taskset -c "$TELEOP_CPUSET" "${teleop_command[@]}")
fi
"${teleop_command[@]}" \
    --execute \
    --gripper \
    --can "$CAN_INTERFACE" \
    --leader-port "$LEADER_PORT" \
    --calibration-file "$RUNTIME_CALIBRATION" \
    --official-entry "$PROJECT_ROOT/teleoperation/upstream/stararm102_lumos_teleop.py" \
    --sdk-root "$PROJECT_ROOT/teleoperation/vendor/startouch_sdk" \
    --publish-rate 30 \
    --startup-pose-tolerance-rad 0.30 \
    --diagnostics-file "$run_dir/control_diagnostics.csv" \
    "$@"
status=$?
set -e

printf 'ended_at=%s exit_status=%s\n' "$(date -Is)" "$status" >> "$lifecycle_log"
if [ "$status" -eq 0 ]; then
    echo "遥操作进程已正常结束，退出状态：0；记录：$run_dir"
else
    echo "遥操作进程异常结束，退出状态：$status；请检查：$console_log" >&2
fi
exit "$status"

