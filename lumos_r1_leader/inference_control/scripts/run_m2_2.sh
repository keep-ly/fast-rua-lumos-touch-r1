#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

[ -t 0 ] && [ -t 1 ] || { echo "真机推理必须在交互式SSH终端前台运行。" >&2; exit 2; }
server=${S100_SERVER:?请设置S100_SERVER，例如 S100_IP:50051}
export LUMOS_MODEL_ID=M2.2
camera=${LUMOS_CAMERA:-/dev/video0}
jpeg_quality=${LUMOS_JPEG_QUALITY:-70}
[ -e "$camera" ] || { echo "相机不存在：$camera" >&2; exit 2; }
can_interface=$(resolve_can_interface)

exec 9>"$PROJECT_ROOT/var/control.lock"
flock -n 9 || { echo "已有遥操作、数采遥操作或推理进程占用机械臂控制入口。" >&2; exit 1; }

bash "$PROJECT_ROOT/teleoperation/scripts/can_up.sh" "$can_interface"
bash "$SCRIPT_DIR/check_server.sh"

output="$PROJECT_ROOT/var/inference/trial_M2_2_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$(dirname -- "$output")"
echo "当前状态：X5将打开相机和Lumos CAN；S100只负责M2.2 BPU推理。"
echo "S100：$server；CAN：$can_interface；相机：$camera；证据：$output"
selection=${LUMOS_SELECTION:-temporal}
execute_steps=${LUMOS_EXECUTE_STEPS:-100}
max_inflight=${LUMOS_MAX_INFLIGHT:-3}
camera_transport=${LUMOS_CAMERA_TRANSPORT:-raw-mjpeg}
echo "X5使用策略模式：selection=$selection；execute_steps=$execute_steps；max_inflight=$max_inflight；camera_transport=$camera_transport。"
echo "temporal ensemble、限位、限速和本地控制下发机制保持不变。"
echo "即将使能并控制机械臂；确认现场和归位路径安全后继续。"

cd "$PROJECT_ROOT/teleoperation/vendor/startouch_sdk"
args=(
    --execute --interactive --confirm BPU_MOVE_UNLIMITED_RETURN
    --selection "$selection" --execute-steps "$execute_steps" --ensemble-coefficient 0.01
    --max-inflight "$max_inflight"
    --camera-transport "$camera_transport"
    --trajectory-filter none
    --server "$server" --network-timeout 1.0
    --jpeg-quality "$jpeg_quality"
    --model-id M2.2
    --can "$can_interface" --camera "$camera"
    --output "$output"
)
if [ "$camera_transport" = opencv ]; then
    args+=(--save-input-images)
fi
exec "$PYTHON_BIN" -B "$MODULE_ROOT/runtime/control_runtime.py" "${args[@]}"
