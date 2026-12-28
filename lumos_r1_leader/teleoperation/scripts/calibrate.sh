#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"
CAN_INTERFACE=$(resolve_can_interface)
LEADER_PORT=$(resolve_leader_port)
CALIBRATION_ACTION=${LUMOS_CALIBRATION_ACTION:-prompt}

case "$CALIBRATION_ACTION" in
    prompt|apply|keep) ;;
    *)
        echo "LUMOS_CALIBRATION_ACTION 必须是 prompt、apply 或 keep。" >&2
        exit 2
        ;;
esac

CANDIDATE_DIR="$PROJECT_ROOT/var/calibration/candidates"
mkdir -p "$CANDIDATE_DIR"
CANDIDATE_FILE="$CANDIDATE_DIR/calibration_$(date +%Y%m%d_%H%M%S).json"

cleanup_incomplete_candidate() {
    local status=$?
    if [ "$status" -ne 0 ] && [ -e "$CANDIDATE_FILE" ]; then
        rm -f -- "$CANDIDATE_FILE"
        echo "校准未完整完成，已删除不完整候选文件：$CANDIDATE_FILE" >&2
    fi
    return "$status"
}
trap cleanup_incomplete_candidate EXIT

echo "校准会更新产品内参考姿态。请摆好两臂、支撑从臂并覆盖主臂实际使用范围。"
echo "CAN：$CAN_INTERFACE"
echo "主臂：$LEADER_PORT -> $(readlink -f -- "$LEADER_PORT")"
echo "当前生效文件：$CALIBRATION_FILE"
echo "本次结果先保存为候选文件：$CANDIDATE_FILE"
echo "校准完成后可选择是否将候选文件设为遥操作、数采和推理使用的生效校准。"
echo "如不准备更新，请立即按Ctrl+C退出。"

"$PYTHON_BIN" -B "$MODULE_ROOT/scripts/activate_calibration.py" --backup-current

cd "$MODULE_ROOT/vendor/startouch_sdk"
"$PYTHON_BIN" -u "$MODULE_ROOT/product_entry.py" \
    --calibrate \
    --gripper \
    --can "$CAN_INTERFACE" \
    --leader-port "$LEADER_PORT" \
    --calibration-file "$CANDIDATE_FILE" \
    --sdk-root "$MODULE_ROOT/vendor/startouch_sdk" \
    "$@"

# product_entry 已完整写出并校验候选文件；从这里开始允许它保留供人工选择。
trap - EXIT

if [ "$CALIBRATION_ACTION" = prompt ]; then
    printf '是否将本次候选校准应用为生效校准？输入 y 应用，输入 n 保留当前：'
    read -r decision
    case "$decision" in
        y|Y|yes|YES) CALIBRATION_ACTION=apply ;;
        n|N|no|NO|'') CALIBRATION_ACTION=keep ;;
        *) echo "输入无效，按保留当前校准处理。"; CALIBRATION_ACTION=keep ;;
    esac
fi

if [ "$CALIBRATION_ACTION" = apply ]; then
    "$PYTHON_BIN" -B "$MODULE_ROOT/scripts/activate_calibration.py" "$CANDIDATE_FILE"
    echo "现场校准已应用；重新启动遥操作、数采遥操作或推理后才会加载新校准。"
else
    echo "已保留当前生效校准；本次候选文件仍保存在：$CANDIDATE_FILE"
    echo "如确认无误，可稍后执行：bash teleoperation/scripts/activate_calibration.sh $CANDIDATE_FILE"
fi
