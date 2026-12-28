#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

interface=${1:-$(resolve_can_interface)}
if [ ! -e "/sys/class/net/$interface" ]; then
    echo "CAN接口不存在：$interface" >&2
    exit 2
fi
if ! command -v candump >/dev/null 2>&1 || ! command -v cansend >/dev/null 2>&1; then
    echo "缺少can-utils；请先执行项目环境安装脚本。" >&2
    exit 2
fi
if ! ip -details link show "$interface" | grep -qE '<[^>]*UP[^>]*>'; then
    echo "CAN接口尚未启动：$interface；请先执行 bash teleoperation/scripts/can_up.sh $interface" >&2
    exit 2
fi

capture=$(mktemp "${TMPDIR:-/tmp}/lumos-can-check.XXXXXX")
cleanup() {
    rm -f -- "$capture"
}
trap cleanup EXIT

echo "只读查询：$interface -> 从臂1号电机序列号（不使能、不运动、不写参数）"
timeout 2 candump -L -n 1 "$interface,011:7FF" >"$capture" &
dump_pid=$!
sleep 0.2

# SDK协议：CAN ID 0x7FF，电机ID 1，0x33=读参数，RID 0x0F=序列号。
cansend "$interface" 7FF#0100330F

set +e
wait "$dump_pid"
dump_status=$?
set -e

if [ -s "$capture" ]; then
    response=$(head -n 1 "$capture")
    echo "从臂CAN应答：$response"
    echo "FOLLOWER_CAN_READY: $interface"
    exit 0
fi

echo "未收到从臂1号电机应答。接口已启动不等于物理总线通信成功。" >&2
echo "请核对CAN_H、CAN_L、GND、两端终端电阻、从臂供电和1 Mbps波特率。" >&2
ip -details -statistics link show "$interface" >&2
if [ "$dump_status" -ne 0 ] && [ "$dump_status" -ne 124 ]; then
    echo "candump退出状态：$dump_status" >&2
fi
exit 1
