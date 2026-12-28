#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

port=$(resolve_leader_port)
echo "MAIN_ARM_READY: $port -> $(readlink -f -- "$port")"
echo "已通过只读ping确认ID 0～7；未发送运动、扭矩或零点指令。"

