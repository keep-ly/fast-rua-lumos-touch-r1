#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"
interface=${1:-$(resolve_can_interface)}
if [ "$(id -u)" -eq 0 ]; then
    run=()
else
    run=(sudo)
fi

"${run[@]}" ip link set "$interface" down 2>/dev/null || true
"${run[@]}" ip link set "$interface" type can \
    bitrate 1000000 fd off restart-ms 100 berr-reporting off
"${run[@]}" ip link set "$interface" txqueuelen 1000
"${run[@]}" ip link set "$interface" up
ip -details -statistics link show "$interface"
