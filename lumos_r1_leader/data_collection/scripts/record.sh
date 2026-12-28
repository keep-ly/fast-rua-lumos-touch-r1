#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

if [ ! -x "$RECORD_PYTHON" ]; then
    echo "数采环境不存在，请先执行：bash data_collection/scripts/setup.sh" >&2
    exit 2
fi
if [ ! -t 0 ] || [ ! -t 1 ]; then
    echo "数据采集必须在交互式 SSH 终端中运行。" >&2
    exit 2
fi

cd "$MODULE_ROOT/src"
RECORD_CPUSET=${LUMOS_RECORD_CPUSET:-}
record_command=("$RECORD_PYTHON" -B record_lerobot_v3.py)
if [ -n "$RECORD_CPUSET" ]; then
    if ! command -v taskset >/dev/null 2>&1; then
        echo "已请求记录器CPU隔离，但系统没有taskset。" >&2
        exit 2
    fi
    case "$RECORD_CPUSET" in
        *[!0-9,-]*|,*) echo "LUMOS_RECORD_CPUSET格式无效，例如应为4-7。" >&2; exit 2 ;;
    esac
    record_command=(taskset -c "$RECORD_CPUSET" "${record_command[@]}")
fi
echo "记录器CPU集合：${RECORD_CPUSET:-系统调度}"
exec "${record_command[@]}" "$@"

