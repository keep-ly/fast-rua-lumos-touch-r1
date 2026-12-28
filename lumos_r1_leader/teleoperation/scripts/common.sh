#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MODULE_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
PROJECT_ROOT=$(cd "$MODULE_ROOT/.." && pwd)
source "$PROJECT_ROOT/scripts/sdk_runtime.sh"
ensure_lumos_sdk_runtime "$PROJECT_ROOT"
if [ -n "${LUMOS_X5_PYTHON:-}" ]; then
    PYTHON_BIN=$LUMOS_X5_PYTHON
elif [ -x "$PROJECT_ROOT/.venv/bin/python" ]; then
    PYTHON_BIN="$PROJECT_ROOT/.venv/bin/python"
else
    PYTHON_BIN=$(command -v python3)
fi

if [ -z "$PYTHON_BIN" ] || [ ! -x "$PYTHON_BIN" ]; then
    echo "找不到可用的Python解释器。" >&2
    exit 2
fi

export PYTHONPATH="$MODULE_ROOT/vendor/native:$MODULE_ROOT/vendor:$MODULE_ROOT/upstream${PYTHONPATH:+:$PYTHONPATH}"
export LUMOS_X5_ROOT="$PROJECT_ROOT"
export PYTHONDONTWRITEBYTECODE=1

CALIBRATION_FILE="$MODULE_ROOT/config/calibration.json"

resolve_leader_port() {
    local args=(--calibration "$CALIBRATION_FILE" --ids 0 1 2 3 4 5 6 7)
    if [ -n "${LUMOS_LEADER_PORT:-}" ]; then
        args+=(--port "$LUMOS_LEADER_PORT")
    fi
    "$PYTHON_BIN" -B "$MODULE_ROOT/scripts/resolve_leader_port.py" "${args[@]}"
}

resolve_can_interface() {
    if [ -n "${LUMOS_CAN:-}" ]; then
        if [ ! -e "/sys/class/net/$LUMOS_CAN" ]; then
            echo "指定的CAN接口不存在：$LUMOS_CAN" >&2
            return 2
        fi
        printf '%s\n' "$LUMOS_CAN"
        return
    fi
    local calibrated
    calibrated=$("$PYTHON_BIN" - "$CALIBRATION_FILE" <<'PY'
import json
from pathlib import Path
import sys

data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
interface = data.get("can_interface")
if not isinstance(interface, str) or not interface:
    raise SystemExit("校准文件缺少有效的 can_interface")
print(interface)
PY
)
    if [ -e "/sys/class/net/$calibrated" ]; then
        printf '%s\n' "$calibrated"
        return
    fi
    local interfaces=()
    local path
    for path in /sys/class/net/can*; do
        [ -e "$path" ] || continue
        interfaces+=("$(basename -- "$path")")
    done
    if [ "${#interfaces[@]}" -eq 1 ]; then
        echo "校准记录的CAN接口 $calibrated 不存在；自动使用唯一接口 ${interfaces[0]}。" >&2
        printf '%s\n' "${interfaces[0]}"
        return
    fi
    echo "无法唯一确定CAN接口；请设置 LUMOS_CAN。可用接口：${interfaces[*]:-无}" >&2
    return 2
}

prepare_runtime_calibration() {
    local destination=$1
    local leader_port=$2
    local can_interface=$3
    "$PYTHON_BIN" - "$CALIBRATION_FILE" "$destination" "$leader_port" "$can_interface" <<'PY'
import json
from pathlib import Path
import sys

source = Path(sys.argv[1])
destination = Path(sys.argv[2])
leader_port = sys.argv[3]
can_interface = sys.argv[4]
data = json.loads(source.read_text(encoding="utf-8"))
data["leader_port"] = leader_port
data["can_interface"] = can_interface
destination.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
}
