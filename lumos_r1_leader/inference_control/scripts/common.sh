#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MODULE_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
PROJECT_ROOT=$(cd "$MODULE_ROOT/.." && pwd)
source "$PROJECT_ROOT/scripts/sdk_runtime.sh"
ensure_lumos_sdk_runtime "$PROJECT_ROOT"
PYTHON_BIN=${LUMOS_INFERENCE_PYTHON:-$PROJECT_ROOT/.venvs/lerobot-v3/bin/python}

[ -x "$PYTHON_BIN" ] || { echo "缺少X5运行环境；请先执行 bash scripts/setup.sh all。" >&2; exit 2; }

export LUMOS_X5_ROOT="$PROJECT_ROOT"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$MODULE_ROOT:$MODULE_ROOT/runtime:$PROJECT_ROOT/teleoperation/vendor/native:$PROJECT_ROOT/teleoperation/vendor:$PROJECT_ROOT/teleoperation/upstream${PYTHONPATH:+:$PYTHONPATH}"
CALIBRATION_FILE="$PROJECT_ROOT/teleoperation/config/calibration.json"

resolve_can_interface() {
    if [ -n "${LUMOS_CAN:-}" ]; then
        [ -e "/sys/class/net/$LUMOS_CAN" ] || { echo "指定的CAN接口不存在：$LUMOS_CAN" >&2; return 2; }
        printf '%s\n' "$LUMOS_CAN"
        return
    fi
    local calibrated
    calibrated=$("$PYTHON_BIN" - "$CALIBRATION_FILE" <<'PY'
import json, sys
from pathlib import Path
value = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8')).get('can_interface')
if not isinstance(value, str) or not value:
    raise SystemExit('校准文件缺少有效的 can_interface')
print(value)
PY
)
    if [ -e "/sys/class/net/$calibrated" ]; then printf '%s\n' "$calibrated"; return; fi
    local interfaces=() path
    for path in /sys/class/net/can*; do [ -e "$path" ] && interfaces+=("$(basename -- "$path")"); done
    [ "${#interfaces[@]}" -eq 1 ] || { echo "无法唯一确定CAN接口；请设置 LUMOS_CAN。" >&2; return 2; }
    printf '%s\n' "${interfaces[0]}"
}
