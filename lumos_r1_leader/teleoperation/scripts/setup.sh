#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MODULE_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
PROJECT_ROOT=$(cd "$MODULE_ROOT/.." && pwd)
source "$PROJECT_ROOT/scripts/sdk_runtime.sh"

case "$(uname -m)" in
    aarch64|arm64) ;;
    *) echo "该运行环境仅支持X5 aarch64，当前架构：$(uname -m)" >&2; exit 2 ;;
esac

python3 - <<'PY'
import sys
if sys.version_info[:2] != (3, 10):
    raise SystemExit(f"需要Python 3.10，当前为{sys.version.split()[0]}")
PY

ensure_lumos_sdk_runtime "$PROJECT_ROOT"

export PYTHONPATH="$MODULE_ROOT/vendor/native:$MODULE_ROOT/vendor:$MODULE_ROOT/upstream${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

python3 - <<'PY'
import numpy
import serial
import fashionstar_uart_sdk
import startouch
import startouchclass
print(f"Python依赖检查通过：numpy={numpy.__version__}, pyserial={serial.__version__}")
PY

echo "遥操作环境已就绪：复用X5系统Python 3.10，不修改系统包。"
echo "下一步：bash $MODULE_ROOT/scripts/doctor.sh"
