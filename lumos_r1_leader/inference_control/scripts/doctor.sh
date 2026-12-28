#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

echo "=== X5远程推理控制环境检查（不使能、不运动） ==="
[ "$(uname -m)" = aarch64 ] || { echo "[FAIL] 需要aarch64" >&2; exit 1; }
[ -r "$PROJECT_ROOT/teleoperation/config/calibration.json" ] || { echo "[FAIL] 缺少最新遥操作校准" >&2; exit 1; }
[ -r "$MODULE_ROOT/config/limits.json" ] || { echo "[FAIL] 缺少从臂实测限位" >&2; exit 1; }
"$PYTHON_BIN" - <<'PY'
import cv2, google.protobuf, grpc, numpy, torch
from lerobot.transport import services_pb2, services_pb2_grpc
import startouchclass
print(f"IMPORT_OK: torch={torch.__version__} grpc={grpc.__version__} protobuf={google.protobuf.__version__} opencv={cv2.__version__}")
PY
echo "X5_INFERENCE_CONTROL_ENVIRONMENT_READY"
