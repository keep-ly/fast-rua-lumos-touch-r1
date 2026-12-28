#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
PYPI_INDEX_URL=${LUMOS_PYPI_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
MODE=${1:-all}
MIN_FREE_GIB=8

case "$MODE" in
    all|runtime)
        case "$(uname -m)" in
            aarch64|arm64) ;;
            *) echo "模式 $MODE 用于 X5 aarch64。" >&2; exit 2 ;;
        esac
        ;;
    *) echo "用法：bash scripts/setup.sh [all|runtime]" >&2; exit 2 ;;
esac

python3 - "$MIN_FREE_GIB" <<'PY'
import shutil
import sys

if sys.version_info[:2] != (3, 10):
    raise SystemExit(f"需要 Python 3.10，当前为 {sys.version.split()[0]}")
minimum = float(sys.argv[1])
free_gib = shutil.disk_usage(".").free / (1024 ** 3)
if free_gib < minimum:
    raise SystemExit(f"当前文件系统可用空间不足 {minimum:g} GiB：{free_gib:.1f} GiB")
print(f"环境预检通过：Python {sys.version.split()[0]}，可用空间 {free_gib:.1f} GiB")
PY

if ! python3 -c 'import ensurepip, venv' >/dev/null 2>&1; then
    echo "缺少 Ubuntu 标准组件 python3.10-venv；现在安装该组件。"
    if [ "$(id -u)" -eq 0 ]; then
        APT=(apt-get)
    elif command -v sudo >/dev/null 2>&1; then
        APT=(sudo apt-get)
    else
        echo "安装 python3.10-venv 需要 root 或 sudo。" >&2
        exit 2
    fi
    "${APT[@]}" update
    "${APT[@]}" install -y python3.10-venv
fi

echo "Python 包镜像：$PYPI_INDEX_URL"
export LUMOS_PYPI_INDEX_URL="$PYPI_INDEX_URL"

cleanup_install_cache() {
    if [ "${LUMOS_KEEP_INSTALL_CACHE:-0}" != 1 ] && [ -x "$PROJECT_ROOT/.venvs/lerobot-v3/bin/python" ]; then
        PIP_CACHE_DIR="$PROJECT_ROOT/.cache/pip" \
            "$PROJECT_ROOT/.venvs/lerobot-v3/bin/python" -m pip cache purge >/dev/null 2>&1 || true
        echo "安装缓存已清理；设置 LUMOS_KEEP_INSTALL_CACHE=1 可保留下载缓存。"
    fi
}

bash "$PROJECT_ROOT/teleoperation/scripts/setup.sh"
bash "$PROJECT_ROOT/data_collection/scripts/setup.sh"
bash "$PROJECT_ROOT/teleoperation/scripts/doctor.sh"
bash "$PROJECT_ROOT/data_collection/scripts/doctor.sh"
bash "$PROJECT_ROOT/inference_control/scripts/doctor.sh"

(
    cd "$PROJECT_ROOT"
    PYTHONPATH="$PROJECT_ROOT/data_collection/src" \
        "$PROJECT_ROOT/.venvs/lerobot-v3/bin/python" -B -m unittest discover -v \
        -s tests -p 'test_*package.py'
    PYTHONPATH="$PROJECT_ROOT/data_collection/src" \
        "$PROJECT_ROOT/.venvs/lerobot-v3/bin/python" -B -m unittest discover -v \
        -s data_collection/tests -p 'test_*.py'
    LUMOS_X5_ROOT="$PROJECT_ROOT" \
    PYTHONPATH="$PROJECT_ROOT/inference_control:$PROJECT_ROOT/inference_control/runtime:$PROJECT_ROOT/teleoperation/vendor/native:$PROJECT_ROOT/teleoperation/vendor:$PROJECT_ROOT/teleoperation/upstream" \
        "$PROJECT_ROOT/.venvs/lerobot-v3/bin/python" -B -m unittest discover -v \
        -s inference_control/tests -p 'test_*.py'
)

cleanup_install_cache
echo "LUMOS_X5_ENVIRONMENT_READY"

