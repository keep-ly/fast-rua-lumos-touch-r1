#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MODULE_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
PROJECT_ROOT=$(cd "$MODULE_ROOT/.." && pwd)
VENV="$PROJECT_ROOT/.venvs/lerobot-v3"
CACHE="$PROJECT_ROOT/.cache/pip"
INDEX_URL=${LUMOS_PYPI_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}

if [ "$(python3 -c 'import platform; print(platform.machine())')" != "aarch64" ]; then
    echo "数采环境只在当前产品的 aarch64 Ubuntu 22.04 / Python 3.10 组合上验收。" >&2
    exit 2
fi

mkdir -p "$CACHE" "$PROJECT_ROOT/.venvs"
if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV"
elif ! "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
    echo "检测到不完整的数采虚拟环境，正在重建该项目环境。"
    python3 -m venv --clear "$VENV"
fi

export PIP_CACHE_DIR="$CACHE"
PIP_ARGS=(--disable-pip-version-check --no-input --progress-bar off --quiet --index-url "$INDEX_URL")
"$VENV/bin/python" -m pip install "${PIP_ARGS[@]}" --upgrade pip
"$VENV/bin/python" -m pip install "${PIP_ARGS[@]}" -r "$PROJECT_ROOT/shared/python-requirements-lock.txt"
"$VENV/bin/python" -m pip check
echo "DATA_COLLECTION_ENV_READY: $VENV"

