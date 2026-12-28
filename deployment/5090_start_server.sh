#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
FAST_RUA_ROOT=${FAST_RUA_ROOT:-$ROOT/Fast-RUA-main}

if [[ ! -f "$FAST_RUA_ROOT/examples/eval/start_eval_server.sh" ]]; then
  echo "Fast-RUA checkout not found at $FAST_RUA_ROOT" >&2
  exit 2
fi

: "${MODEL_PATH:?Set MODEL_PATH to the Fast-RUA checkpoint directory}"
: "${SAM3_CHECKPOINT_PATH:?Set SAM3_CHECKPOINT_PATH to the SAM3 checkpoint}"

export SPEC_METHOD=${SPEC_METHOD:-none}
export SERVED_NAME=${SERVED_NAME:-fast-rua-lumos}
export VLLM_GPUS=${VLLM_GPUS:-0}
export SAM3_GPU=${SAM3_GPU:-0}
export VLLM_PORT=${VLLM_PORT:-18080}
export GW_PORT=${GW_PORT:-48710}
export SAM3_PORT=${SAM3_PORT:-18300}
export GW_HOST=${GW_HOST:-0.0.0.0}

cd "$FAST_RUA_ROOT"
exec bash examples/eval/start_eval_server.sh
