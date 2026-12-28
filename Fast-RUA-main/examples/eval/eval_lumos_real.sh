#!/usr/bin/env bash
# Evaluate / deploy Fast-RUA on a physical Lumos R1 (StarTouch 6-DOF + 8 cm parallel gripper)
# with an Intel RealSense D435i global RGB-D camera and a gripper-mounted D405 wrist RGB-D camera
# (legacy RGB-only USB wrist with wrist depth = global depth is still supported by config).
#
# By default this runs a READ-ONLY hardware & camera check (no arm motion, no model key).
# Set ALLOW_MOTION=1 explicitly for live execution (press 'q' or Ctrl+C at any time; the hardware
# E-stop remains the immediate stop because StarTouch move_p is a blocking call).
#
# 1) Read-only hardware/camera check (no model server needed):
#   ROBOT_CONFIG=harness/config/lumos.local.json bash examples/eval/eval_lumos_real.sh
#   -> saves RGB/depth/overlay pictures with the projected TCP under <ROOT>/runs/hwcheck/
#      (use --cameras-only if the arm/CAN is not available yet, --no-sam3 to skip SAM3).
#
# 2) Mode B - Split client/server (recommended on AGX; 5090 runs vLLM + SAM3 + gateway):
#   On AGX, with an SSH tunnel to the 5090 (ports 48710 and 18300):
#   ALLOW_MOTION=1 \
#   API_BASE=http://127.0.0.1:48710/v1 SAM3_URL=http://127.0.0.1:18300 \
#   TASK="Pick up the red cube and place it in the bowl." \
#   bash examples/eval/eval_lumos_real.sh
#
# 3) Mode A - Same-machine one-click live execution (auto-starts SAM3 + vLLM + gateway):
#   ALLOW_MOTION=1 MODEL_PATH=./checkpoints/Fast-RUA-4B-SFT SPEC_METHOD=none \
#   SAM3_CHECKPOINT_PATH=/path/to/sam3.pt TASK="..." \
#   bash examples/eval/eval_lumos_real.sh
#
# Environment:
#   RUA_HARNESS_PYTHON   harness Python (default: /home/lumos/fast-rua-venv/bin/python if present, else python3)
#   LUMOS_VENDOR         StarTouch vendor tree (default /home/lumos/lumos_vendor_tcp, the copy patched
#                        with tool.xyz=[0.17334,0,0] so the SDK EE pose is the TCP; falls back to
#                        /home/lumos/lumos_r1_leader/teleoperation/vendor if the patched copy is absent)
#   LUMOS_CAN            SocketCAN interface override (default: robot config can_interface, can2 on AGX)
#   ROBOT_CONFIG         default harness/config/lumos.local.json
#   SETTINGS_CONFIG      default harness/config/lumos.settings.local.json
#   RESULTS_DIR          default <repo>/runs (hwcheck -> $RESULTS_DIR/hwcheck, episodes -> $RESULTS_DIR/<name>-<time>)
#   ALLOW_MOTION=1       enable live motion (also needs calibration_review.status=validated_rough|validated)
#   TASK                 natural-language instruction (required for live runs)
#   LUMOS_CHECK_TEXT     object words for the optional SAM3 check (default: "object")
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)
HARNESS=$ROOT/harness
# shellcheck source=_common.sh
source "$ROOT/examples/eval/_common.sh"
load_harness_env

if [[ -n "${RUA_HARNESS_PYTHON:-}" ]]; then
  PYTHON=$RUA_HARNESS_PYTHON
elif [[ -x /home/lumos/fast-rua-venv/bin/python ]]; then
  PYTHON=/home/lumos/fast-rua-venv/bin/python
elif [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON=$PYTHON_BIN
else
  PYTHON=python3
fi

ROBOT_CONFIG=${ROBOT_CONFIG:-$HARNESS/config/lumos.local.json}
SETTINGS_CONFIG=${SETTINGS_CONFIG:-$HARNESS/config/lumos.settings.local.json}
RESULTS_DIR=${RESULTS_DIR:-$ROOT/runs}
OUT_DIR=${OUT_DIR:-$ROOT/runs/eval_lumos_real}
ALLOW_MOTION=${ALLOW_MOTION:-0}
TASK=${TASK:-}
if [[ -z "${LUMOS_VENDOR:-}" && -d "$ROOT/../startouch_sdk-ready" ]]; then
  LUMOS_VENDOR="$ROOT/../startouch_sdk-ready"
else
  LUMOS_VENDOR=${LUMOS_VENDOR:-/home/lumos/lumos_vendor_tcp}
fi
if [[ ! -d "$LUMOS_VENDOR" && "$LUMOS_VENDOR" == "/home/lumos/lumos_vendor_tcp" \
      && -d /home/lumos/lumos_r1_leader/teleoperation/vendor ]]; then
  echo "[eval_lumos_real] Warning: $LUMOS_VENDOR not found; falling back to the product vendor tree" >&2
  echo "  /home/lumos/lumos_r1_leader/teleoperation/vendor (its robot_kinematics.yaml still has tool.xyz=[0,0,0]," >&2
  echo "  so the SDK EE pose is the FLANGE, not the TCP; --check will warn)." >&2
  LUMOS_VENDOR=/home/lumos/lumos_r1_leader/teleoperation/vendor
fi

# --- StarTouch vendor SDK runtime ------------------------------------------------------------------
# The field vendor tree uses native/ and compat/.  The standalone SDK bundled in this repository
# uses interface_py/ and src/.  Support both layouts so a fresh clone can run without copying a
# machine-specific vendor directory first.
if [[ -d "$LUMOS_VENDOR/interface_py" && -d "$LUMOS_VENDOR/src" ]]; then
  export LD_LIBRARY_PATH="$LUMOS_VENDOR/src${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PYTHONPATH="$HARNESS/src:$LUMOS_VENDOR/interface_py:$LUMOS_VENDOR${PYTHONPATH:+:$PYTHONPATH}"
elif [[ -d "$LUMOS_VENDOR" ]]; then
  _compat="$LUMOS_VENDOR/compat/focal-arm64/usr/lib"
  _compat_arch="$_compat/aarch64-linux-gnu"
  for _pair in \
    "liborocos-kdl.so.1.4:liborocos-kdl.so.1.4.0:$_compat" \
    "libtinyxml2.so.6:libtinyxml2.so.6.2.0:$_compat_arch" \
    "libyaml-cpp.so.0.6:libyaml-cpp.so.0.6.2:$_compat_arch"; do
    IFS=: read -r _link _target _dir <<< "$_pair"
    if [[ -f "$_dir/$_target" && ! -e "$_dir/$_link" ]]; then
      ln -sfn "$_target" "$_dir/$_link" 2>/dev/null || \
        echo "[eval_lumos_real] Warning: could not create compat symlink $_dir/$_link -> $_target" >&2
    fi
  done
  export LD_LIBRARY_PATH="$LUMOS_VENDOR/native:$_compat:$_compat_arch${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export PYTHONPATH="$HARNESS/src:$LUMOS_VENDOR/native:$LUMOS_VENDOR${PYTHONPATH:+:$PYTHONPATH}"
else
  export PYTHONPATH="$HARNESS/src${PYTHONPATH:+:$PYTHONPATH}"
  echo "[eval_lumos_real] Warning: LUMOS_VENDOR not found at $LUMOS_VENDOR; the StarTouch SDK must already be" >&2
  echo "  importable (set LUMOS_VENDOR or PYTHONPATH/LD_LIBRARY_PATH). Camera-only --check still works." >&2
fi
if [[ -n "${LUMOS_CAN:-}" ]]; then
  export LUMOS_CAN
fi

export OPENAI_API_KEY=${OPENAI_API_KEY:-dummy}
export NO_PROXY=${NO_PROXY:-*}
export no_proxy=${no_proxy:-*}
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy

if [[ ! -f "$ROBOT_CONFIG" ]]; then
  echo "Missing robot config: $ROBOT_CONFIG" >&2
  echo "Copy $HARNESS/config/lumos.example.json -> $HARNESS/config/lumos.local.json and fill in calibration first." >&2
  exit 2
fi

if [[ "$ALLOW_MOTION" != "1" ]]; then
  echo "[eval_lumos_real] Running READ-ONLY hardware/camera check (set ALLOW_MOTION=1 for live robot motion)."
  CHECK_ARGS=(--check --robot-config "$ROBOT_CONFIG" --results "$RESULTS_DIR")
  if [[ -f "$SETTINGS_CONFIG" ]]; then
    CHECK_ARGS+=(--config "$SETTINGS_CONFIG")
  fi
  exec "$PYTHON" -u -m rua_harness.real.lumos "${CHECK_ARGS[@]}" "$@"
fi

if [[ ! -f "$SETTINGS_CONFIG" ]]; then
  SETTINGS_CONFIG=$HARNESS/config/lumos.settings.example.json
fi
: "${TASK:?Set TASK to the natural-language instruction for the physical Lumos R1}"

# Default real-robot serving: Fast-RUA-4B-SFT with SPEC_METHOD=none (single GPU), mild sampling.
VLLM_GPUS=${VLLM_GPUS:-0}
SPEC_METHOD=${SPEC_METHOD:-none}
TEMPERATURE=${TEMPERATURE:-0.35}
TOP_P=${TOP_P:-0.9}
start_eval_backend_if_needed

export RUA_HARNESS_API_BASE="$API_BASE"
export RUA_HARNESS_MODEL="$MODEL"
export RUA_HARNESS_SAM3_URL="$SAM3_URL"

CMD=(
  "$PYTHON" -u -m rua_harness.real.lumos
  --robot-config "$ROBOT_CONFIG"
  --config "$SETTINGS_CONFIG"
  --results "$RESULTS_DIR"
  --task "$TASK"
  --allow-motion
  --manual-stop
)

"${CMD[@]}" "$@"
