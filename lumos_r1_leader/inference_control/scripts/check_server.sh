#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"
server=${S100_SERVER:?请设置S100_SERVER，例如 S100_IP:50051}
model_id=${LUMOS_MODEL_ID:-M2.2}

"$PYTHON_BIN" - "$server" "$model_id" <<'PY'
import json, sys, uuid
import grpc
from lerobot.transport import services_pb2, services_pb2_grpc
from lerobot.transport.utils import grpc_channel_options
from protocol import PROTOCOL

channel = grpc.insecure_channel(sys.argv[1], options=grpc_channel_options())
stub = services_pb2_grpc.AsyncInferenceStub(channel)
stub.Ready(services_pb2.Empty(), timeout=2)
setup = json.dumps({
    'protocol': PROTOCOL,
    'model_id': sys.argv[2],
    'session_id': uuid.uuid4().hex,
}).encode()
stub.SendPolicyInstructions(services_pb2.PolicySetup(data=setup), timeout=2)
channel.close()
print('INFERENCE_SERVER_HANDSHAKE_OK:', sys.argv[1], 'model_id=' + sys.argv[2])
PY
