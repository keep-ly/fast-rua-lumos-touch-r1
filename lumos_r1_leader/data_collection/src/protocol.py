"""Local-only sample protocol shared by the robot bridge and dataset writer."""

from __future__ import annotations

import json
import math
import uuid
import hashlib
import sys
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = 1
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 58080
VECTOR_SIZE = 7
MAX_PACKET_BYTES = 16384

def sdk_result(value):
    """Serialize the observed Python return value without inferring SDK success."""
    if value is None or isinstance(value, (bool, str, int)):
        return value if not isinstance(value, str) else value[:1024]
    if isinstance(value, float):
        return value if math.isfinite(value) else {'nonfinite': str(value)}
    return {'type': type(value).__name__, 'representation': repr(value)[:1024]}

def sdk_identity(arm_class):
    identities = {}
    for name in (arm_class.__module__, 'startouch'):
        module = sys.modules.get(name)
        filename = getattr(module, '__file__', None)
        path = Path(filename) if filename else None
        identities[name] = dict(version=getattr(module, '__version__', 'unknown'),
                                path=filename, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
                                if path and path.is_file() else None)
    return identities

def clock_identity() -> dict:
    boot = Path('/proc/sys/kernel/random/boot_id')
    return {"clock": "CLOCK_MONOTONIC", "boot_id": boot.read_text().strip() if boot.exists() else None,
            "stream_id": str(uuid.uuid4())}
JOINT_NAMES = [f"joint_{index}.position" for index in range(1, 7)]
STATE_NAMES = [*JOINT_NAMES, "gripper.position"]


def _finite_vector(value: Any, field: str) -> list[float]:
    if not isinstance(value, list) or len(value) != VECTOR_SIZE:
        raise ValueError(f"{field} must contain exactly {VECTOR_SIZE} values")
    converted = [float(item) for item in value]
    if not all(math.isfinite(item) for item in converted):
        raise ValueError(f"{field} contains a non-finite value")
    return converted


def make_packet(sequence: int, monotonic_ns: int, action: list[float], observation: list[float], timing: dict | None = None) -> dict:
    """Build and validate one sample packet.

    Joint values are radians. The final element is normalized gripper position
    in the closed=0, open=1 convention.
    """

    packet = {
        "protocol_version": PROTOCOL_VERSION,
        "sequence": int(sequence),
        "monotonic_ns": int(monotonic_ns),
        "action": _finite_vector(action, "action"),
        "observation": _finite_vector(observation, "observation"),
    }
    if packet["sequence"] < 0 or packet["monotonic_ns"] <= 0:
        raise ValueError("sequence and monotonic_ns must be positive")
    if timing is not None:
        packet['timing'] = timing
    return packet


def encode_packet(packet: dict) -> bytes:
    validated = decode_packet(json.dumps(packet, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    return json.dumps(validated, separators=(",", ":")).encode("utf-8")


def decode_packet(payload: bytes) -> dict:
    if len(payload) > MAX_PACKET_BYTES:
        raise ValueError("sample packet is unexpectedly large")
    raw = json.loads(payload.decode("utf-8"))
    if raw.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError(f"unsupported protocol version: {raw.get('protocol_version')!r}")
    return make_packet(
        sequence=raw["sequence"],
        monotonic_ns=raw["monotonic_ns"],
        action=raw["action"],
        observation=raw["observation"],
        timing=raw.get('timing'),
    )

