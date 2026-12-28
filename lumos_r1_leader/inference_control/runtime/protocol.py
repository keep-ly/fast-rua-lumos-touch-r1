"""Validated NumPy wire format carried by LeRobot's official gRPC service."""

from __future__ import annotations

import io
import time

import numpy as np


PROTOCOL = "lumos-m2.2-grpc-v1"
IMAGE_SHAPE = (1, 3, 480, 640)
STATE_SHAPE = (7,)
ACTION_SHAPE = (100, 7)
MAX_JPEG_BYTES = 2 * 1024 * 1024


def _scalar_text(value: np.ndarray, name: str) -> str:
    if value.shape != ():
        raise ValueError(f"{name} must be a scalar")
    return str(value.item())


def _scalar_int(value: np.ndarray, name: str) -> int:
    if value.shape != ():
        raise ValueError(f"{name} must be a scalar")
    result = int(value.item())
    if result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _save(**arrays: np.ndarray) -> bytes:
    stream = io.BytesIO()
    np.savez(stream, **arrays)
    return stream.getvalue()


def _load(payload: bytes, *, max_bytes: int) -> dict[str, np.ndarray]:
    if not payload or len(payload) > max_bytes:
        raise ValueError("wire payload size is invalid")
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def encode_observation(request_id: int, state: np.ndarray, jpeg: bytes,
                       capture_monotonic_ns: int) -> bytes:
    state = np.asarray(state, dtype=np.float32)
    if state.shape != STATE_SHAPE or not np.isfinite(state).all():
        raise ValueError("state must be finite [7]")
    if not jpeg or len(jpeg) > MAX_JPEG_BYTES:
        raise ValueError("JPEG size is invalid")
    if capture_monotonic_ns < 0:
        raise ValueError("capture timestamp is invalid")
    return _save(
        protocol=np.asarray(PROTOCOL),
        request_id=np.asarray(request_id, dtype=np.int64),
        capture_monotonic_ns=np.asarray(capture_monotonic_ns, dtype=np.int64),
        client_send_monotonic_ns=np.asarray(time.monotonic_ns(), dtype=np.int64),
        state=state,
        image_jpeg=np.frombuffer(jpeg, dtype=np.uint8),
    )


def decode_observation(payload: bytes) -> dict:
    item = _load(payload, max_bytes=MAX_JPEG_BYTES + 64 * 1024)
    required = {"protocol", "request_id", "capture_monotonic_ns",
                "client_send_monotonic_ns", "state", "image_jpeg"}
    if set(item) != required or _scalar_text(item["protocol"], "protocol") != PROTOCOL:
        raise ValueError("unsupported observation protocol")
    state = np.asarray(item["state"], dtype=np.float32)
    jpeg = np.asarray(item["image_jpeg"], dtype=np.uint8)
    if state.shape != STATE_SHAPE or not np.isfinite(state).all():
        raise ValueError("invalid observation state")
    if jpeg.ndim != 1 or not 0 < jpeg.size <= MAX_JPEG_BYTES:
        raise ValueError("invalid observation JPEG")
    return {
        "request_id": _scalar_int(item["request_id"], "request_id"),
        "capture_monotonic_ns": _scalar_int(item["capture_monotonic_ns"], "capture_monotonic_ns"),
        "client_send_monotonic_ns": _scalar_int(item["client_send_monotonic_ns"], "client_send_monotonic_ns"),
        "state": state,
        "jpeg": jpeg.tobytes(),
    }


def encode_actions(request_id: int, actions: np.ndarray, inference_ms: float) -> bytes:
    actions = np.asarray(actions, dtype=np.float32)
    if actions.shape != ACTION_SHAPE or not np.isfinite(actions).all():
        raise ValueError("actions must be finite [100,7]")
    if not np.isfinite(inference_ms) or inference_ms < 0:
        raise ValueError("inference_ms is invalid")
    return _save(
        protocol=np.asarray(PROTOCOL),
        request_id=np.asarray(request_id, dtype=np.int64),
        server_send_monotonic_ns=np.asarray(time.monotonic_ns(), dtype=np.int64),
        inference_ms=np.asarray(inference_ms, dtype=np.float64),
        actions=actions,
    )


def decode_actions(payload: bytes, expected_request_id: int | None = None) -> dict:
    item = _load(payload, max_bytes=128 * 1024)
    required = {"protocol", "request_id", "server_send_monotonic_ns", "inference_ms", "actions"}
    if set(item) != required or _scalar_text(item["protocol"], "protocol") != PROTOCOL:
        raise ValueError("unsupported action protocol")
    request_id = _scalar_int(item["request_id"], "request_id")
    if expected_request_id is not None and request_id != expected_request_id:
        raise ValueError(f"action request mismatch: expected {expected_request_id}, got {request_id}")
    actions = np.asarray(item["actions"], dtype=np.float32)
    inference_ms = float(np.asarray(item["inference_ms"]).item())
    if actions.shape != ACTION_SHAPE or not np.isfinite(actions).all():
        raise ValueError("invalid action chunk")
    if not np.isfinite(inference_ms) or inference_ms < 0:
        raise ValueError("invalid inference timing")
    return {
        "request_id": request_id,
        "server_send_monotonic_ns": _scalar_int(item["server_send_monotonic_ns"], "server_send_monotonic_ns"),
        "inference_ms": inference_ms,
        "actions": actions,
    }
