import json
import threading
import time
import unittest
from concurrent import futures

import grpc
import numpy as np

from lerobot.transport import services_pb2, services_pb2_grpc
from lerobot.transport.utils import grpc_channel_options
from protocol import PROTOCOL, decode_observation, encode_actions
from remote_bpu_backend import RemoteBPUBackend


class FakeService(services_pb2_grpc.AsyncInferenceServicer):
    def __init__(self, model_id="M2.2"):
        self.responses = {}
        self.cv = threading.Condition()
        self.model_id = model_id
        self.sessions = set()

    def Ready(self, request, context):
        return services_pb2.Empty()

    def SendPolicyInstructions(self, request, context):
        setup = json.loads(request.data)
        assert setup["protocol"] == PROTOCOL
        assert setup["model_id"] == self.model_id
        self.sessions.add(setup["session_id"])
        return services_pb2.Empty()

    def SendObservations(self, request_iterator, context):
        payload = b"".join(bytes(item.data) for item in request_iterator)
        item = decode_observation(payload)
        metadata = dict(context.invocation_metadata())
        assert metadata["x-session-id"] in self.sessions
        assert int(metadata["x-request-id"]) == item["request_id"]
        # Complete request 2 before request 1 to prove response correlation is
        # based on metadata rather than FIFO completion order.
        if item["request_id"] == 1:
            time.sleep(0.03)
        key = (metadata["x-session-id"], item["request_id"])
        with self.cv:
            self.responses[key] = encode_actions(item["request_id"], np.zeros((100, 7)), 4.5)
            self.cv.notify_all()
        return services_pb2.Empty()

    def GetActions(self, request, context):
        metadata = dict(context.invocation_metadata())
        key = (metadata["x-session-id"], int(metadata["x-request-id"]))
        deadline = time.monotonic() + 1
        with self.cv:
            while key not in self.responses:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "test timeout")
                self.cv.wait(remaining)
            return services_pb2.Actions(data=self.responses.pop(key))


class RemoteBackendTests(unittest.TestCase):
    def test_round_trip_and_metrics(self):
        service = FakeService()
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=2), options=grpc_channel_options())
        services_pb2_grpc.add_AsyncInferenceServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        backend = RemoteBPUBackend(f"127.0.0.1:{port}")
        try:
            actions = backend.infer(np.zeros((1, 3, 480, 640)), np.zeros(7))
            self.assertEqual(actions.shape, (100, 7))
            self.assertEqual(backend.last_metrics["server_inference_ms"], 4.5)
            self.assertGreater(backend.last_metrics["jpeg_bytes"], 0)
            self.assertEqual(backend.last_metrics["jpeg_source"], "client-reencoded")
        finally:
            backend.close()
            server.stop(0).wait()

    def test_candidate_model_identity(self):
        service = FakeService("field_bread_20261021")
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=2), options=grpc_channel_options())
        services_pb2_grpc.add_AsyncInferenceServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        backend = RemoteBPUBackend(
            f"127.0.0.1:{port}", model_id="field_bread_20261021"
        )
        try:
            actions = backend.infer(np.zeros((1, 3, 480, 640)), np.zeros(7))
            self.assertEqual(actions.shape, (100, 7))
        finally:
            backend.close()
            server.stop(0).wait()

    def test_two_async_requests_are_correlated(self):
        service = FakeService()
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=grpc_channel_options())
        services_pb2_grpc.add_AsyncInferenceServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        backend = RemoteBPUBackend(f"127.0.0.1:{port}")
        try:
            image = np.zeros((1, 3, 480, 640))
            state = np.zeros(7)
            futures_out = [backend.infer_async(image, state) for _ in range(2)]
            results = [future.result(timeout=2) for future in futures_out]
            self.assertEqual([item[0] for item in results], [1, 2])
        finally:
            backend.close()
            server.stop(0).wait()

    def test_async_request_id_accounts_for_warmup(self):
        service = FakeService()
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=grpc_channel_options())
        services_pb2_grpc.add_AsyncInferenceServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        backend = RemoteBPUBackend(f"127.0.0.1:{port}")
        try:
            image = np.zeros((1, 3, 480, 640))
            state = np.zeros(7)
            backend.infer(image, state)  # startup warm-up consumes request 1
            future = backend.infer_async(image, state)
            self.assertEqual(future.request_id, 2)
            self.assertEqual(future.result(timeout=2)[0], 2)
        finally:
            backend.close()
            server.stop(0).wait()

    def test_jpeg_quality_is_recorded_and_reduces_payload(self):
        image = np.random.default_rng(0).random((1, 3, 480, 640), dtype=np.float32)
        service = FakeService()
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=2), options=grpc_channel_options())
        services_pb2_grpc.add_AsyncInferenceServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        high = RemoteBPUBackend(f"127.0.0.1:{port}", jpeg_quality=95)
        low = RemoteBPUBackend(f"127.0.0.1:{port}", jpeg_quality=85)
        try:
            high.infer(image, np.zeros(7))
            low.infer(image, np.zeros(7))
            self.assertEqual(low.last_metrics["jpeg_quality"], 85)
            self.assertLess(low.last_metrics["jpeg_bytes"], high.last_metrics["jpeg_bytes"])
        finally:
            high.close()
            low.close()
            server.stop(0).wait()

    def test_rejects_invalid_jpeg_quality(self):
        with self.assertRaises(ValueError):
            RemoteBPUBackend("127.0.0.1:1", jpeg_quality=49)

    def test_rgb_uint8_fast_path_matches_float_path(self):
        service = FakeService()
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=2), options=grpc_channel_options())
        services_pb2_grpc.add_AsyncInferenceServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        backend = RemoteBPUBackend(f"127.0.0.1:{port}", jpeg_quality=70)
        try:
            rgb = np.random.default_rng(4).integers(0, 256, (480, 640, 3), dtype=np.uint8)
            nchw = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
            self.assertEqual(backend._jpeg(rgb), backend._jpeg(nchw))
        finally:
            backend.close()
            server.stop(0).wait()

    def test_direct_jpeg_async_path(self):
        service = FakeService()
        server = grpc.server(futures.ThreadPoolExecutor(max_workers=2), options=grpc_channel_options())
        services_pb2_grpc.add_AsyncInferenceServicer_to_server(service, server)
        port = server.add_insecure_port("127.0.0.1:0")
        server.start()
        backend = RemoteBPUBackend(f"127.0.0.1:{port}", jpeg_quality=70)
        try:
            jpeg = backend._jpeg(np.zeros((480, 640, 3), dtype=np.uint8))
            future = backend.infer_jpeg_async(jpeg, np.zeros(7))
            request_id, actions, metrics = future.result(timeout=2)
            self.assertEqual(request_id, 1)
            self.assertEqual(actions.shape, (100, 7))
            self.assertEqual(metrics["jpeg_encode_ms"], 0.0)
            self.assertEqual(metrics["jpeg_bytes"], len(jpeg))
            self.assertEqual(metrics["jpeg_source"], "camera-native")
            self.assertIsNone(metrics["jpeg_quality"])
        finally:
            backend.close()
            server.stop(0).wait()


if __name__ == "__main__":
    unittest.main()
