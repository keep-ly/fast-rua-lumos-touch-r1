"""X5 observation client using LeRobot's official gRPC transport."""
from __future__ import annotations
import json, time, threading, uuid
from concurrent.futures import ThreadPoolExecutor
import cv2, grpc, numpy as np
from lerobot.transport import services_pb2, services_pb2_grpc
from lerobot.transport.utils import grpc_channel_options, send_bytes_in_chunks
from protocol import PROTOCOL, decode_actions, encode_observation
class RemoteBPUBackend:
    def __init__(self, server, monitor=None, timeout_s=1.0, model_id="M2.2", jpeg_quality=95, max_workers=3):
        if not server or timeout_s<=0: raise ValueError("server and positive timeout are required")
        if not model_id or len(model_id)>64: raise ValueError("model_id must be 1..64 characters")
        if not 50<=int(jpeg_quality)<=100: raise ValueError("jpeg_quality must be between 50 and 100")
        if not 1<=int(max_workers)<=4: raise ValueError("max_workers must be between 1 and 4")
        self.server,self.model_id,self.monitor=server,model_id,monitor; self.timeout_s=float(timeout_s); self.jpeg_quality=int(jpeg_quality)
        self.channel=grpc.insecure_channel(server,options=grpc_channel_options()); self.stub=services_pb2_grpc.AsyncInferenceStub(self.channel)
        self.request_id=0; self._id_lock=threading.Lock(); self.last_metrics=None
        self.session_id=uuid.uuid4().hex
        # The protobuf keeps GetActions(Empty), but gRPC metadata carries the
        # request identity so two calls may safely be in flight concurrently.
        self._executor=ThreadPoolExecutor(max_workers=int(max_workers),thread_name_prefix="bpu-prefetch")
        self.stub.Ready(services_pb2.Empty(),timeout=self.timeout_s)
        setup=json.dumps({"protocol":PROTOCOL,"model_id":self.model_id,"session_id":self.session_id}).encode()
        self.stub.SendPolicyInstructions(services_pb2.PolicySetup(data=setup),timeout=self.timeout_s)
    def close(self):
        if self._executor is not None: self._executor.shutdown(wait=True,cancel_futures=True); self._executor=None
        self.channel.close()
    def infer_async(self,rgb_unit_nchw,state):
        if self._executor is None: raise RuntimeError("backend is closed")
        rid=self._next_request_id()
        future=self._executor.submit(self._infer_with_id,rid,rgb_unit_nchw,state)
        # The control loop must not assume IDs start at one: startup warm-up
        # inference already consumes an ID.
        future.request_id=rid
        return future
    def infer_jpeg_async(self,jpeg,state):
        if self._executor is None: raise RuntimeError("backend is closed")
        rid=self._next_request_id()
        future=self._executor.submit(self._infer_jpeg_with_id,rid,jpeg,state)
        future.request_id=rid
        return future
    def _next_request_id(self):
        with self._id_lock:
            self.request_id+=1
            return self.request_id
    def _jpeg(self,x):
        image=np.asarray(x)
        if image.shape==(480,640,3) and image.dtype==np.uint8:
            rgb=image
        elif image.shape==(1,3,480,640):
            image=np.asarray(image,dtype=np.float32)
            if not np.isfinite(image).all(): raise ValueError("image must be finite")
            rgb=np.clip(np.rint(image[0].transpose(1,2,0)*255),0,255).astype(np.uint8)
        else:
            raise ValueError("image must be RGB uint8 [480,640,3] or finite RGB float [1,3,480,640]")
        ok,enc=cv2.imencode(".jpg",cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,self.jpeg_quality])
        if not ok: raise RuntimeError("JPEG encoding failed")
        return enc.tobytes()
    def _infer_with_id(self,rid,x,state):
        js=time.monotonic(); jpeg=self._jpeg(x); jpeg_ms=(time.monotonic()-js)*1000
        return self._request_with_id(rid,jpeg,state,jpeg_ms,"client-reencoded")
    def _infer_jpeg_with_id(self,rid,jpeg,state):
        jpeg=bytes(jpeg)
        if not 1024<=len(jpeg)<=2*1024*1024 or not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
            raise ValueError("invalid direct JPEG frame")
        return self._request_with_id(rid,jpeg,state,0.0,"camera-native")
    def _request_with_id(self,rid,jpeg,state,jpeg_ms,jpeg_source):
        started=time.monotonic()
        payload=encode_observation(rid,state,jpeg,time.monotonic_ns())
        metadata=(("x-session-id",self.session_id),("x-request-id",str(rid)))
        self.stub.SendObservations(
            send_bytes_in_chunks(payload,services_pb2.Observation,silent=True),
            timeout=self.timeout_s, metadata=metadata,
        )
        response=self.stub.GetActions(
            services_pb2.Empty(), timeout=self.timeout_s,
            metadata=metadata,
        )
        decoded=decode_actions(response.data,expected_request_id=rid); roundtrip=(time.monotonic()-started)*1000
        metrics={"request_id":rid,"jpeg_bytes":len(jpeg),"jpeg_encode_ms":jpeg_ms,"jpeg_source":jpeg_source,"server_inference_ms":decoded["inference_ms"],"roundtrip_ms":roundtrip,"jpeg_quality":self.jpeg_quality if jpeg_source=="client-reencoded" else None}
        self.last_metrics=metrics
        if self.monitor:
            self.monitor.event("async.request_completed"); self.monitor.event("client.jpeg_encode_completed",jpeg_ms/1000); self.monitor.event("server.inference_completed",decoded["inference_ms"]/1000); self.monitor.event("network.inference_roundtrip_completed",roundtrip/1000)
        return rid,decoded["actions"],metrics
    def infer(self,x,state): return self._infer_with_id(self._next_request_id(),x,state)[1]
