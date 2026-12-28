"""Bounded asynchronous archive of exact policy input RGB frames. No hardware."""
import json
from pathlib import Path
import queue
import threading
import numpy as np


class ImageTrace:
    def __init__(self, base, max_bytes=128*1024*1024, max_frames=1800):
        self.base=Path(base)
        self.max_bytes=max_bytes; self.max_frames=max_frames
        self.queue=queue.Queue(maxsize=8)
        self.bytes=self.frames=self.dropped=0
        self.failure=None
        self.index_budget_reached=False
        self.finished=threading.Event()
        for suffix in ('.mjpg','.images.jsonl'):
            if self.base.with_suffix(suffix).is_symlink():
                raise ValueError('Refusing archive symlink')
        self.thread=threading.Thread(target=self._run,daemon=True)
        self.thread.start()

    def submit(self, rgb, metadata):
        if self.failure or self.finished.is_set() or self.index_budget_reached: return
        try: self.queue.put_nowait((rgb,dict(metadata)))
        except queue.Full: self.dropped+=1

    def _run(self):
        try:
            import cv2
            with self.base.with_suffix('.mjpg').open('wb') as images, self.base.with_suffix('.images.jsonl').open('w',encoding='utf8') as index:
                while not self.finished.is_set() or not self.queue.empty():
                    try: rgb,row=self.queue.get(timeout=.1)
                    except queue.Empty: continue
                    if index.tell()>=10*1024*1024:
                        self.index_budget_reached=True
                        continue
                    row['jpeg_saved']=False
                    if self.frames<self.max_frames and self.bytes<self.max_bytes:
                        ok,jpeg=cv2.imencode('.jpg',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,85])
                        if not ok: raise RuntimeError('JPEG encoding failed')
                        encoded=jpeg.tobytes()
                        if self.bytes+len(encoded)<=self.max_bytes:
                            row.update(jpeg_saved=True,offset=self.bytes,length=len(encoded))
                            images.write(encoded)
                            self.bytes+=len(encoded); self.frames+=1
                    index.write(json.dumps(row)+'\n'); index.flush()
        except Exception as exc:
            self.failure=str(exc)  # image logging failure must not disable arm

    def close(self):
        self.finished.set(); self.thread.join(timeout=5)
        return {'base':str(self.base),'saved_frames':self.frames,'bytes':self.bytes,
                'queue_dropped':self.dropped,'failure':self.failure,
                'writer_finished':not self.thread.is_alive(),
                'max_frames':self.max_frames,'max_bytes':self.max_bytes,
                'image_index_budget_reached':self.index_budget_reached,
                'timestamp_kind':'host monotonic; not sensor exposure or CAN hardware time'}


def timing_summary(rows):
    metrics={k:[] for k in ['image_to_policy_start_ms','policy_duration_ms','feedback_to_image_ms']}
    for row in rows:
        metrics['image_to_policy_start_ms'].append(1000*(row['policy_start']-row['image_host_time']))
        metrics['policy_duration_ms'].append(1000*(row['policy_end']-row['policy_start']))
        metrics['feedback_to_image_ms'].append(1000*(row['image_host_time']-row['feedback_read_end']))
    return {k:{'count':len(v),'median':float(np.median(v)),'p95':float(np.percentile(v,95)),
               'min':float(min(v)),'max':float(max(v))} for k,v in metrics.items() if v}
