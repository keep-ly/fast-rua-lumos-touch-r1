import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from act_image_trace import ImageTrace, timing_summary

class Tests(unittest.TestCase):
    def test_archive_pairing_and_budget(self):
        import cv2
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory)/'trace'
            writer=ImageTrace(base,max_frames=1,max_bytes=10000)
            rgb=np.zeros((32,32,3),dtype='uint8'); rgb[:,:,0]=255
            for i in range(2): writer.submit(rgb,{'policy_sequence':i,'frame_id':100+i})
            report=writer.close()
            rows=[json.loads(x) for x in base.with_suffix('.images.jsonl').read_text().splitlines()]
            self.assertEqual(report['saved_frames'],1)
            self.assertEqual(rows[0]['frame_id'],100)
            self.assertFalse(rows[1]['jpeg_saved'])
            blob=base.with_suffix('.mjpg').read_bytes()
            frame=cv2.imdecode(np.frombuffer(blob[rows[0]['offset']:rows[0]['offset']+rows[0]['length']],dtype='uint8'),cv2.IMREAD_COLOR)
            self.assertGreater(float(frame[:,:,2].mean()),250)
            self.assertIsNone(report['failure'])

    def test_common_clock(self):
        report=timing_summary([{'policy_start':1.02,'policy_end':1.04,'image_host_time':1.,'feedback_read_end':.99}])
        self.assertAlmostEqual(report['image_to_policy_start_ms']['median'],20)
        self.assertAlmostEqual(report['feedback_to_image_ms']['median'],10)

if __name__=='__main__': unittest.main()
