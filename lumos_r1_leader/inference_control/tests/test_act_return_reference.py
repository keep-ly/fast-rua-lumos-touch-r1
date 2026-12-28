import json,tempfile,unittest
from pathlib import Path
from act_return_reference import load_return_reference
class ReturnReferenceTests(unittest.TestCase):
    def read(self,values):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'calibration.json'
            path.write_text(json.dumps({'lumos_home_rad':values}))
            return load_return_reference(path,[-2]*6,[2]*6)
    def test_calibrated_not_startup(self):
        target,meta=self.read([0,.1,.2,.3,.4,.5])
        self.assertEqual(target,[0,.1,.2,.3,.4,.5,0])
        self.assertEqual(meta['source'],'calibration.lumos_home_rad')
        self.assertEqual(len(meta['sha256']),64)
    def test_invalid_length(self):
        with self.assertRaises(ValueError):self.read([0]*5)
    def test_nonfinite(self):
        with self.assertRaises(ValueError):self.read([float('nan')]*6)
    def test_outside_bounds(self):
        with self.assertRaises(ValueError):self.read([3]*6)
if __name__=='__main__':unittest.main()
