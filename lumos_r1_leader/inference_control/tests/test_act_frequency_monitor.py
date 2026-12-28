import unittest
from act_frequency_monitor import FrequencyMonitor, MonitoredCamera

class MonitorTests(unittest.TestCase):
    def test_observed_rate_and_idle(self):
        now=[0.0]
        monitor=FrequencyMonitor(lambda: now[0])
        for i in range(100):
            now[0]=(i+1)/20
            monitor.event('camera')
        self.assertEqual(monitor.snapshot()['stages']['camera']['observed_hz'],20)
        now[0]=11
        self.assertEqual(monitor.snapshot()['stages']['camera']['observed_hz'],0)

    def test_camera_success_only(self):
        class Capture:
            def read(self): return True, 'frame'
        monitor=FrequencyMonitor()
        self.assertEqual(MonitoredCamera(Capture(),monitor).read(),(True,'frame'))
        self.assertEqual(monitor.snapshot()['stages']['camera.delivered_frame']['total'],1)

if __name__=='__main__': unittest.main()
