import tempfile
from pathlib import Path
import unittest
import numpy as np
from act_trial_controls import TrajectoryJournal, slow_return_step

class Tests(unittest.TestCase):
    def test_return_budget_gripper(self):
        previous=np.zeros(7); previous[6]=.8
        reference=np.ones(7)
        result=slow_return_step(previous,reference)
        np.testing.assert_allclose(result[:6],np.deg2rad(.2))
        self.assertEqual(result[6],.8)
        for _ in range(300): result=slow_return_step(result,reference)
        np.testing.assert_allclose(result[:6],reference[:6])

    def test_two_slots_and_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            for trial in range(3):
                journal=TrajectoryJournal(directory,trial)
                for i in range(3):
                    journal.write({'t':i*.02,'state':[0]*7,'sent_action':[i*.001]*7})
                journal.close()
            self.assertEqual(len(list(Path(directory).glob('*.jsonl'))),2)
            self.assertEqual(len(list(Path(directory).glob('*.analysis.json'))),2)

if __name__=='__main__': unittest.main()
