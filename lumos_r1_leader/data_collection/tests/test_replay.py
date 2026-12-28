import contextlib
import io
import sys
import unittest
from pathlib import Path

import numpy as np


REPLAY_ROOT = Path(__file__).resolve().parents[1] / "replay"
sys.path.insert(0, str(REPLAY_ROOT))

from episode_data import sample_index, validate_episode
from replay_episode import ARRIVAL_TOLERANCE_DEG, slow_joint_target


def rows():
    return [
        {
            "frame_index": index,
            "timestamp": index / 30,
            "action": [0.0] * 7,
            "observation.state": [0.0] * 7,
        }
        for index in range(3)
    ]


class ReplayTests(unittest.TestCase):
    def test_time_lookup_uses_dataset_fps(self):
        times, _, _ = validate_episode(rows(), 30)
        self.assertEqual(sample_index(times, 0.02), 0)
        self.assertEqual(sample_index(times, 0.04), 1)

    def test_invalid_gripper_is_rejected(self):
        data = rows()
        data[0]["action"][6] = 1.1
        with self.assertRaises(ValueError):
            validate_episode(data, 30)

    def test_alignment_is_slow_and_keeps_gripper(self):
        previous = np.zeros(7)
        previous[6] = 0.8
        target = slow_joint_target(previous, np.ones(7))
        np.testing.assert_allclose(target[:6], np.deg2rad(0.2))
        self.assertEqual(target[6], 0.8)
        self.assertEqual(ARRIVAL_TOLERANCE_DEG, 3.0)


if __name__ == "__main__":
    unittest.main()
