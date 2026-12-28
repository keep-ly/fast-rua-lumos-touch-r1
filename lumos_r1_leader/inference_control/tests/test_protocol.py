import unittest

import numpy as np

from protocol import decode_actions, decode_observation, encode_actions, encode_observation


class ProtocolTests(unittest.TestCase):
    def test_round_trips(self):
        state = np.arange(7, dtype=np.float32)
        obs = decode_observation(encode_observation(3, state, b"jpeg", 4))
        self.assertEqual(obs["request_id"], 3)
        np.testing.assert_array_equal(obs["state"], state)
        actions = np.zeros((100, 7), dtype=np.float32)
        result = decode_actions(encode_actions(3, actions, 5.0), 3)
        np.testing.assert_array_equal(result["actions"], actions)


if __name__ == "__main__":
    unittest.main()
