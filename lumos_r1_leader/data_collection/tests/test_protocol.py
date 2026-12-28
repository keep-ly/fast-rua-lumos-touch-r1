#!/usr/bin/env python3

import math
import unittest

from protocol import decode_packet, encode_packet, make_packet


class ProtocolTests(unittest.TestCase):
    def test_round_trip(self):
        packet = make_packet(3, 123456, [0.0] * 7, [1.0] * 7)
        self.assertEqual(decode_packet(encode_packet(packet)), packet)

    def test_bad_length(self):
        with self.assertRaises(ValueError):
            make_packet(0, 1, [0.0] * 6, [0.0] * 7)

    def test_non_finite(self):
        with self.assertRaises(ValueError):
            make_packet(0, 1, [math.nan] * 7, [0.0] * 7)


if __name__ == "__main__":
    unittest.main()

