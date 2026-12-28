import unittest

from raw_mjpeg_camera import extract_jpegs


class RawMjpegParserTest(unittest.TestCase):
    def test_extracts_complete_frames_and_keeps_suffix(self):
        first = b'\xff\xd8' + b'a' * 1020 + b'\xff\xd9'
        second = b'\xff\xd8' + b'b' * 1200 + b'\xff\xd9'
        frames, suffix = extract_jpegs(b'noise' + first + second[:300])
        self.assertEqual(frames, [first])
        self.assertEqual(suffix, second[:300])
        frames, suffix = extract_jpegs(suffix + second[300:] + b'x')
        self.assertEqual(frames, [second])
        self.assertEqual(suffix, b'x')

    def test_discards_implausibly_short_frame(self):
        frames, suffix = extract_jpegs(b'\xff\xd8short\xff\xd9')
        self.assertEqual(frames, [])
        self.assertEqual(suffix, b'')


if __name__ == '__main__':
    unittest.main()
