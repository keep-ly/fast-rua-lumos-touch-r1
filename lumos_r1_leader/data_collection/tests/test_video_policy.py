import sys
import unittest
from pathlib import Path
from unittest import mock


SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import isolated_video


class VideoPolicyTests(unittest.TestCase):
    def test_h264_is_injected_without_replacing_explicit_codec(self):
        job = {
            "function": "encode_video_frames",
            "args": ["frames", "video.mp4", 30],
            "kwargs": {},
        }
        result = isolated_video._normalize_job(job, "h264")
        self.assertEqual(result["kwargs"]["vcodec"], "h264")

        explicit = {
            "function": "encode_video_frames",
            "args": ["frames", "video.mp4", 30],
            "kwargs": {"vcodec": "hevc"},
        }
        result = isolated_video._normalize_job(explicit, "h264")
        self.assertEqual(result["kwargs"]["vcodec"], "hevc")

    def test_invalid_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            isolated_video.validate_worker_policy("unknown", "", 10)
        with self.assertRaises(ValueError):
            isolated_video.validate_worker_policy("h264", "4;x", 10)
        with self.assertRaises(ValueError):
            isolated_video.validate_worker_policy("h264", "4-7", 20)

    @mock.patch.object(isolated_video.shutil, "which", return_value="/usr/bin/taskset")
    def test_worker_command_applies_affinity_outside_nice(self, _which):
        command = isolated_video.build_worker_command(
            "/venv/bin/python", "/project/isolated_video.py", "h264", "4-7", 15
        )
        self.assertEqual(
            command,
            [
                "taskset", "-c", "4-7",
                "nice", "-n", "15",
                "/venv/bin/python", "/project/isolated_video.py", "--worker",
            ],
        )


if __name__ == "__main__":
    unittest.main()
