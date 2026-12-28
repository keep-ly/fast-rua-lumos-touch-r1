import sys
import unittest
from pathlib import Path


SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from analyze_save_control import analyze_window


def row(event, overflow=0):
    return ({"udp_rx_overflow_total": overflow}, event)


class SaveControlAnalysisTests(unittest.TestCase):
    def test_passes_continuous_host_evidence(self):
        start = 1_000_000_000
        end = start + 80_000_000
        events = []
        for offset in (20_000_000, 40_000_000, 60_000_000):
            timestamp = start + offset
            events.extend(
                [
                    row({"kind": "command", "channel": "joint", "start_ns": timestamp}),
                    row({"kind": "command", "channel": "gripper", "start_ns": timestamp}),
                    row(
                        {
                            "sequence": offset,
                            "monotonic_ns": timestamp,
                            "timing": {
                                "gripper_metadata": {
                                    "fields": {"enabled": True, "error_code": 0}
                                }
                            },
                        }
                    ),
                ]
            )
        report = analyze_window(
            {"save_start_ns": start, "save_end_ns": end, "episode_index": 0},
            events,
            50.0,
        )
        self.assertEqual(report["status"], "PASS_HOST_TIMING")
        self.assertEqual(report["joint_command"]["max_ms"], 20.0)

    def test_flags_gap_and_disabled_feedback(self):
        start = 1_000_000_000
        end = start + 200_000_000
        events = [
            row({"kind": "command", "channel": "joint", "start_ns": start + 20_000_000}),
            row({"kind": "command", "channel": "joint", "start_ns": start + 180_000_000}),
            row({"kind": "command", "channel": "gripper", "start_ns": start + 20_000_000}),
            row({"kind": "command", "channel": "gripper", "start_ns": start + 180_000_000}),
            row(
                {
                    "sequence": 1,
                    "monotonic_ns": start + 20_000_000,
                    "timing": {
                        "gripper_metadata": {
                            "fields": {"enabled": False, "error_code": 13}
                        }
                    },
                }
            ),
            row(
                {
                    "sequence": 2,
                    "monotonic_ns": start + 180_000_000,
                    "timing": {
                        "gripper_metadata": {
                            "fields": {"enabled": False, "error_code": 13}
                        }
                    },
                }
            ),
        ]
        report = analyze_window(
            {"save_start_ns": start, "save_end_ns": end, "episode_index": 1},
            events,
            50.0,
        )
        self.assertEqual(report["status"], "REVIEW_REQUIRED")
        self.assertEqual(report["joint_command"]["max_ms"], 160.0)
        self.assertEqual(report["gripper_enabled_false_samples"], 2)
        self.assertEqual(report["gripper_error_codes"], {"13": 2})
        self.assertEqual(report["gripper_nonzero_error_codes"], {"13": 2})
