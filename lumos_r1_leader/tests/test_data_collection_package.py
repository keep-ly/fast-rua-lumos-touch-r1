from __future__ import annotations

import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "data_collection"


class DataCollectionPackageTests(unittest.TestCase):
    def test_required_runtime_files_exist(self):
        required = (
            "src/official_teleop_recording.py",
            "src/record_lerobot_v3.py",
            "src/protocol.py",
            "src/timing_audit.py",
            "src/isolated_video.py",
            "src/analyze_save_control.py",
            "src/sync_dataset.py",
            "src/validate_dataset.py",
            "replay/episode_data.py",
            "replay/lumos_adapter.py",
            "replay/replay_episode.py",
            "scripts/start_teleop.sh",
            "scripts/record.sh",
            "scripts/analyze_save_control.sh",
            "scripts/sync.sh",
            "scripts/validate.sh",
            "scripts/replay.sh",
            "../shared/python-requirements-lock.txt",
        )
        for relative in required:
            self.assertTrue((MODULE / relative).is_file(), relative)

    def test_python_sources_parse(self):
        for path in MODULE.rglob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_runtime_has_no_s100_absolute_path(self):
        forbidden = "/home/" + "sunrise/hxy"
        for path in (MODULE / "src").glob("*.py"):
            self.assertNotIn(forbidden, path.read_text(encoding="utf-8"), str(path))

    def test_recorder_is_offline_from_hugging_face(self):
        source = (MODULE / "src/record_lerobot_v3.py").read_text(encoding="utf-8")
        self.assertIn("HF_HUB_OFFLINE", source)

    def test_calibration_drives_can_default(self):
        source = (MODULE / "src/official_teleop_recording.py").read_text(encoding="utf-8")
        self.assertIn('calibration.get("can_interface")', source)

    def test_low_load_mode_is_opt_in_and_codec_safe(self):
        source = (MODULE / "src/record_lerobot_v3.py").read_text(encoding="utf-8")
        self.assertIn('default="libsvtav1"', source)
        self.assertIn("existing dataset video codec", source)
        self.assertIn("Start a new dataset root instead", source)

    def test_control_and_recorder_affinity_are_separate_opt_in_settings(self):
        teleop = (MODULE / "scripts/start_teleop.sh").read_text(encoding="utf-8")
        recorder = (MODULE / "scripts/record.sh").read_text(encoding="utf-8")
        self.assertIn("LUMOS_TELEOP_CPUSET", teleop)
        self.assertIn("LUMOS_RECORD_CPUSET", recorder)
        self.assertNotIn("LUMOS_RECORD_CPUSET", teleop)


if __name__ == "__main__":
    unittest.main()
