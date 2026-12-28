import json
import sys
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ImportError:
    np = None
    LeRobotDataset = None

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from save_transaction import EpisodeSaveTransaction, recover_incomplete_transactions


class _Meta:
    def __init__(self):
        self.info = {"video_files_size_in_mb": 500}


class _Dataset:
    def __init__(self):
        self.meta = _Meta()
        self.closed = 0

    def _close_writer(self):
        self.closed += 1

    def _save_episode_video(self, *args, **kwargs):
        return {"limit_seen": self.meta.info["video_files_size_in_mb"]}


class SaveTransactionTests(unittest.TestCase):
    def prepare(self, directory):
        root = Path(directory) / "dataset"
        (root / "meta").mkdir(parents=True)
        (root / "data/chunk-000").mkdir(parents=True)
        (root / "videos/front/chunk-000").mkdir(parents=True)
        (root / "meta/info.json").write_text('{"total_episodes": 1}', encoding="utf-8")
        (root / "data/chunk-000/file-000.parquet").write_bytes(b"old-data")
        (root / "videos/front/chunk-000/file-000.mp4").write_bytes(b"old-video")
        audit = root / "timing_audit/session"
        audit.mkdir(parents=True)
        return root, audit

    def test_failure_restores_metadata_and_removes_only_new_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            root, audit = self.prepare(directory)
            commit = audit / "commit_000001_attempt.json"
            transaction = EpisodeSaveTransaction(root, 1, "attempt", audit, commit)
            dataset = _Dataset()
            transaction.isolate_episode_files(dataset)
            self.assertTrue(dataset._writer_closed_for_reading)
            self.assertEqual(dataset._save_episode_video()["limit_seen"], 1e-12)
            self.assertEqual(dataset.meta.info["video_files_size_in_mb"], 500)
            transaction.restore_runtime_hooks(dataset)

            (root / "meta/info.json").write_text('{"total_episodes": 2}', encoding="utf-8")
            (root / "meta/new.jsonl").write_text("partial", encoding="utf-8")
            (root / "data/chunk-000/file-001.parquet").write_bytes(b"partial-data")
            (root / "videos/front/chunk-000/file-001.mp4").write_bytes(b"partial-video")
            result = transaction.rollback()

            self.assertEqual(result["status"], "rolled_back")
            self.assertEqual((root / "meta/info.json").read_text(), '{"total_episodes": 1}')
            self.assertFalse((root / "meta/new.jsonl").exists())
            self.assertFalse((root / "data/chunk-000/file-001.parquet").exists())
            self.assertFalse((root / "videos/front/chunk-000/file-001.mp4").exists())
            self.assertEqual((root / "data/chunk-000/file-000.parquet").read_bytes(), b"old-data")
            self.assertEqual((root / "videos/front/chunk-000/file-000.mp4").read_bytes(), b"old-video")

    def test_resume_recovers_interrupted_transaction_and_marks_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root, audit = self.prepare(directory)
            commit = audit / "commit_000001_attempt.json"
            EpisodeSaveTransaction(root, 1, "attempt", audit, commit)
            (root / "data/chunk-000/file-001.parquet").write_bytes(b"partial")
            results = recover_incomplete_transactions(root)
            self.assertEqual(results[0]["status"], "rolled_back")
            marker = json.loads((audit / "dataset_finalized.json").read_text())
            self.assertEqual(marker["status"], "save_transaction_recovered_on_resume")
            self.assertFalse((root / "data/chunk-000/file-001.parquet").exists())

    def test_commit_marker_wins_after_process_dies_during_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            root, audit = self.prepare(directory)
            commit = audit / "commit_000001_attempt.json"
            EpisodeSaveTransaction(root, 1, "attempt", audit, commit)
            new_file = root / "data/chunk-000/file-001.parquet"
            new_file.write_bytes(b"complete")
            commit.write_text('{"status":"save_episode_returned"}', encoding="utf-8")
            results = recover_incomplete_transactions(root)
            self.assertEqual(results[0]["status"], "already_committed")
            self.assertTrue(new_file.exists())

    @unittest.skipIf(LeRobotDataset is None, "requires the installed LeRobot runtime")
    def test_real_lerobot_video_failure_does_not_leave_parquet_rows(self):
        features = {
            "action": {"dtype": "float32", "shape": (7,), "names": None},
            "observation.state": {"dtype": "float32", "shape": (7,), "names": None},
            "episode.quality": {"dtype": "float32", "shape": (1,), "names": None},
            "observation.images.front": {
                "dtype": "video", "shape": (64, 64, 3),
                "names": ["height", "width", "channels"],
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "dataset"
            dataset = LeRobotDataset.create(
                repo_id="hxy/transaction-test", fps=30, features=features,
                root=root, robot_type="stararm102_lumos_single_arm",
                use_videos=True, image_writer_processes=0, image_writer_threads=1,
                batch_encoding_size=1,
            )
            audit = root / "timing_audit/session"
            audit.mkdir(parents=True)
            for value in (0, 1):
                dataset.add_frame({
                    "action": np.full(7, value, dtype=np.float32),
                    "observation.state": np.full(7, value, dtype=np.float32),
                    "episode.quality": np.array([5], dtype=np.float32),
                    "observation.images.front": np.zeros((64, 64, 3), dtype=np.uint8),
                    "task": "failure injection",
                })
            transaction = EpisodeSaveTransaction(
                root, 0, "attempt", audit, audit / "commit_000000_attempt.json")

            def fail_video(*args, **kwargs):
                raise RuntimeError("injected video encoder failure")

            dataset._save_episode_video = fail_video
            transaction.isolate_episode_files(dataset)
            with self.assertRaisesRegex(RuntimeError, "injected video encoder failure"):
                dataset.save_episode()
            transaction.restore_runtime_hooks(dataset)
            transaction.close_writer(dataset)
            transaction.rollback()
            dataset.clear_episode_buffer(delete_images=True)
            dataset.stop_image_writer()

            info = json.loads((root / "meta/info.json").read_text())
            self.assertEqual(info["total_episodes"], 0)
            self.assertEqual(info["total_frames"], 0)
            self.assertEqual(list((root / "data").rglob("*.parquet")), [])
            self.assertEqual(list((root / "videos").rglob("*.mp4")), [])

    @unittest.skipIf(LeRobotDataset is None, "requires the installed LeRobot runtime")
    def test_real_lerobot_success_commits_readable_payload(self):
        from isolated_video import install_video_worker

        install_video_worker(LeRobotDataset, codec="h264", cpuset="", nice_value=10)
        features = {
            "action": {"dtype": "float32", "shape": (7,), "names": None},
            "observation.state": {"dtype": "float32", "shape": (7,), "names": None},
            "episode.quality": {"dtype": "float32", "shape": (1,), "names": None},
            "observation.images.front": {
                "dtype": "video", "shape": (64, 64, 3),
                "names": ["height", "width", "channels"],
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "dataset"
            dataset = LeRobotDataset.create(
                repo_id="hxy/transaction-success", fps=30, features=features,
                root=root, robot_type="stararm102_lumos_single_arm",
                use_videos=True, image_writer_processes=0, image_writer_threads=1,
                batch_encoding_size=1,
            )
            audit = root / "timing_audit/session"
            audit.mkdir(parents=True)
            for value in (0, 1):
                dataset.add_frame({
                    "action": np.full(7, value, dtype=np.float32),
                    "observation.state": np.full(7, value, dtype=np.float32),
                    "episode.quality": np.array([5], dtype=np.float32),
                    "observation.images.front": np.zeros((64, 64, 3), dtype=np.uint8),
                    "task": "success",
                })
            commit = audit / "commit_000000_attempt.json"
            transaction = EpisodeSaveTransaction(root, 0, "attempt", audit, commit)
            transaction.isolate_episode_files(dataset)
            dataset.save_episode()
            transaction.restore_runtime_hooks(dataset)
            transaction.close_writer(dataset)
            payload = transaction.verify_payload(2)
            transaction.commit({
                "episode_index": 0, "attempt_id": "attempt", "frame_count": 2,
                "status": "save_episode_returned", "payload": payload,
            })
            dataset.stop_image_writer()
            dataset.finalize()

            self.assertTrue(commit.is_file())
            self.assertEqual(payload["rows"], 2)
            self.assertEqual(len(payload["data_files"]), 1)
            self.assertEqual(len(payload["video_files"]), 1)
            self.assertEqual(json.loads((root / "meta/info.json").read_text())["total_episodes"], 1)


if __name__ == "__main__":
    unittest.main()
