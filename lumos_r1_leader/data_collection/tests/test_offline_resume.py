"""Integration check with installed LeRobot, without camera or robot hardware."""
import ast
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ['HF_HUB_OFFLINE'] = '1'
SRC = Path(__file__).resolve().parents[1] / 'src'
try:
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
except ImportError:
    LeRobotDataset = None


@unittest.skipIf(LeRobotDataset is None, 'requires the installed LeRobot runtime')
class OfflineResumeTests(unittest.TestCase):
    def test_empty_save_exit_resume_preserves_first_episode(self):
        from isolated_video import install_video_worker
        self.assertTrue(install_video_worker(LeRobotDataset))
        features = {
            'action': {'dtype': 'float32', 'shape': (7,), 'names': None},
            'observation.state': {'dtype': 'float32', 'shape': (7,), 'names': None},
            'episode.quality': {'dtype': 'float32', 'shape': (1,), 'names': None},
            'observation.images.front': {'dtype': 'video', 'shape': (480, 640, 3),
                                         'names': ['height', 'width', 'channels']},
        }
        source = SRC / 'record_lerobot_v3.py'
        node = next(n for n in ast.walk(ast.parse(source.read_text(encoding='utf-8')))
                    if isinstance(n, ast.ClassDef) and n.name == 'LocalRecordingDataset')
        scope = dict(LeRobotDataset=LeRobotDataset, features=features, Path=Path, json=json)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), scope)
        cls = scope['LocalRecordingDataset']
        with tempfile.TemporaryDirectory() as tmp, patch(
                'socket.socket.connect', side_effect=AssertionError('network forbidden')):
            root = Path(tmp) / 'dataset'
            initial = LeRobotDataset.create(repo_id='hxy/offline-test', fps=30,
                features=features, root=root, robot_type='stararm102_lumos_single_arm')
            initial.finalize()
            for episode, count in enumerate((3, 2)):
                dataset = cls(repo_id='hxy/offline-test', root=root,
                              revision='local-recording', batch_encoding_size=1)
                dataset.start_image_writer(num_processes=0, num_threads=2)
                for frame in range(count):
                    value = episode * 10 + frame
                    dataset.add_frame({'action': np.full(7, value, dtype=np.float32),
                        'observation.state': np.full(7, value, dtype=np.float32),
                        'episode.quality': np.array([4], dtype=np.float32),
                        'observation.images.front': np.zeros((480, 640, 3), dtype=np.uint8),
                        'task': 'test'})
                dataset.save_episode()
                dataset.finalize()
                dataset.stop_image_writer()
            final = cls(repo_id='hxy/offline-test', root=root,
                        revision='local-recording', batch_encoding_size=1)
            self.assertEqual(final.meta.total_episodes, 2)
            self.assertEqual(final.meta.total_frames, 5)
            self.assertEqual(len(final.hf_dataset), 5)
            self.assertEqual([float(row['action'][0]) for row in final.hf_dataset],
                             [0, 1, 2, 10, 11])
            final.finalize()


if __name__ == '__main__':
    unittest.main()
