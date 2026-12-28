"""Known ground truth + real Arrow/Parquet export, without robot hardware."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from sync_dataset import Point, Timeline, SyncError, linear_at, command_at, build_plan, export_dataset, export_or_update, vector_stats, hash_file, verify_synced

SRC = Path(__file__).resolve().parents[1] / 'src'


class InterpolationTests(unittest.TestCase):
    def test_known_linear_trajectory(self):
        timeline = Timeline([Point(100, [1., 2.], 0, {}), Point(200, [3., 4.], 1, {})])
        state, provenance = linear_at(timeline, 125, 100)
        self.assertEqual(state, [1.5, 2.5])
        self.assertEqual(provenance['weight'], .25)

    def test_no_extrapolation(self):
        timeline = Timeline([Point(100, [1.], 0, {}), Point(200, [2.], 1, {})])
        for ns in (99, 201):
            with self.assertRaises(SyncError): linear_at(timeline, ns, 100)

    def test_gaps_and_angle_discontinuity_rejected(self):
        for points, limit in (([Point(0, [0.], 0, {}), Point(200, [1.], 1, {})], 100),
                              ([Point(0, [0.], 0, {}), Point(100, [1.], 2, {})], 100),
                              ([Point(0, [-3.], 0, {}), Point(100, [3.], 1, {})], 100)):
            with self.assertRaises(SyncError): linear_at(Timeline(points), 50, limit)

    def test_invalid_feedback_rejected(self):
        for fields in ({'feedback_valid': False}, {'error_code': 5}, {'feedback_age_ms': 500}):
            point = Point(100, [.2], 0, dict(gripper_metadata=dict(fields=fields)))
            with self.assertRaises(SyncError): linear_at(Timeline([point]), 100, 100, gripper=True)

    def test_exact_boundary_and_no_command_interpolation(self):
        timeline = Timeline([Point(100, [.1], 0, dict(sdk_return=True)), Point(200, [.9], 1, {})])
        self.assertEqual(linear_at(timeline, 100, 100)[0], [.1])
        self.assertEqual(command_at(timeline, 150, 100)[0], [.1])
        self.assertEqual(command_at(timeline, 200, 100)[0], [.9])
        with self.assertRaises(SyncError): command_at(timeline, 301, 100)

    def test_dm_enabled_status_is_not_a_fault(self):
        fields = dict(feedback_valid=True, feedback_age_ms=0.00001, error_code=1, enabled=True)
        point = Point(100, [.2], 0, dict(gripper_metadata=dict(fields=fields)))
        self.assertEqual(linear_at(Timeline([point]), 100, 100, gripper=True)[0], [.2])
        for code, enabled in [(1, False), (1, None), *[(code, True) for code in range(8, 15)]]:
            with self.subTest(code=code, enabled=enabled):
                point.metadata['gripper_metadata']['fields'] = dict(fields, error_code=code, enabled=enabled)
                with self.assertRaises(SyncError):
                    linear_at(Timeline([point]), 100, 100, gripper=True)

    def test_duplicates_nonfinite_and_false_return_rejected(self):
        with self.assertRaises(SyncError): Timeline([Point(100, [0.], 0, {}), Point(100, [1.], 1, {})])
        with self.assertRaises(SyncError): Timeline([Point(100, [math.nan], 0, {})])
        with self.assertRaises(SyncError): command_at(Timeline([Point(100, [0.], 0, dict(sdk_return=False))]), 100, 100)


def fixture(root):
    import pyarrow as pa
    import pyarrow.parquet as pq
    root.mkdir()
    session = root / 'timing_audit/test-session'
    session.mkdir(parents=True)
    clock = dict(clock='CLOCK_MONOTONIC', boot_id='test-boot', stream_id='robot')
    (session / 'session.json').write_text(json.dumps(dict(schema_version=3, clock=clock)))
    (session / 'dataset_finalized.json').write_text('{}')
    base = 1_000_000_000
    events, samples = [], []
    for i in range(4):
        for channel in ('joint', 'gripper'):
            end = base + i * 20_000_000 - (2_000_000 if channel == 'joint' else 1_000_000)
            values = [.05 + i * .1] * 6 if channel == 'joint' else [.2 + i * .05]
            command = dict(kind='command', channel=channel, sequence=i*2+(channel == 'gripper'),
                           clock=clock, start_ns=end-100, end_ns=end, target=values, sdk_return=True)
            events.append(dict(receive_ns=end+100, event=command))
        end = base + i * 20_000_000
        state = [.2*i]*6 + [.2 + .1*i]
        action = [.05 + i*.1]*6 + [.2 + i*.05]
        timing = dict(clock=clock, joint_feedback_start_ns=end-100, joint_feedback_end_ns=end,
                      gripper_feedback_start_ns=end, gripper_feedback_end_ns=end+1000)
        sample = dict(sequence=i, monotonic_ns=end+2000, observation=state, action=action, timing=timing)
        samples.append(sample)
        events.append(dict(receive_ns=end+3000, event=sample))
    events.sort(key=lambda row: row['receive_ns'])
    (session / 'robot_events.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in events))
    (session / 'receiver_summary.json').write_text(json.dumps(dict(status='closed', raw_events=len(events))))
    frames, data = [], []
    for i, sample in enumerate(samples[1:3]):
        reference = base + (10+20*i)*1_000_000
        frame = dict(kind='frame', episode_index=0, frame_index=i, camera_read_start_ns=reference-100,
                     camera_read_end_ns=reference, robot_sequence=sample['sequence'], robot_timing=sample['timing'],
                     state=sample['observation'], action=sample['action'], dataset_timestamp=i/30,
                     feedback_minus_image_ms=(sample['timing']['joint_feedback_end_ns']-reference)/1e6)
        frames.append(frame)
        data.append(dict(episode_index=0, frame_index=i, index=i, timestamp=np.float32(i/30).item(),
                         **{'observation.state': frame['state'], 'action': frame['action'],
                            'episode.quality': [5.], 'task_index': 0}))
    (session / 'episode_000000_attempt.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in frames)
        +json.dumps(dict(kind='outcome', status='prepared', frame_count=2))+'\n')
    (session / 'commit_000000_attempt.json').write_text(json.dumps(dict(episode_index=0, attempt_id='attempt', frame_count=2)))
    data_path = root / 'data/chunk-000/file-000.parquet'
    data_path.parent.mkdir(parents=True)
    schema = pa.schema([pa.field('episode_index', pa.int64()), pa.field('frame_index', pa.int64()),
        pa.field('index', pa.int64()), pa.field('timestamp', pa.float32()),
        pa.field('observation.state', pa.list_(pa.float32(), 7)), pa.field('action', pa.list_(pa.float32(), 7)),
        pa.field('episode.quality', pa.list_(pa.float32(), 1)), pa.field('task_index', pa.int64())],
        metadata={b'fixture': b'preserve-arrow-schema-metadata'})
    pq.write_table(pa.Table.from_pylist(data, schema=schema), data_path)
    stats = {field: vector_stats([row[field] for row in data]) for field in ('observation.state', 'action')}
    ep = dict(episode_index=0, length=2, dataset_from_index=0, dataset_to_index=2,
              **{'videos/observation.images.front/from_timestamp': 0.,
                 'videos/observation.images.front/to_timestamp': 2/30})
    for field, values in stats.items():
        ep.update({f'stats/{field}/{name}': value for name, value in values.items()})
    ep_path = root / 'meta/episodes/chunk-000/file-000.parquet'
    ep_path.parent.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([ep]), ep_path)
    info = dict(codebase_version='v3.0', total_frames=2, total_episodes=1, fps=30,
                features={field: dict(dtype='float32', shape=[7]) for field in stats})
    (root / 'meta/info.json').write_text(json.dumps(info))
    (root / 'meta/stats.json').write_text(json.dumps(stats))
    video = root / 'videos/observation.images.front/chunk-000/file-000.mp4'
    video.parent.mkdir(parents=True)
    # Opaque byte fixture verifies no re-encoding; real decoder QA is a separate S100 check.
    video.write_bytes(b'video-byte-preservation-fixture')
    return session


class ExportTests(unittest.TestCase):
    def test_command_holding_flags_stalls_and_keeps_complete_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root, output = Path(directory)/'raw', Path(directory)/'synced'
            fixture(root)
            _, strict = build_plan(root, max_command_age_ms=5)
            self.assertEqual(strict['rejected_frames'],2)
            plans, report = build_plan(root, max_command_age_ms=5, command_policy='hold')
            self.assertEqual(report['rejected_frames'],0)
            self.assertEqual(report['held_command_frames'],2)
            self.assertTrue(plans[0][0]['command_hold']['flagged'])
            export_or_update(root,output,plans,report,'baseline')
            verify_synced(output)
            before={str(p.relative_to(output)):hash_file(p) for p in output.rglob('*') if p.is_file()}
            backup=export_or_update(root,output,plans,report,'baseline')
            self.assertEqual(before,{str(p.relative_to(backup)):hash_file(p) for p in backup.rglob('*') if p.is_file()})
            verify_synced(output)
            self.assertEqual(command_at(Timeline([Point(0,[.5],0,dict(sdk_return=True))]),1000,100,'hold')[0],[.5])
            with self.assertRaises(SyncError):
                command_at(Timeline([Point(0,[.5],0,dict(sdk_return=False))]),1000,100,'hold')

    def test_real_parquet_export_and_source_immutability(self):
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as directory:
            root, output = Path(directory)/'raw', Path(directory)/'synced'
            fixture(root)
            originals = {str(path.relative_to(root)): hash_file(path) for path in root.rglob('*') if path.is_file()}
            plans, report = build_plan(root)
            self.assertEqual(report['rejected_frames'], 0)
            self.assertAlmostEqual(plans[0][0]['state'][0], .1)
            self.assertAlmostEqual(plans[0][0]['action'][0], .05)
            export_dataset(root, output, plans, report, 'already-trained-model')
            stored = pq.read_table(output/'data/chunk-000/file-000.parquet')
            np.testing.assert_allclose(stored['observation.state'].to_pylist()[0][:6], [.1]*6)
            self.assertEqual(stored.schema.metadata[b'fixture'], b'preserve-arrow-schema-metadata')
            for name, digest in originals.items(): self.assertEqual(hash_file(root/name), digest)
            self.assertEqual(hash_file(root/'videos/observation.images.front/chunk-000/file-000.mp4'),
                             hash_file(output/'videos/observation.images.front/chunk-000/file-000.mp4'))
            self.assertEqual((root/'meta/info.json').read_bytes(), (output/'meta/info.json').read_bytes())
            new_stats = json.loads((output/'meta/stats.json').read_text())
            self.assertAlmostEqual(new_stats['observation.state']['mean'][0], .2, places=6)
            ep = pq.read_table(output/'meta/episodes/chunk-000/file-000.parquet').to_pylist()[0]
            self.assertAlmostEqual(ep['stats/observation.state/mean'][0], .2, places=6)
            with self.assertRaises(SyncError): export_dataset(root, output, plans, report)

    def test_missing_evidence_and_incompatible_clock_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'raw'
            session = fixture(root)
            raw = (session/'robot_events.jsonl').read_text()
            (session/'robot_events.jsonl').write_text(raw.replace('test-boot', 'wrong-boot'))
            with self.assertRaises(SyncError): build_plan(root)

    def test_large_gaps_reject_without_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root, output = Path(directory)/'raw', Path(directory)/'synced'
            fixture(root)
            plans, report = build_plan(root, max_gap_ms=5)
            self.assertEqual(report['rejected_frames'], 2)
            with self.assertRaises(SyncError): export_dataset(root, output, plans, report)
            self.assertFalse(output.exists())
            self.assertEqual(report['rejection_counts'], {'feedback bracket exceeds max gap': 2})
            self.assertEqual(report['rejected'][0]['feedback_candidates']['joint']['bracket_ms'], 20.)

    def test_cli_rejection_prints_report_without_traceback(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as directory:
            root, output = Path(directory)/'raw', Path(directory)/'synced'
            fixture(root)
            result = subprocess.run([sys.executable, str(SRC / 'sync_dataset.py'),
                '--root', str(root), '--output', str(output), '--max-gap-ms', '5'],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('SYNC REJECTED', result.stdout)
            self.assertNotIn('Traceback', result.stderr)
            self.assertTrue(output.with_name(output.name+'.sync-report.json').exists())
            self.assertFalse(output.exists())

    def test_source_tampering_rejected_before_output(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as directory:
            root, output = Path(directory)/'raw', Path(directory)/'synced'
            fixture(root)
            plans, report = build_plan(root)
            path = root/'data/chunk-000/file-000.parquet'
            table = pq.read_table(path)
            index = table.schema.get_field_index('action')
            table = table.set_column(index, table.schema.field(index), pa.array([[1.]*7]*2, type=table.schema.field(index).type))
            pq.write_table(table, path)
            with self.assertRaises(SyncError): export_dataset(root, output, plans, report)
            self.assertFalse(output.exists())

    def test_derived_tampering_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root, output = Path(directory)/'raw', Path(directory)/'synced'
            fixture(root)
            plans, report = build_plan(root)
            export_dataset(root, output, plans, report)
            path = output/'synchronization/mapping.jsonl'
            path.write_text(path.read_text()+'\n')
            with self.assertRaises(SyncError): verify_synced(output)

    def test_command_gap_marks_uncertain_channel(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'raw'
            session = fixture(root)
            path = session/'robot_events.jsonl'
            events = [json.loads(line) for line in path.read_text().splitlines()]
            events = [r for r in events if not (r['event'].get('kind') == 'command' and r['event']['sequence'] == 2)]
            path.write_text(''.join(json.dumps(row)+'\n' for row in events))
            (session/'receiver_summary.json').write_text(json.dumps(dict(status='closed', raw_events=len(events))))
            plans, report = build_plan(root)
            self.assertFalse(plans[0][1]['valid'])
            self.assertIn('command gap', plans[0][1]['reason'])

    def test_cli_export_and_verify_only(self):
        import os
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as directory:
            root, output = Path(directory)/'raw', Path(directory)/'synced'
            fixture(root)
            script = SRC / 'sync_dataset.py'
            result = subprocess.run([sys.executable, str(script), '--root', str(root), '--output', str(output),
                                     '--baseline-id', 'existing-model'], capture_output=True, text=True, env=os.environ)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(output.with_name('synced.sync-report.json').exists())
            result = subprocess.run([sys.executable, str(script), '--root', str(output), '--verify-only'],
                                    capture_output=True, text=True, env=os.environ)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('existing-model', result.stdout)


if __name__ == '__main__':
    unittest.main()
