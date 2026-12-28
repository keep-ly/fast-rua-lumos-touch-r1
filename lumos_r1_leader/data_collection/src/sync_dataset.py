#!/usr/bin/env python3
"""Offline camera-anchored state interpolation. Never edits the source dataset.

Only two systems are compared: the recorded/current pairing and this derived
pairing. Image bytes, frame indices, FPS and tasks remain unchanged. State is
linear; action is the last observed SDK command at the camera reference time.
"""
from __future__ import annotations
import argparse
from collections import Counter
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil
import uuid

import numpy as np
from analyze_timing import distribution, lines


class SyncError(ValueError):
    pass


@dataclass
class Point:
    ns: int
    values: list[float]
    sequence: int
    metadata: dict


class Timeline:
    def __init__(self, points):
        self.points = sorted(points, key=lambda point: point.ns)
        self.times = [point.ns for point in self.points]
        if any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise SyncError('duplicate or backwards timeline timestamp')
        for point in self.points:
            if not point.values or not all(math.isfinite(value) for value in point.values):
                raise SyncError('nonfinite or empty source vector')


def validate_feedback(point, max_gap_ns, gripper):
    if gripper:
        fields = point.metadata.get('gripper_metadata', {}).get('fields', {})
        if fields.get('feedback_valid') is False:
            raise SyncError('invalid gripper feedback')
        code = fields.get('error_code')
        # TypeNex/DM4310 exposes the raw ERR status nibble in error_code:
        # 0 = disabled, 1 = enabled, 8..14 = faults. Preserve the raw value.
        # Accept 1 only when the independent enabled field corroborates it;
        # unknown SDK statuses must still fail closed.
        if code not in (None, 0) and not (code == 1 and fields.get('enabled') is True):
            raise SyncError(f'gripper fault or unconfirmed status: error_code={code}, enabled={fields.get("enabled")}')
        age = fields.get('feedback_age_ms')
        if isinstance(age, (int, float)) and (not math.isfinite(age) or age < 0 or age * 1e6 > max_gap_ns):
            raise SyncError('stale or invalid gripper cache age')


def linear_at(timeline, ns, max_gap_ns, gripper=False):
    index = bisect_left(timeline.times, ns)
    if index < len(timeline.points) and timeline.times[index] == ns:
        left = right = timeline.points[index]
        alpha = 0.0
    else:
        if index == 0 or index == len(timeline.points):
            raise SyncError('no bracketing feedback; extrapolation forbidden')
        left, right = timeline.points[index - 1:index + 1]
        gap = right.ns - left.ns
        if gap > max_gap_ns:
            raise SyncError('feedback bracket exceeds max gap')
        if right.sequence != left.sequence + 1:
            raise SyncError('feedback sequence gap; interpolation forbidden')
        alpha = (ns - left.ns) / gap
    validate_feedback(left, max_gap_ns, gripper)
    validate_feedback(right, max_gap_ns, gripper)
    if len(left.values) != len(right.values):
        raise SyncError('inconsistent source dimensions')
    if not gripper and any(abs(b - a) > math.pi for a, b in zip(left.values, right.values)):
        raise SyncError('joint angle discontinuity; no implicit unwrap')
    values = [a + alpha * (b - a) for a, b in zip(left.values, right.values)]
    return values, dict(left_sequence=left.sequence, right_sequence=right.sequence,
                        left_ns=left.ns, right_ns=right.ns, weight=alpha,
                        bracket_ms=(right.ns - left.ns) / 1e6,
                        past_age_ms=(ns - left.ns) / 1e6, future_lead_ms=(right.ns - ns) / 1e6)


def command_at(timeline, ns, max_age_ns, policy='strict'):
    if policy not in ('strict', 'hold'):
        raise SyncError('unknown command policy')
    index = bisect_right(timeline.times, ns) - 1
    if index < 0:
        raise SyncError('no past command')
    point = timeline.points[index]
    if policy == 'strict' and ns - point.ns > max_age_ns:
        raise SyncError('past command exceeds max age')
    if point.metadata.get('sdk_return') is False:
        raise SyncError('SDK command returned false')
    return list(point.values), dict(sequence=point.sequence, end_ns=point.ns,
                                    age_ms=(ns - point.ns) / 1e6,
                                    sdk_return=point.metadata.get('sdk_return'),
                                    acceptance_semantics='Python return only; hardware acknowledgement unknown')


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as output:
        json.dump(value, output, ensure_ascii=False, allow_nan=False, indent=2)


def build_plan(root, max_gap_ms=100, max_command_age_ms=100, command_policy='strict'):
    if command_policy not in ('strict', 'hold'):
        raise SyncError('unknown command policy')
    if not all(math.isfinite(v) and v > 0 for v in (max_gap_ms, max_command_age_ms)):
        raise SyncError('gap and command age limits must be finite and positive')
    root = Path(root)
    if not (root / 'timing_audit').is_dir():
        raise SyncError('independent timing audit missing; nominal frame times cannot reconstruct sampling')
    plans = {}
    summaries = []
    diagnostic_warnings = []
    for session in sorted((root / 'timing_audit').iterdir()):
        if not session.is_dir():
            continue
        meta = json.loads((session / 'session.json').read_text(encoding='utf-8'))
        if not (session / 'dataset_finalized.json').exists() or (session / 'receiver_failure.json').exists():
            raise SyncError(f'{session.name}: failed or unfinalized audit')
        boot = meta['clock']['boot_id']
        streams = {}
        raw_count = 0
        for line in lines(session / 'robot_events.jsonl'):
            row = json.loads(line)
            raw_count += 1
            event = row['event']
            if event.get('kind') == 'telemetry_error':
                raise SyncError('feedback sampler failure recorded; inspect original telemetry error')
            is_command = event.get('kind') == 'command'
            timing = event if is_command or event.get('kind') == 'leader' else event.get('timing', {})
            clock = timing.get('clock', {})
            if not boot or clock.get('boot_id') != boot or clock.get('clock') != 'CLOCK_MONOTONIC':
                raise SyncError('incompatible raw clock domain')
            if event.get('kind') == 'leader':
                continue  # Retained for mapping audits; never substituted for follower feedback.
            stream = streams.setdefault(clock['stream_id'], dict(joint=[], gripper=[],
                        joint_command=[], gripper_command=[], command_order=[], samples={}, last_sample=None))
            if is_command:
                channel = event['channel']
                if channel not in ('joint', 'gripper'):
                    raise SyncError('unknown command channel')
                if event['end_ns'] < event['start_ns']:
                    raise SyncError('backwards command interval')
                stream[channel + '_command'].append(Point(event['end_ns'], event['target'], event['sequence'], event))
                stream['command_order'].append(event)
            else:
                if timing.get('instrumentation_errors', 0):
                    diagnostic_warnings.append(f'{session.name}/{clock["stream_id"]}: leader observer errors recorded; inspect raw provenance')
                if len(event['observation']) != 7 or len(event['action']) != 7:
                    raise SyncError('source vectors must have 7 dimensions')
                if stream['last_sample'] is not None and event['sequence'] <= stream['last_sample']:
                    raise SyncError('reordered/repeated sample sequence')
                stream['last_sample'] = event['sequence']
                stream['samples'][event['sequence']] = event
                for channel, values in (('joint', event['observation'][:6]), ('gripper', event['observation'][6:])):
                    if timing[channel + '_feedback_end_ns'] < timing[channel + '_feedback_start_ns']:
                        raise SyncError('backwards feedback read interval')
                    stream[channel].append(Point(timing[channel + '_feedback_end_ns'], values, event['sequence'], timing))
        summary_path = session / 'receiver_summary.json'
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding='utf-8'))
            if summary['status'] != 'closed' or summary['raw_events'] != raw_count:
                raise SyncError('raw event count/receiver summary mismatch')
        for stream in streams.values():
            for name in ('joint', 'gripper', 'joint_command', 'gripper_command'):
                stream[name] = Timeline(stream[name])
            order = stream['command_order']
            stream['command_gaps'] = []
            stream['command_gap_records'] = []
            for previous, following in zip(order, order[1:]):
                if following['sequence'] <= previous['sequence']:
                    raise SyncError('reordered command sequence')
                if following['sequence'] != previous['sequence'] + 1:
                    stream['command_gaps'].append((previous['end_ns'], following['end_ns']))
                    stream['command_gap_records'].append((previous['end_ns'], following['sequence']))
        for commit_path in sorted(session.glob('commit_*.json')):
            commit = json.loads(commit_path.read_text(encoding='utf-8'))
            ep = commit['episode_index']
            if ep in plans:
                raise SyncError('multiple committed attempts for one episode')
            filename = f'episode_{ep:06d}_{commit["attempt_id"]}.jsonl'
            rows = [json.loads(line) for line in lines(session / filename)]
            frames = [row for row in rows if row['kind'] == 'frame']
            outcome = rows[-1] if rows else {}
            if len(frames) != commit['frame_count'] or outcome.get('status') != 'prepared' or outcome.get('frame_count') != len(frames):
                raise SyncError('committed attempt/frame count mismatch')
            mapped = []
            for index, frame in enumerate(frames):
                if frame['episode_index'] != ep or frame['frame_index'] != index:
                    raise SyncError('episode/frame index mismatch')
                clock = frame['robot_timing']['clock']
                if clock['boot_id'] != boot:
                    raise SyncError('frame clock differs from raw clock')
                stream = streams[clock['stream_id']]
                source = stream['samples'].get(frame['robot_sequence'])
                if source is None or source['observation'] != frame['state'] or source['action'] != frame['action']:
                    raise SyncError('baseline frame/raw association mismatch')
                reference = frame['camera_read_end_ns']
                mapping = dict(episode_index=ep, frame_index=index, session=session.name,
                    stream_id=clock['stream_id'], boot_id=boot, camera_reference_ns=reference,
                    reference_semantics='host camera read end; exposure unavailable',
                    original_state=frame['state'], original_action=frame['action'],
                    original_timestamp=frame['dataset_timestamp'], original_robot_sequence=frame['robot_sequence'],
                    original_feedback_minus_image_ms=frame['feedback_minus_image_ms'], valid=False)
                try:
                    if any(a < reference < b for a, b in stream['command_gaps']):
                        raise SyncError('missing command event near camera reference')
                    joint, joint_source = linear_at(stream['joint'], reference, int(max_gap_ms * 1e6))
                    gripper, gripper_source = linear_at(stream['gripper'], reference, int(max_gap_ms * 1e6), True)
                    joint_action, ja_source = command_at(stream['joint_command'], reference, int(max_command_age_ms * 1e6), command_policy)
                    gripper_action, ga_source = command_at(stream['gripper_command'], reference, int(max_command_age_ms * 1e6), command_policy)
                    for previous_ns, following_sequence in stream['command_gap_records']:
                        if previous_ns < reference:
                            if min(ja_source['sequence'], ga_source['sequence']) < following_sequence:
                                raise SyncError('command gap leaves one channel target unknown')
                    if len(joint_action) != 6 or len(gripper_action) != 1:
                        raise SyncError('command dimensions mismatch')
                    mapping.update(valid=True, state=joint + gripper, action=joint_action + gripper_action,
                        joint_feedback=joint_source, gripper_feedback=gripper_source,
                        joint_command=ja_source, gripper_command=ga_source)
                    if command_policy == 'hold':
                        mapping['command_hold'] = dict(
                            flagged=any(s['age_ms'] > max_command_age_ms for s in (ja_source, ga_source)),
                            threshold_ms=max_command_age_ms,
                            semantics='last recorded SDK target retained; not proof of successful motor execution')
                except SyncError as exc:
                    mapping['reason'] = str(exc)
                    # Keep exact source boundaries so a rejection is actionable
                    # without weakening thresholds or inventing missing samples.
                    candidates = {}
                    for channel in ('joint', 'gripper'):
                        timeline = stream[channel]
                        pos = bisect_left(timeline.times, reference)
                        if 0 < pos < len(timeline.points):
                            left, right = timeline.points[pos - 1:pos + 1]
                            candidates[channel] = dict(left_sequence=left.sequence, right_sequence=right.sequence,
                                left_ns=left.ns, right_ns=right.ns, bracket_ms=(right.ns-left.ns)/1e6)
                    mapping['feedback_candidates'] = candidates
                    commands = {}
                    for channel in ('joint', 'gripper'):
                        timeline = stream[channel + '_command']
                        pos = bisect_right(timeline.times, reference) - 1
                        if pos >= 0:
                            point = timeline.points[pos]
                            commands[channel] = dict(sequence=point.sequence, end_ns=point.ns,
                                age_ms=(reference-point.ns)/1e6, sdk_return=point.metadata.get('sdk_return'))
                    mapping['command_candidates'] = commands
                mapped.append(mapping)
            plans[ep] = mapped
        summaries.append(dict(session=session.name, schema_version=meta['schema_version'], raw_events=raw_count))
    if not plans:
        raise SyncError('no committed independent timing evidence; old nominal timestamps cannot be reconstructed')
    mappings = [frame for ep in sorted(plans) for frame in plans[ep]]
    valid = [frame for frame in mappings if frame['valid']]
    changes = np.asarray([np.asarray(frame['state']) - frame['original_state'] for frame in valid])
    action_changes = np.asarray([np.asarray(frame['action']) - frame['original_action'] for frame in valid])
    report = dict(schema_version=1, comparison='existing recorded pairing versus camera-anchored offline synchronization',
        sessions=summaries, frames=len(mappings), valid_frames=len(valid), rejected_frames=len(mappings) - len(valid),
        max_gap_ms=max_gap_ms, max_command_age_ms=max_command_age_ms, command_policy=command_policy,
        held_command_frames=sum(f.get('command_hold', {}).get('flagged', False) for f in valid),
        baseline_feedback_minus_image_ms=distribution([f['original_feedback_minus_image_ms'] for f in mappings]),
        baseline_abs_feedback_minus_image_ms=distribution([abs(f['original_feedback_minus_image_ms']) for f in mappings]),
        synchronized_bracket_ms=distribution([f['joint_feedback']['bracket_ms'] for f in valid]),
        gripper_bracket_ms=distribution([f['gripper_feedback']['bracket_ms'] for f in valid]),
        interpolation_past_age_ms=distribution([f['joint_feedback']['past_age_ms'] for f in valid]),
        interpolation_future_lead_ms=distribution([f['joint_feedback']['future_lead_ms'] for f in valid]),
        state_change_mean_abs=abs(changes).mean(axis=0).tolist() if len(valid) else None,
        state_change_max_abs=abs(changes).max(axis=0).tolist() if len(valid) else None,
        joint_state_change_mean_abs_degrees=np.rad2deg(abs(changes[:, :6]).mean(axis=0)).tolist() if len(valid) else None,
        gripper_state_change_mean_abs_normalized=float(abs(changes[:, 6]).mean()) if len(valid) else None,
        action_change_mean_abs=abs(action_changes).mean(axis=0).tolist() if len(valid) else None,
        rejection_counts=dict(Counter(f['reason'] for f in mappings if not f['valid'])),
        rejected=[dict(episode=f['episode_index'], frame=f['frame_index'], reason=f['reason'],
                       camera_reference_ns=f['camera_reference_ns'], feedback_candidates=f['feedback_candidates'],
                       command_candidates=f['command_candidates'])
                  for f in mappings if not f['valid']],
        diagnostic_warnings=sorted(set(diagnostic_warnings)),
        limitations='Software read times only. Zero interpolated reference difference is by construction, not physical sync proof. '
                     'Future feedback used offline; deployment semantics require evaluation against the existing deployed baseline.')
    return plans, report


def vector_stats(values):
    values = np.asarray(values, dtype=np.float64)
    result = {name: getattr(np, name)(values, axis=0).tolist() for name in ('min', 'max', 'mean', 'std')}
    result['count'] = [len(values)]
    result.update({f'q{int(q * 100):02d}': np.quantile(values, q, axis=0).tolist() for q in (.01, .1, .5, .9, .99)})
    return result


def export_dataset(root, output, plans, report, baseline_id='existing_trained_deployed_system', recompute_verify=False):
    """Patch a NEW v3 copy, preserving every video byte and all frame indices."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists() or output.is_relative_to(root) or root.is_relative_to(output):
        raise SyncError('output must be a new directory outside source and its ancestors')
    if (root / 'synchronization').exists():
        raise SyncError('source already synchronized; use the untouched original dataset')
    if report['rejected_frames']:
        raise SyncError('rejected frames exist; export forbidden, inspect report and raw data')
    info = json.loads((root / 'meta/info.json').read_text(encoding='utf-8'))
    if info.get('codebase_version') != 'v3.0':
        raise SyncError('only LeRobot Dataset v3.0 supported')
    data_files = sorted((root / 'data').rglob('*.parquet'))
    episode_files = sorted((root / 'meta/episodes').rglob('*.parquet'))
    if not data_files or not episode_files:
        raise SyncError('missing finalized data or episode parquet')
    seen = set()
    source_mismatch_count = 0
    source_mismatch_examples = []
    for path in data_files:
        table = pq.read_table(path)
        for stored in table.select(['episode_index', 'frame_index', 'timestamp', 'observation.state', 'action']).to_pylist():
            key = (stored['episode_index'], stored['frame_index'])
            if key in seen or key[0] not in plans or key[1] >= len(plans[key[0]]) or key[1] < 0:
                raise SyncError(
                    f'duplicate or unaudited source dataset frame: episode={key[0]} frame={key[1]} '
                    f'duplicate={key in seen} planned_frames={len(plans.get(key[0], []))}'
                )
            mapped = plans[key[0]][key[1]]
            mismatch = []
            for field, original in (('observation.state', mapped['original_state']), ('action', mapped['original_action'])):
                if not np.array_equal(np.asarray(stored[field], dtype=np.float32), np.asarray(original, dtype=np.float32)):
                    mismatch.append(field)
            if not math.isclose(stored['timestamp'], mapped['original_timestamp'], rel_tol=1e-5, abs_tol=1e-5):
                mismatch.append('timestamp')
            if mismatch:
                source_mismatch_count += 1
                if len(source_mismatch_examples) < 20:
                    source_mismatch_examples.append({
                        'episode_index': key[0],
                        'frame_index': key[1],
                        'fields': mismatch,
                    })
            seen.add(key)
    if len(seen) != report['frames'] or len(seen) != info['total_frames']:
        raise SyncError('dataset/evidence frame count mismatch')
    report['source_mismatch_frames'] = source_mismatch_count
    report['source_mismatch_examples'] = source_mismatch_examples
    metadata_rows = [row for path in episode_files for row in pq.read_table(path).to_pylist()]
    if {row['episode_index'] for row in metadata_rows} != set(plans) or len(metadata_rows) != info['total_episodes'] or len(metadata_rows) != len(plans):
        raise SyncError('episode metadata/plan coverage mismatch')
    for row in metadata_rows:
        frames = plans[row['episode_index']]
        if row['length'] != len(frames) or row['dataset_to_index'] - row['dataset_from_index'] != len(frames):
            raise SyncError('episode metadata length mismatch')
    # Validate before making any output, including quantile/stat compatibility.
    changed = ('observation.state', 'action')
    per_episode = {ep: {field: vector_stats([np.asarray(f['state' if field == 'observation.state' else 'action'], dtype=np.float32)
                     for f in frames]) for field in changed} for ep, frames in plans.items()}
    for row in metadata_rows:
        for field in changed:
            for key in (key for key in row if key.startswith(f'stats/{field}/')):
                if key.rsplit('/', 1)[1] not in per_episode[row['episode_index']][field]:
                    raise SyncError(f'unsupported statistic: {key}')
    stage = output.parent / (output.name + '.partial-' + str(uuid.uuid4()))
    source_paths = sorted({*data_files, *sorted((root / 'meta').rglob('*.json')),
                           *sorted((root / 'meta').rglob('*.parquet')), *sorted((root / 'videos').rglob('*.mp4')),
                           *sorted((root / 'timing_audit').rglob('*.json')), *sorted((root / 'timing_audit').rglob('*.jsonl'))})
    source_hashes = {str(path.relative_to(root)).replace('\\', '/'): hash_file(path) for path in source_paths}
    shutil.copytree(root, stage, ignore=shutil.ignore_patterns('.cache', '__pycache__'))
    try:
        for path in data_files:
            table = pq.read_table(path)
            rows = table.select(['episode_index', 'frame_index']).to_pylist()
            for field in changed:
                values = [np.asarray(plans[r['episode_index']][r['frame_index']]
                          ['state' if field == 'observation.state' else 'action'], dtype=np.float32).tolist() for r in rows]
                index = table.schema.get_field_index(field)
                table = table.set_column(index, table.schema.field(index), pa.array(values, type=table.schema.field(index).type))
            pq.write_table(table, stage / path.relative_to(root))
        for path in episode_files:
            table = pq.read_table(path)
            rows = table.to_pylist()
            for key in table.column_names:
                for field in changed:
                    prefix = f'stats/{field}/'
                    if key.startswith(prefix):
                        stat = key[len(prefix):]
                        values = [per_episode[row['episode_index']][field][stat] for row in rows]
                        index = table.schema.get_field_index(key)
                        table = table.set_column(index, table.schema.field(index), pa.array(values, type=table.schema.field(index).type))
            pq.write_table(table, stage / path.relative_to(root))
        stats = json.loads((root / 'meta/stats.json').read_text(encoding='utf-8'))
        for field in changed:
            stats[field] = vector_stats([np.asarray(f['state' if field == 'observation.state' else 'action'], dtype=np.float32)
                                        for ep in sorted(plans) for f in plans[ep]])
        (stage / 'meta/stats.json').write_text(json.dumps(stats, indent=2, allow_nan=False), encoding='utf-8')
        for path in sorted((root / 'videos').rglob('*.mp4')):
            if hash_file(stage / path.relative_to(root)) != source_hashes[str(path.relative_to(root)).replace('\\', '/')]:
                raise SyncError('copied video hash mismatch')
        directory = stage / 'synchronization'
        directory.mkdir()
        with (directory / 'mapping.jsonl').open('x', encoding='utf-8') as target:
            for ep in sorted(plans):
                for mapping in plans[ep]:
                    target.write(json.dumps(mapping, allow_nan=False) + '\n')
        write_json(directory / 'report.json', report)
        manifest = dict(schema_version=1, status='complete', source_root=str(root), baseline_id=baseline_id,
                        method='linear_feedback_and_previous_command', reference='camera_read_end_ns',
                        max_gap_ms=report['max_gap_ms'], max_command_age_ms=report['max_command_age_ms'],
                        command_policy=report.get('command_policy', 'strict'),
                        total_frames=report['frames'], source_hashes=source_hashes,
                        sync_script_sha256=hash_file(__file__),
                        mapping_sha256=hash_file(directory / 'mapping.jsonl'),
                        report_sha256=hash_file(directory / 'report.json'),
                        packages=dict(numpy=np.__version__, pyarrow=pa.__version__),
                        changed_files=[str(path.relative_to(root)).replace('\\', '/')
                                       for path in [*data_files, *episode_files, root / 'meta/stats.json']],
                        output_hashes={str(path.relative_to(stage)).replace('\\', '/'): hash_file(path)
                           for path in [*sorted((stage / 'data').rglob('*.parquet')),
                                        *sorted((stage / 'meta').rglob('*.parquet')), stage / 'meta/stats.json']},
                        units='first 6 values radians; last gripper normalized interface position',
                        comparison='existing trained/deployed baseline only; no third pairing generated')
        write_json(directory / 'manifest.json', manifest)
        verify_synced(stage, recompute_raw=recompute_verify)
        # Detect source mutation while the offline job was running.
        if any(hash_file(root / name) != value for name, value in source_hashes.items()):
            raise SyncError('source dataset changed during export')
        stage.rename(output)
    except Exception:
        # Preserve the isolated partial output for diagnosis, never delete source.
        raise
    return output


def verify_synced(root, recompute_raw=True):
    """Validate derived numerics, provenance, unchanged assets and normalization."""
    import pyarrow.parquet as pq
    root = Path(root).resolve()
    manifest = json.loads((root / 'synchronization/manifest.json').read_text(encoding='utf-8'))
    if manifest.get('status') != 'complete':
        raise SyncError('incomplete synchronization output')
    def checked_path(name):
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise SyncError('manifest file outside dataset root')
        return path
    for name, digest in manifest['output_hashes'].items():
        if hash_file(checked_path(name)) != digest:
            raise SyncError(f'derived file checksum mismatch: {name}')
    for name, digest in manifest['source_hashes'].items():
        if name not in manifest['changed_files'] and hash_file(checked_path(name)) != digest:
            raise SyncError(f'unchanged source asset checksum mismatch: {name}')
    mapping_path = root / 'synchronization/mapping.jsonl'
    if hash_file(mapping_path) != manifest['mapping_sha256']:
        raise SyncError('mapping checksum mismatch')
    if hash_file(root / 'synchronization/report.json') != manifest['report_sha256']:
        raise SyncError('synchronization report checksum mismatch')
    mappings = {}
    for line in lines(mapping_path):
        row = json.loads(line)
        key = (row['episode_index'], row['frame_index'])
        if not row['valid'] or key in mappings:
            raise SyncError('invalid/duplicate mapping')
        mappings[key] = row
    seen, values = set(), {}
    for path in sorted((root / 'data').rglob('*.parquet')):
        for row in pq.read_table(path).select(['episode_index', 'frame_index', 'timestamp', 'observation.state', 'action']).to_pylist():
            key = (row['episode_index'], row['frame_index'])
            if key in seen or key not in mappings:
                raise SyncError('unmapped/duplicate derived frame')
            mapped = mappings[key]
            for field, name in (('observation.state', 'state'), ('action', 'action')):
                if not np.array_equal(np.asarray(row[field], dtype=np.float32), np.asarray(mapped[name], dtype=np.float32)):
                    raise SyncError('derived value/mapping mismatch')
            if not math.isclose(row['timestamp'], mapped['original_timestamp'], rel_tol=1e-5, abs_tol=1e-5):
                raise SyncError('derived nominal timestamp changed')
            values.setdefault(key[0], []).append(row)
            seen.add(key)
    if seen != set(mappings) or len(seen) != manifest['total_frames']:
        raise SyncError('derived mapping/frame coverage mismatch')
    if recompute_raw:
        expected_plans, _ = build_plan(root, manifest['max_gap_ms'], manifest['max_command_age_ms'],
                                      manifest.get('command_policy', 'strict'))
        for ep, frames in expected_plans.items():
            for expected in frames:
                key = (ep, expected['frame_index'])
                if key not in mappings or expected != mappings[key]:
                    raise SyncError('mapping differs from recomputed raw interpolation')
    stats = json.loads((root / 'meta/stats.json').read_text(encoding='utf-8'))
    for field in ('observation.state', 'action'):
        expected = vector_stats([row[field] for ep in sorted(values) for row in values[ep]])
        for name, number in expected.items():
            if name not in stats[field] or not np.allclose(stats[field][name], number, atol=1e-6, rtol=1e-6):
                raise SyncError(f'stale global normalization: {field}/{name}')
    for path in sorted((root / 'meta/episodes').rglob('*.parquet')):
        for row in pq.read_table(path).to_pylist():
            for field in ('observation.state', 'action'):
                expected = vector_stats([frame[field] for frame in values[row['episode_index']]])
                for name, number in expected.items():
                    key = f'stats/{field}/{name}'
                    if key in row and not np.allclose(row[key], number, atol=1e-6, rtol=1e-6):
                        raise SyncError(f'stale episode normalization: {key}')
    return manifest, mappings


def export_or_update(root, output, plans, report, baseline_id, recompute_verify=False):
    """Build and verify first, then swap; retain the previous complete output."""
    root, output = Path(root).resolve(), Path(output).resolve()
    if not output.exists():
        export_dataset(root, output, plans, report, baseline_id, recompute_verify)
        return None
    if output.is_relative_to(root) or root.is_relative_to(output):
        raise SyncError('output must be outside the raw dataset and its ancestors')
    verify_synced(output)  # Only manage a recognizable, verified derived dataset.
    token = uuid.uuid4().hex[:12]
    candidate = output.with_name(output.name + '.candidate_' + token)
    backup = output.with_name(output.name + '.backup_' + token)
    export_dataset(root, candidate, plans, report, baseline_id, recompute_verify)
    output.rename(backup)
    try:
        candidate.rename(output)
    except BaseException:
        backup.rename(output)
        raise
    return backup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verify-only', action='store_true', help='Verify an already synchronized output')
    parser.add_argument('--max-gap-ms', type=float, default=100,
                        help='Maximum feedback bracket gap; 100ms is a provisional guard, not validated hardware accuracy')
    parser.add_argument('--max-command-age-ms', type=float, default=100)
    parser.add_argument('--command-policy', choices=('hold', 'strict'), default='hold',
                        help='hold: retain last recorded target and flag old commands; strict: reject old commands')
    parser.add_argument('--baseline-id', default='existing_trained_deployed_system')
    parser.add_argument('--recompute-verify', action='store_true',
                        help='Repeat the full raw interpolation during final verification; slower and memory intensive')
    args = parser.parse_args()
    if args.verify_only:
        manifest, _ = verify_synced(args.root)
        print(f'SYNC VERIFIED: frames={manifest["total_frames"]}; baseline={manifest["baseline_id"]}')
        return 0
    if args.output is None:
        parser.error('--output is required unless --verify-only')
    plans, report = build_plan(args.root, args.max_gap_ms, args.max_command_age_ms, args.command_policy)
    report_path = args.output.with_name(args.output.name + '.sync-report.json')
    if report_path.exists():
        report_path = args.output.with_name(args.output.name + '.sync-report.' + uuid.uuid4().hex[:12] + '.json')
    write_json(report_path, report)
    if report['rejected_frames']:
        print(f'SYNC REJECTED: valid={report["valid_frames"]}/{report["frames"]}; report={report_path}')
        for reason, count in report['rejection_counts'].items():
            print(f'  {count} frames: {reason}')
        print('No dataset exported. Source data preserved; inspect timing evidence before changing limits.')
        return 2
    backup = export_or_update(args.root, args.output, plans, report, args.baseline_id, args.recompute_verify)
    print(f'SYNC COMPLETE: {args.output}; frames={report["frames"]}; report={report_path}')
    print(f'Command-update stalls retained and flagged: {report["held_command_frames"]} frames')
    if backup is not None:
        print(f'Previous synchronized result retained: {backup}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
