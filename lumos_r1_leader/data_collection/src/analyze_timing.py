"""Read-only checks of timing sidecars; no automatic label shifting."""
import argparse
import json
from pathlib import Path

def lines(path):
    with Path(path).open(encoding='utf-8') as source:
        yield from source

def distribution(values):
    if not values:
        return None
    values = sorted(values)
    def percentile(p):
        return values[round((len(values) - 1) * p)]
    return dict(count=len(values), min=values[0], p50=percentile(.5),
                p95=percentile(.95), p99=percentile(.99), max=values[-1])


def analyze(directory):
    directory = Path(directory)
    metadata = json.loads((directory / 'session.json').read_text(encoding='utf-8'))
    issues = []
    warnings = []
    sequence_gaps = []
    protected = []
    for path in directory.glob('episode_*.jsonl'):
        frame_times = []
        for line in lines(path):
            try:
                frame = json.loads(line)
            except json.JSONDecodeError:
                continue
            if frame.get('kind') == 'frame':
                frame_times.append((frame['camera_read_start_ns'], frame['camera_read_end_ns']))
        if frame_times:
            # Keep pre/post camera boundary evidence strict, not just stored frames.
            protected.append((frame_times[0][0]-150_000_000, frame_times[-1][1]+150_000_000))
    last_sequences = {}
    samples = {}
    commands = {}
    transport = []
    raw_metrics = {}
    last_times = {}
    last_sequence_times = {}
    for line in lines(directory / 'robot_events.jsonl'):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            issues.append('truncated raw event line')
            continue
        event = row['event']
        kind = event.get('kind', 'sample')
        clock = event.get('clock', event.get('timing', {}).get('clock', {}))
        stream = clock.get('stream_id')
        key = (stream, kind)
        seq = event['sequence']
        sent = event.get('end_ns', event.get('monotonic_ns'))
        if key in last_sequences and seq != last_sequences[key] + 1:
            message = f'{kind} stream {stream}: sequence {last_sequences[key]} -> {seq}'
            backwards = seq <= last_sequences[key]
            relevant = backwards or any(last_sequence_times[key] <= end and sent >= start
                                        for start, end in protected)
            (issues if relevant else warnings).append(message)
            sequence_gaps.append(dict(kind=kind, stream=stream, previous=last_sequences[key],
                current=seq, missing=max(0,seq-last_sequences[key]-1),
                previous_ns=last_sequence_times[key], current_ns=sent,
                scope='recording_or_boundary' if relevant else 'waiting'))
        last_sequences[key] = seq
        last_sequence_times[key] = sent
        channel = event.get('channel', 'feedback')
        metric_key = f'{stream}/{channel}'
        metrics = raw_metrics.setdefault(metric_key, dict(interval_ms=[], sdk_call_ms=[],
            sampling_lateness_ms=[], sampling_cycle_ms=[], sdk_lock_wait_ms=[], missed_periods_total=[],
            leader_serial_bytes=[], leader_read_calls=[], leader_thread_cpu_ms=[], leader_non_cpu_ms=[]))
        if metric_key in last_times:
            metrics['interval_ms'].append((sent - last_times[metric_key]) / 1e6)
            if sent < last_times[metric_key]:
                issues.append(f'{metric_key}: backwards event time')
        last_times[metric_key] = sent
        if 'start_ns' in event:
            metrics['sdk_call_ms'].append((event['end_ns'] - event['start_ns']) / 1e6)
        if 'sdk_lock_wait_ns' in event:
            metrics['sdk_lock_wait_ms'].append(event['sdk_lock_wait_ns'] / 1e6)
        diagnostic = event.get('read_diagnostics', {})
        if diagnostic.get('serial_observed'):
            metrics['leader_serial_bytes'].append(diagnostic['bytes_read'])
            metrics['leader_read_calls'].append(diagnostic['read_calls'])
        for source, target in (('thread_cpu_ns', 'leader_thread_cpu_ms'),
                               ('non_cpu_ns', 'leader_non_cpu_ms')):
            if source in diagnostic:
                metrics[target].append(diagnostic[source] / 1e6)
        sampling = event.get('timing', {}).get('sampling', {})
        if 'started_ns' in sampling:
            metrics['sampling_lateness_ms'].append(sampling['lateness_ns']/1e6)
            metrics['sampling_cycle_ms'].append((sampling['cycle_end_ns']-sampling['started_ns'])/1e6)
            metrics['missed_periods_total'].append(sampling['missed_periods_total'])
            metrics['sdk_lock_wait_ms'].extend(sampling[name]/1e6 for name in
                ('joint_sdk_lock_wait_ns', 'gripper_sdk_lock_wait_ns'))
        if kind == 'telemetry_error':
            issues.append(f'feedback sampler failure: {event.get("error")}')
        transport.append((row['receive_ns'] - sent) / 1e6)
        if row['receive_ns'] < sent:
            issues.append('negative transport age: incompatible clock or corrupted time')
        if event.get('send_errors', event.get('timing', {}).get('send_errors', 0)):
            issues.append('bridge reported UDP send errors')
        if kind == 'sample':
            samples[(stream, seq)] = event
        elif kind == 'command':
            commands[(stream, seq)] = event
    episodes = []
    for path in sorted(directory.glob('episode_*.jsonl')):
        frames, outcome = [], None
        for line in lines(path):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                issues.append(f'{path.name}: truncated frame line')
                continue
            if row['kind'] == 'frame':
                frames.append(row)
            else:
                outcome = row
        if not frames:
            continue
        attempt_id = path.stem.split('_', 2)[2]
        ep = frames[0]['episode_index']
        committed = (directory / f'commit_{ep:06d}_{attempt_id}.json').exists()
        offsets, intervals, reads, writes = [], [], [], []
        gripper_offsets, command_offsets = [], []
        repeated = 0
        equal_images = 0
        nominal_drift = []
        previous = None
        for index, frame in enumerate(frames):
            if frame['frame_index'] != index:
                issues.append(f'{path.name}: non-contiguous frame indices')
            raw = samples.get((frame['robot_timing']['clock']['stream_id'], frame['robot_sequence']))
            if raw is None or raw['action'] != frame['action'] or raw['observation'] != frame['state']:
                issues.append(f'{path.name}: frame {index} raw sample association missing/mismatched')
            offsets.append(frame['feedback_minus_image_ms'])
            timing = frame['robot_timing']
            gripper_offsets.append((timing['gripper_feedback_end_ns'] - frame['camera_read_end_ns']) / 1e6)
            for channel in ('joint', 'gripper'):
                command = timing.get(channel + '_command')
                if command:
                    command_offsets.append((command['end_ns'] - frame['camera_read_end_ns']) / 1e6)
                    source = commands.get((command['clock']['stream_id'], command['sequence']))
                    if source is None:
                        issues.append(f'{path.name}: frame {index} referenced {channel} command missing in raw log')
            reads.append((frame['camera_read_end_ns'] - frame['camera_read_start_ns']) / 1e6)
            writes.append((frame['write_end_ns'] - frame['write_start_ns']) / 1e6)
            nominal_drift.append((frame['camera_read_end_ns'] - frames[0]['camera_read_end_ns']) / 1e6
                                 - frame['dataset_timestamp'] * 1000)
            if previous:
                intervals.append((frame['camera_read_end_ns'] - previous['camera_read_end_ns']) / 1e6)
                repeated += frame['robot_sequence'] == previous['robot_sequence']
                equal_images += frame['image_sha256'] == previous['image_sha256']
            previous = frame
        if committed and (not outcome or outcome['status'] != 'prepared' or outcome['frame_count'] != len(frames)):
            issues.append(f'{path.name}: commit/outcome/frame count mismatch')
        episodes.append(dict(episode=ep, attempt=attempt_id, frames=len(frames), committed=committed,
                             outcome=outcome, feedback_minus_image_ms=distribution(offsets),
                             gripper_feedback_minus_image_ms=distribution(gripper_offsets),
                             command_minus_image_ms=distribution(command_offsets),
                             camera_interval_ms=distribution(intervals), camera_read_ms=distribution(reads),
                             dataset_add_frame_ms=distribution(writes), nominal_drift_ms=distribution(nominal_drift),
                             repeated_robot_samples=repeated, identical_adjacent_images=equal_images))
    if (directory / 'receiver_failure.json').exists():
        issues.append('receiver failure recorded; inspect receiver_failure.json')
    if not (directory / 'dataset_finalized.json').exists():
        issues.append('dataset finalization marker missing; validate dataset before training')
    receiver_summary = None
    summary_path = directory / 'receiver_summary.json'
    if summary_path.exists():
        receiver_summary = json.loads(summary_path.read_text(encoding='utf-8'))
        if receiver_summary['raw_events'] != sum(len(metrics['interval_ms']) + 1 for metrics in raw_metrics.values()):
            # Each stream/channel has one first event without an interval.
            issues.append('receiver summary/raw event count mismatch')
    return dict(schema_version=3, session=metadata, receiver_summary=receiver_summary, issues=sorted(set(issues)),
                warnings=sorted(set(warnings)), sequence_gaps=sequence_gaps,
                gap_boundary_margin_ms=150,
                raw_streams={key: {name: distribution(values) for name, values in metrics.items()}
                             for key, metrics in raw_metrics.items()},
                transport_age_ms=distribution(transport), episodes=episodes,
                interpretation='Host timing only. Identical images may be a static scene. Missing hardware timestamps '
                'prevent exposure/sample synchronization proof. SDK response lag is not automatically label error. '
                'No issues does not prove task labels, units, calibration, or model suitability.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('session', type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.session), ensure_ascii=False, indent=2))
