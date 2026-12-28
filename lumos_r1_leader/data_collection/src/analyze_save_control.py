#!/usr/bin/env python3
"""Audit host control continuity specifically during each episode save window."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics


def intervals_ms(timestamps, start_ns, end_ns):
    points = [start_ns, *sorted(t for t in timestamps if start_ns <= t <= end_ns), end_ns]
    return [(right - left) / 1e6 for left, right in zip(points, points[1:])]


def summarize_intervals(values, threshold_ms):
    if not values:
        return dict(count=0, median_ms=None, p95_ms=None, max_ms=None, over_threshold=0)
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, max(0, int(0.95 * len(ordered)) - 1))
    return dict(
        count=len(values),
        median_ms=statistics.median(values),
        p95_ms=ordered[p95_index],
        max_ms=max(values),
        over_threshold=sum(value > threshold_ms for value in values),
    )


def scalar(value):
    if isinstance(value, dict) and set(value) == {"value"}:
        return value["value"]
    return value


def load_events(path):
    events = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                event = row["event"]
            except (KeyError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"invalid robot event at line {line_number}: {exc}") from exc
            events.append((row, event))
    return events


def analyze_window(commit, events, threshold_ms):
    start_ns = int(commit["save_start_ns"])
    end_ns = int(commit["save_end_ns"])
    joint_times = []
    gripper_times = []
    sample_times = []
    enabled_false = 0
    enabled_true = 0
    error_codes = Counter()
    overflow_values = []

    for row, event in events:
        kind = event.get("kind")
        event_ns = event.get("start_ns") if kind in ("command", "leader") else event.get("monotonic_ns")
        if event_ns is None or not start_ns <= int(event_ns) <= end_ns:
            continue
        overflow = row.get("udp_rx_overflow_total")
        if isinstance(overflow, int):
            overflow_values.append(overflow)
        if kind == "command":
            if event.get("channel") == "joint":
                joint_times.append(int(event_ns))
            elif event.get("channel") == "gripper":
                gripper_times.append(int(event_ns))
            continue
        if kind in ("leader", "telemetry_error"):
            continue
        sample_times.append(int(event_ns))
        fields = event.get("timing", {}).get("gripper_metadata", {}).get("fields", {})
        enabled = scalar(fields.get("enabled"))
        if enabled is True:
            enabled_true += 1
        elif enabled is False:
            enabled_false += 1
        error_code = scalar(fields.get("error_code"))
        if error_code is not None:
            error_codes[str(error_code)] += 1

    joint = summarize_intervals(intervals_ms(joint_times, start_ns, end_ns), threshold_ms)
    gripper = summarize_intervals(intervals_ms(gripper_times, start_ns, end_ns), threshold_ms)
    samples = summarize_intervals(intervals_ms(sample_times, start_ns, end_ns), threshold_ms)
    enough_evidence = (
        len(joint_times) >= 2
        and len(gripper_times) >= 2
        and len(sample_times) >= 2
        and enabled_true >= 1
    )
    overflow_delta = max(overflow_values) - min(overflow_values) if overflow_values else None
    nonzero_error_codes = {
        code: count for code, count in error_codes.items()
        if code not in ("0", "0.0", "None")
    }
    passed = (
        enough_evidence
        and joint["max_ms"] <= threshold_ms
        and gripper["max_ms"] <= threshold_ms
        and samples["max_ms"] <= threshold_ms
        and enabled_false == 0
        and not nonzero_error_codes
        and (overflow_delta in (None, 0))
    )
    return dict(
        episode_index=commit.get("episode_index"),
        frame_count=commit.get("frame_count"),
        save_seconds=(end_ns - start_ns) / 1e9,
        status="PASS_HOST_TIMING" if passed else "REVIEW_REQUIRED",
        threshold_ms=threshold_ms,
        joint_command=joint,
        gripper_command=gripper,
        telemetry=samples,
        gripper_enabled_true_samples=enabled_true,
        gripper_enabled_false_samples=enabled_false,
        gripper_error_codes=dict(sorted(error_codes.items())),
        gripper_nonzero_error_codes=dict(sorted(nonzero_error_codes.items())),
        udp_rx_overflow_delta=overflow_delta,
        limitations=[
            "host monotonic timestamps; not motor hardware timestamps",
            "PASS_HOST_TIMING does not prove physical task success",
        ],
    )


def select_audit(root, explicit=None):
    if explicit is not None:
        return explicit
    candidates = [
        path for path in (root / "timing_audit").glob("*")
        if path.is_dir() and list(path.glob("commit_*.json"))
    ]
    if not candidates:
        raise RuntimeError(f"no completed timing audit found under {root}")
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--threshold-ms", type=float, default=50.0)
    args = parser.parse_args()
    if args.threshold_ms <= 0:
        raise SystemExit("--threshold-ms must be positive")
    audit = select_audit(args.root, args.audit)
    event_path = audit / "robot_events.jsonl"
    if not event_path.is_file():
        raise RuntimeError(f"missing {event_path}")
    events = load_events(event_path)
    reports = []
    for path in sorted(audit.glob("commit_*.json")):
        commit = json.loads(path.read_text(encoding="utf-8"))
        if commit.get("status") == "save_episode_returned":
            reports.append(analyze_window(commit, events, args.threshold_ms))
    if not reports:
        raise RuntimeError(f"no completed save windows found in {audit}")
    result = dict(
        dataset_root=str(args.root),
        audit=str(audit),
        status=(
            "PASS_HOST_TIMING"
            if all(report["status"] == "PASS_HOST_TIMING" for report in reports)
            else "REVIEW_REQUIRED"
        ),
        saves=reports,
    )
    output = audit / "save_control_report.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"REPORT: {output}")
    return 0 if result["status"] == "PASS_HOST_TIMING" else 1


if __name__ == "__main__":
    raise SystemExit(main())
