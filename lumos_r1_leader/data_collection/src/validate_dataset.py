#!/usr/bin/env python3
"""Validate the structure and key schema of a local LeRobot v3 dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
import numpy as np
from analyze_timing import analyze, lines
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo-id", default="hxy/stararm_lumos_dataset")
    args = parser.parse_args()
    info_path = args.root / "meta" / "info.json"
    if not info_path.is_file():
        raise RuntimeError(f"missing metadata file: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("codebase_version") != "v3.0":
        raise RuntimeError(f"expected v3.0, got {info.get('codebase_version')!r}")
    required = {"observation.state", "action"}
    missing = required.difference(info.get("features", {}))
    if missing:
        raise RuntimeError(f"missing required features: {sorted(missing)}")
    data_files = sorted((args.root / "data").rglob("*.parquet"))
    episode_files = sorted((args.root / "meta" / "episodes").rglob("*.parquet"))
    tasks_path = args.root / "meta" / "tasks.parquet"
    if not data_files:
        raise RuntimeError("missing local data parquet files")
    if not episode_files:
        raise RuntimeError("missing local meta/episodes parquet files; dataset was not finalized")
    if not tasks_path.is_file():
        raise RuntimeError("missing local meta/tasks.parquet")
    for parquet_path in [*data_files, *episode_files, tasks_path]:
        try:
            pq.ParquetFile(parquet_path)
        except Exception as exc:
            raise RuntimeError(f"invalid or unfinalized parquet file: {parquet_path}: {exc}") from exc
    dataset = LeRobotDataset(repo_id=args.repo_id, root=args.root)
    if dataset.num_episodes < 1 or dataset.num_frames < 1:
        raise RuntimeError("dataset has no saved episodes or frames")
    videos = sorted((args.root / "videos").rglob("*.mp4")) if (args.root / "videos").is_dir() else []
    audited_episodes = set()
    timing_warnings = 0
    sync_mappings = None
    if (args.root / 'synchronization/manifest.json').exists():
        from sync_dataset import verify_synced
        _, sync_mappings = verify_synced(args.root)
    for session in sorted((args.root / 'timing_audit').glob('*')):
        if not session.is_dir():
            continue
        report = analyze(session)
        timing_warnings += len(report.get('warnings', []))
        if report['issues'] and sync_mappings is None:
            raise RuntimeError(f'timing evidence requires review: {session}: {report["issues"]}')
        for commit_path in session.glob('commit_*.json'):
            commit = json.loads(commit_path.read_text(encoding='utf-8'))
            ep = commit['episode_index']
            if ep in audited_episodes:
                raise RuntimeError(f'multiple committed audits for episode {ep}')
            audited_episodes.add(ep)
            frame_path = session / f'episode_{ep:06d}_{commit["attempt_id"]}.jsonl'
            rows = [json.loads(line) for line in lines(frame_path)]
            frames = [row for row in rows if row['kind'] == 'frame']
            start = int(dataset.meta.episodes[ep]['dataset_from_index'])
            end = int(dataset.meta.episodes[ep]['dataset_to_index'])
            if end - start != len(frames) or commit['frame_count'] != len(frames):
                raise RuntimeError(f'audit/dataset length mismatch for episode {ep}')
            for row in frames:
                stored = dataset.hf_dataset[start + row['frame_index']]
                evidence_row = sync_mappings[(ep, row['frame_index'])] if sync_mappings is not None else row
                for field, evidence in (('action', evidence_row['action']), ('observation.state', evidence_row['state'])):
                    actual = np.asarray(stored[field])
                    if not np.array_equal(actual, np.asarray(evidence, dtype=np.float32)):
                        raise RuntimeError(f'audit/dataset {field} mismatch: episode={ep}, frame={row["frame_index"]}')
                if not np.isclose(float(stored['timestamp']), row['dataset_timestamp'], atol=1e-5):
                    raise RuntimeError(f'audit/dataset timestamp mismatch: episode={ep}')
            # Accessing the first/last sample also checks the official video lookup/decoder.
            dataset[start]
            dataset[end - 1]
    print("VALID DATASET")
    print(f"root={args.root}")
    print(f"format={info['codebase_version']}")
    print(f"episodes={dataset.num_episodes}")
    print(f"frames={dataset.num_frames}")
    print(f"fps={dataset.fps}")
    print(f"features={sorted(dataset.features)}")
    print(f"video_files={len(videos)}")
    print(f"episodes_with_timing_evidence={len(audited_episodes)}")
    print(f"offline_synchronized={sync_mappings is not None}")
    print(f"timing_waiting_gap_warnings={timing_warnings}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

